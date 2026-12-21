#!/usr/bin/env python3
"""Preprocess the official NAVSIM navtrain split into the V-JEPA 2 Hz sample layout.

NAVSIM navtrain is defined as fixed windows of 4 history frames plus 10 future
frames.  The current frame is ``window[num_history_frames - 1]`` and must be in
the official ``tokens`` whitelist from ``navtrain.yaml``.  This exporter writes
one processed sample per official window, using OpenScene raw CAM_F0 images so
history and future front-view frames are complete.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from process_openscene import (
    ProcessConfig,
    build_metadata,
    duration_sec,
    estimate_fps,
    get_image_size,
    is_sample_complete,
    parse_int,
    read_metadata,
    require_positive_finite,
    write_json,
    write_pose_files,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OPENSCENE_ROOT = REPO_ROOT / "data/datasets/openscene"
DEFAULT_METADATA_ROOT = DEFAULT_OPENSCENE_ROOT / "meta_datas/trainval"
DEFAULT_OPENSCENE_SENSOR_ROOT = DEFAULT_OPENSCENE_ROOT / "sensor_blobs/trainval"
DEFAULT_NAVTRAIN_FILTER = (
    REPO_ROOT
    / "starVLA"
    / "eval"
    / "navsim"
    / "planning"
    / "script"
    / "config"
    / "common"
    / "train_test_split"
    / "scene_filter"
    / "navtrain.yaml"
)
DEFAULT_OUTPUT_SAMPLES_DIR = (
    REPO_ROOT / "data" / "datasets" / "vjepa_processed" / "samples" / "navsim"
)
PREPROCESS_VERSION = "official_navtrain_window_openscene_v1"
SOURCE_SCHEMA = "navsim_official_navtrain_window"


@dataclass(frozen=True)
class SceneFilterConfig:
    log_names: list[str]
    tokens: set[str]
    num_history_frames: int
    num_future_frames: int
    frame_interval: int
    has_route: bool

    @property
    def num_frames(self) -> int:
        return self.num_history_frames + self.num_future_frames


@dataclass(frozen=True)
class OfficialNavSimConfig:
    dataset_name: str
    metadata_root: Path
    sensor_root: Path
    output_samples_dir: Path
    camera: str
    fps: float
    view_dir_name: str
    pose_dir_name: str
    waypoint_horizon_sec: float
    waypoint_fps: float
    image_format: str
    num_history_frames: int
    num_future_frames: int
    frame_interval: int
    has_route: bool
    target_total_frames: int
    pad_short_scenes: bool
    precheck_images: bool
    frame_storage: str
    overwrite: bool

    @property
    def official_total_frames(self) -> int:
        return self.num_history_frames + self.num_future_frames

    @property
    def current_frame_index(self) -> int:
        return self.num_history_frames - 1

    def as_openscene_config(self) -> ProcessConfig:
        return ProcessConfig(
            dataset_name=self.dataset_name,
            index_path=Path(""),
            sensor_root=self.sensor_root,
            metadata_root=self.metadata_root,
            output_dir=self.output_samples_dir.parent.parent,
            camera=self.camera,
            fps=self.fps,
            view_dir_name=self.view_dir_name,
            pose_dir_name=self.pose_dir_name,
            waypoint_horizon_sec=self.waypoint_horizon_sec,
            waypoint_fps=self.waypoint_fps,
            image_format=self.image_format,
            overwrite=self.overwrite,
        )


@dataclass(frozen=True)
class NavSimWindowSpec:
    sample_id: str
    sample_name: str
    log_name: str
    metadata_path: Path
    start_index: int
    current_frame_index: int
    current_frame_token: str
    scene_token: str
    scene_name: str
    source_indices: tuple[int, ...]
    num_frames: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create strict official NAVSIM navtrain CAM_F0 windows using OpenScene raw images. "
            "Each output sample is one 4-history + 10-future 14-frame window whose current token "
            "is listed in navtrain.yaml."
        )
    )
    parser.add_argument("--dataset-name", default="navsim")
    parser.add_argument("--metadata-root", type=Path, default=DEFAULT_METADATA_ROOT)
    parser.add_argument("--scene-filter", type=Path, default=DEFAULT_NAVTRAIN_FILTER)
    parser.add_argument(
        "--sensor-root", type=Path, default=DEFAULT_OPENSCENE_SENSOR_ROOT
    )
    parser.add_argument(
        "--output-samples-dir", type=Path, default=DEFAULT_OUTPUT_SAMPLES_DIR
    )
    parser.add_argument("--camera", default="CAM_F0")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--view-dir-name", default="view")
    parser.add_argument("--pose-dir-name", default="pose")
    parser.add_argument("--waypoint-horizon-sec", type=float, default=3.0)
    parser.add_argument("--waypoint-fps", type=float, default=20.0)
    parser.add_argument("--target-total-frames", type=int, default=None)
    parser.add_argument("--no-pad-short-scenes", action="store_true")
    parser.add_argument("--no-has-route", action="store_true")
    parser.add_argument(
        "--precheck-images",
        action="store_true",
        help="Check every source image while building the scene list. Actual frame writing always checks images.",
    )
    parser.add_argument("--num-workers", type=int, default=32)
    parser.add_argument("--progress-interval", type=int, default=25)
    parser.add_argument("--image-format", choices=("jpg",), default="jpg")
    parser.add_argument(
        "--frame-storage",
        choices=("hardlink", "copy"),
        default="hardlink",
        help="Hardlink is faster and saves disk; it falls back to copy when linking is not possible.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "yes", "1", "on"}:
        return True
    if normalized in {"false", "no", "0", "off"}:
        return False
    raise ValueError(f"invalid boolean value: {value}")


def parse_scene_filter(scene_filter_path: Path) -> SceneFilterConfig:
    if not scene_filter_path.is_file():
        raise FileNotFoundError(f"scene filter YAML not found: {scene_filter_path}")

    values: dict[str, Any] = {
        "num_history_frames": 4,
        "num_future_frames": 10,
        "frame_interval": 1,
        "has_route": True,
    }
    list_values: dict[str, list[str]] = {"log_names": [], "tokens": []}
    active_list: str | None = None
    for raw_line in scene_filter_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped in {"log_names:", "tokens:"}:
            active_list = stripped[:-1]
            continue
        if active_list is not None and raw_line and not raw_line.startswith(" "):
            active_list = None
        if active_list is not None:
            if stripped.startswith("- "):
                value = stripped[2:].strip()
                if value and value[0] in {"'", '"'} and value[-1] == value[0]:
                    value = value[1:-1]
                if value:
                    list_values[active_list].append(value)
            continue

        if ":" not in stripped:
            continue
        key, raw_value = stripped.split(":", 1)
        key = key.strip()
        raw_value = raw_value.strip()
        if (
            key in {"num_history_frames", "num_future_frames", "frame_interval"}
            and raw_value
        ):
            values[key] = int(raw_value)
        elif key == "has_route" and raw_value:
            values[key] = parse_bool(raw_value)

    log_names = list_values["log_names"]
    tokens = set(list_values["tokens"])
    if not log_names:
        raise RuntimeError(
            f"no log_names parsed from scene filter: {scene_filter_path}"
        )
    if not tokens:
        raise RuntimeError(f"no tokens parsed from scene filter: {scene_filter_path}")

    return SceneFilterConfig(
        log_names=log_names,
        tokens=tokens,
        num_history_frames=int(values["num_history_frames"]),
        num_future_frames=int(values["num_future_frames"]),
        frame_interval=int(values["frame_interval"]),
        has_route=bool(values["has_route"]),
    )


def load_pickle_records(path: Path) -> list[dict[str, Any]]:
    with path.open("rb") as handle:
        records = pickle.load(handle)
    if not isinstance(records, list):
        raise RuntimeError(f"metadata must be a list: {path}")
    return records


def camera_data_path(record: dict[str, Any], camera: str) -> str | None:
    cams = record.get("cams")
    if not isinstance(cams, dict):
        return None
    camera_data = cams.get(camera)
    if not isinstance(camera_data, dict):
        return None
    data_path = camera_data.get("data_path")
    return data_path if isinstance(data_path, str) and data_path else None


def has_route(record: dict[str, Any]) -> bool:
    return len(record.get("roadblock_ids") or []) > 0


def safe_sample_id(log_name: str, scene_name: str, token: str) -> str:
    scene_part = scene_name if scene_name else "scene"
    token_part = token if token else "unknown"
    return f"{log_name}__{scene_part}__{token_part}"


def missing_camera_count(records: list[dict[str, Any]], camera: str) -> int:
    return sum(1 for record in records if camera_data_path(record, camera) is None)


def missing_image_count(
    records: list[dict[str, Any]], config: OfficialNavSimConfig
) -> int:
    missing = 0
    for record in records:
        relative_path = camera_data_path(record, config.camera)
        if relative_path is None or not (config.sensor_root / relative_path).is_file():
            missing += 1
    return missing


def load_official_window_specs(
    config: OfficialNavSimConfig,
    scene_filter: SceneFilterConfig,
    limit: int | None,
) -> tuple[dict[Path, list[NavSimWindowSpec]], dict[str, Any]]:
    windows_by_metadata_path: dict[Path, list[NavSimWindowSpec]] = {}
    seen_tokens: set[str] = set()
    kept_tokens: set[str] = set()
    duplicate_tokens: list[str] = []
    stats: dict[str, Any] = {
        "logs_requested": len(scene_filter.log_names),
        "logs_found": 0,
        "missing_log_files": [],
        "records_seen": 0,
        "tokens_requested": len(scene_filter.tokens),
        "candidate_windows": 0,
        "matched_token_windows": 0,
        "kept_windows": 0,
        "dropped_short_windows": 0,
        "dropped_token_not_in_whitelist": 0,
        "dropped_no_route_windows": 0,
        "dropped_missing_camera_windows": 0,
        "dropped_missing_image_windows": 0,
        "duplicate_matched_tokens": [],
        "missing_tokens": [],
    }

    for log_name in scene_filter.log_names:
        metadata_path = config.metadata_root / f"{log_name}.pkl"
        if not metadata_path.is_file():
            stats["missing_log_files"].append(log_name)
            continue

        stats["logs_found"] += 1
        records = load_pickle_records(metadata_path)
        stats["records_seen"] += len(records)

        for start_index in range(0, len(records), config.frame_interval):
            stop_index = start_index + config.official_total_frames
            if stop_index > len(records):
                stats["dropped_short_windows"] += 1
                continue

            stats["candidate_windows"] += 1
            current_index = start_index + config.current_frame_index
            current_record = records[current_index]
            current_token = str(current_record.get("token") or "")
            if current_token not in scene_filter.tokens:
                stats["dropped_token_not_in_whitelist"] += 1
                continue

            stats["matched_token_windows"] += 1
            if current_token in seen_tokens:
                duplicate_tokens.append(current_token)
                continue
            seen_tokens.add(current_token)

            frame_records = records[start_index:stop_index]
            if config.has_route and not has_route(current_record):
                stats["dropped_no_route_windows"] += 1
                continue

            if missing_camera_count(frame_records, config.camera):
                stats["dropped_missing_camera_windows"] += 1
                continue

            if config.precheck_images and missing_image_count(frame_records, config):
                stats["dropped_missing_image_windows"] += 1
                continue

            scene_token = str(current_record.get("scene_token") or "")
            scene_name = str(current_record.get("scene_name") or scene_token)
            sample_name = safe_sample_id(log_name, scene_name, current_token)
            source_indices = tuple(range(start_index, stop_index))
            windows_by_metadata_path.setdefault(metadata_path, []).append(
                NavSimWindowSpec(
                    sample_id=current_token,
                    sample_name=sample_name,
                    log_name=log_name,
                    metadata_path=metadata_path,
                    start_index=start_index,
                    current_frame_index=config.current_frame_index,
                    current_frame_token=current_token,
                    scene_token=scene_token,
                    scene_name=scene_name,
                    source_indices=source_indices,
                    num_frames=config.official_total_frames,
                )
            )
            kept_tokens.add(current_token)
            stats["kept_windows"] += 1

            if limit is not None and stats["kept_windows"] >= limit:
                stats["limited"] = limit
                stats["duplicate_matched_tokens"] = duplicate_tokens[:100]
                stats["missing_tokens"] = sorted(scene_filter.tokens - kept_tokens)
                return windows_by_metadata_path, stats

    stats["duplicate_matched_tokens"] = duplicate_tokens[:100]
    stats["missing_tokens"] = sorted(scene_filter.tokens - kept_tokens)
    return windows_by_metadata_path, stats


def collect_frame_entries_allow_duplicates(
    records: list[dict[str, Any]], camera: str
) -> tuple[list[str], list[int]]:
    frame_paths: list[str] = []
    timestamps: list[int] = []
    for idx, record in enumerate(records):
        timestamp = parse_int(record.get("timestamp"))
        if timestamp is None:
            raise RuntimeError(f"record {idx} has no valid timestamp")
        data_path = camera_data_path(record, camera)
        if data_path is None:
            raise RuntimeError(f"record {idx} camera {camera} has no data_path")
        frame_paths.append(data_path)
        timestamps.append(timestamp)
    return frame_paths, timestamps


def build_output_records(
    records: list[dict[str, Any]], spec: NavSimWindowSpec, config: OfficialNavSimConfig
) -> tuple[list[dict[str, Any]], list[int], list[bool], list[str]]:
    if len(records) != config.official_total_frames:
        raise RuntimeError(
            f"window {spec.sample_id} has {len(records)} frames, expected {config.official_total_frames}"
        )

    output_records: list[dict[str, Any]] = []
    source_record_indices: list[int] = []
    padding_mask: list[bool] = []
    source_frame_tokens: list[str] = []

    for source_index, record in zip(spec.source_indices, records):
        item = copy.deepcopy(record)
        item["navsim_is_padding"] = False
        item["navsim_source_record_index"] = source_index
        item["navsim_source_frame_token"] = str(record.get("token") or "")
        item["navsim_window_start_index"] = spec.start_index
        item["navsim_current_frame_index"] = spec.current_frame_index
        item["navsim_current_frame_token"] = spec.current_frame_token
        output_records.append(item)
        source_record_indices.append(source_index)
        padding_mask.append(False)
        source_frame_tokens.append(str(record.get("token") or ""))

    return output_records, source_record_indices, padding_mask, source_frame_tokens


def frame_name(index: int, image_format: str) -> str:
    return f"frame_{index:06d}.{image_format}"


def materialize_frames(
    source_paths: list[Path], view_dir: Path, image_format: str, frame_storage: str
) -> int:
    if view_dir.exists():
        shutil.rmtree(view_dir)
    view_dir.mkdir(parents=True, exist_ok=True)

    for out_idx, source in enumerate(source_paths):
        if not source.is_file():
            raise FileNotFoundError(f"source frame not found: {source}")
        destination = view_dir / frame_name(out_idx, image_format)
        if frame_storage == "hardlink":
            try:
                os.link(source, destination)
            except OSError:
                shutil.copy2(source, destination)
        else:
            shutil.copy2(source, destination)

    return sum(1 for _ in view_dir.glob(f"frame_*.{image_format}"))


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise RuntimeError(f"JSON root must be a dict: {path}")
    return data


def annotate_pose_files(
    sample_dir: Path,
    records: list[dict[str, Any]],
    source_record_indices: list[int],
    padding_mask: list[bool],
    source_frame_tokens: list[str],
    spec: NavSimWindowSpec,
    config: OfficialNavSimConfig,
) -> None:
    pose_dir = sample_dir / config.pose_dir_name
    for frame_index, record in enumerate(records):
        pose_path = pose_dir / frame_name(frame_index, "json")
        pose_record = read_json(pose_path)
        is_padding = padding_mask[frame_index]
        pose_record["is_padding"] = is_padding
        pose_record["source_record_index"] = source_record_indices[frame_index]
        pose_record["source_frame_token"] = source_frame_tokens[frame_index]
        pose_record["window_start_index"] = spec.start_index
        pose_record["current_frame_index"] = spec.current_frame_index
        pose_record["current_frame_token"] = spec.current_frame_token
        pose_record["is_current_frame"] = frame_index == spec.current_frame_index
        pose_record["navsim_processing"] = {
            "source_schema": SOURCE_SCHEMA,
            "version": PREPROCESS_VERSION,
            "log_name": spec.log_name,
            "scene_token": spec.scene_token,
            "scene_name": spec.scene_name,
            "window_start_index": spec.start_index,
            "current_frame_index": spec.current_frame_index,
            "current_frame_token": spec.current_frame_token,
            "num_frames": spec.num_frames,
            "official_total_frames": config.official_total_frames,
            "target_total_frames": config.target_total_frames,
            "is_padding": is_padding,
            "source_record_index": source_record_indices[frame_index],
            "source_frame_token": source_frame_tokens[frame_index],
            "padding_source_token": record.get("navsim_padding_source_token"),
            "padding_index": record.get("navsim_padding_index"),
        }
        write_json(pose_path, pose_record)


def is_official_window_sample_complete(
    metadata_path: Path,
    view_dir: Path,
    pose_dir: Path,
    spec: NavSimWindowSpec,
    config: OfficialNavSimConfig,
) -> bool:
    if not is_sample_complete(
        metadata_path, view_dir, pose_dir, config.as_openscene_config()
    ):
        return False
    metadata = read_metadata(metadata_path)
    if metadata is None:
        return False
    source = metadata.get("source")
    preprocess = metadata.get("preprocess")
    view = metadata.get("view")
    if (
        not isinstance(source, dict)
        or not isinstance(preprocess, dict)
        or not isinstance(view, dict)
    ):
        return False
    return (
        source.get("source_schema") == SOURCE_SCHEMA
        and preprocess.get("version") == PREPROCESS_VERSION
        and source.get("scene_token") == spec.scene_token
        and source.get("log_name") == spec.log_name
        and source.get("current_frame_token") == spec.current_frame_token
        and source.get("sensor_root") == str(config.sensor_root)
        and parse_int(source.get("num_frames")) == spec.num_frames
        and parse_int(view.get("num_frames")) == spec.num_frames
    )


def build_navsim_metadata(
    spec: NavSimWindowSpec,
    records: list[dict[str, Any]],
    relative_frame_paths: list[str],
    timestamps: list[int],
    width: int,
    height: int,
    pose: dict[str, Any],
    source_record_indices: list[int],
    padding_mask: list[bool],
    source_frame_tokens: list[str],
    config: OfficialNavSimConfig,
) -> dict[str, Any]:
    metadata = build_metadata(
        clip_name=spec.sample_name,
        sample_id=spec.sample_id,
        source_path=config.sensor_root,
        metadata_path=spec.metadata_path,
        records=records,
        relative_frame_paths=relative_frame_paths,
        timestamps=timestamps,
        width=width,
        height=height,
        pose=pose,
        config=config.as_openscene_config(),
    )
    output_frame_tokens = [str(record.get("token") or "") for record in records]
    metadata["dataset_name"] = config.dataset_name
    metadata["source"]["dataset"] = "NavSim+OpenScene"
    metadata["source"]["source_schema"] = SOURCE_SCHEMA
    metadata["source"]["source_pkl"] = str(spec.metadata_path)
    metadata["source"]["sensor_root"] = str(config.sensor_root)
    metadata["source"]["log_name"] = spec.log_name
    metadata["source"]["scene_token"] = spec.scene_token
    metadata["source"]["scene_name"] = spec.scene_name
    metadata["source"]["window_start_index"] = spec.start_index
    metadata["source"]["current_frame_index"] = spec.current_frame_index
    metadata["source"]["current_frame_token"] = spec.current_frame_token
    metadata["source"]["navtrain_token_whitelisted"] = True
    metadata["source"]["estimated_fps"] = estimate_fps(timestamps)
    metadata["source"]["duration_sec"] = duration_sec(timestamps)
    metadata["source"]["num_frames"] = spec.num_frames
    metadata["source"]["original_num_frames"] = spec.num_frames
    metadata["source"]["output_num_frames"] = spec.num_frames
    metadata["source"]["padding_count"] = 0
    metadata["source"]["padding_mask"] = padding_mask
    metadata["source"]["source_record_indices"] = source_record_indices
    metadata["source"]["source_frame_tokens"] = source_frame_tokens
    metadata["source"]["output_frame_tokens"] = output_frame_tokens
    metadata["source"]["current_source_record_index"] = source_record_indices[
        spec.current_frame_index
    ]
    metadata["preprocess"] = {
        "version": PREPROCESS_VERSION,
        "tool": "tools/process_navsim_official.py",
        "mode": "official_navtrain_window",
        "num_history_frames": config.num_history_frames,
        "num_future_frames": config.num_future_frames,
        "official_total_frames": config.official_total_frames,
        "target_total_frames": config.target_total_frames,
        "current_frame_index": spec.current_frame_index,
        "frame_interval": config.frame_interval,
        "has_route": config.has_route,
        "pad_short_scenes": False,
        "frame_storage": config.frame_storage,
        "camera_source": "OpenScene raw sensor_blobs/trainval",
    }
    return metadata


def process_window(
    spec: NavSimWindowSpec,
    all_records: list[dict[str, Any]],
    config: OfficialNavSimConfig,
) -> dict[str, Any]:
    sample_dir = config.output_samples_dir / spec.sample_id
    metadata_output_path = sample_dir / "metadata.json"
    view_dir = sample_dir / config.view_dir_name
    pose_dir = sample_dir / config.pose_dir_name

    if not config.overwrite and is_official_window_sample_complete(
        metadata_output_path, view_dir, pose_dir, spec, config
    ):
        metadata = read_metadata(metadata_output_path) or {}
        pose = metadata.get("pose", {})
        num_frames = parse_int(metadata.get("view", {}).get("num_frames")) or 0
        return {
            "status": "skipped",
            "sample_id": spec.sample_id,
            "num_frames": num_frames,
            "pose_frames": num_frames,
            "valid_waypoint_frames": parse_int(pose.get("valid_waypoint_frames")) or 0,
            "invalid_waypoint_frames": parse_int(pose.get("invalid_waypoint_frames"))
            or 0,
            "padding_frames": 0,
        }

    if sample_dir.exists() and config.overwrite:
        shutil.rmtree(sample_dir)

    original_records = [all_records[index] for index in spec.source_indices]
    records, source_record_indices, padding_mask, source_frame_tokens = (
        build_output_records(original_records, spec, config)
    )
    relative_frame_paths, timestamps = collect_frame_entries_allow_duplicates(
        records, config.camera
    )
    source_frame_paths = [
        config.sensor_root / relative_path for relative_path in relative_frame_paths
    ]
    width, height = get_image_size(source_frame_paths[0])

    sample_dir.mkdir(parents=True, exist_ok=True)
    view_num_frames = materialize_frames(
        source_frame_paths, view_dir, config.image_format, config.frame_storage
    )
    if view_num_frames != len(records):
        raise RuntimeError(
            f"materialized {view_num_frames} frames, expected {len(records)}"
        )

    pose = write_pose_files(
        records=records,
        sample_id=spec.sample_id,
        sample_name=spec.sample_name,
        sample_dir=sample_dir,
        width=width,
        height=height,
        config=config.as_openscene_config(),
    )
    annotate_pose_files(
        sample_dir,
        records,
        source_record_indices,
        padding_mask,
        source_frame_tokens,
        spec,
        config,
    )
    metadata = build_navsim_metadata(
        spec=spec,
        records=records,
        relative_frame_paths=relative_frame_paths,
        timestamps=timestamps,
        width=width,
        height=height,
        pose=pose,
        source_record_indices=source_record_indices,
        padding_mask=padding_mask,
        source_frame_tokens=source_frame_tokens,
        config=config,
    )
    write_json(metadata_output_path, metadata)

    return {
        "status": "processed",
        "sample_id": spec.sample_id,
        "num_frames": view_num_frames,
        "pose_frames": pose["num_frames"],
        "valid_waypoint_frames": pose["valid_waypoint_frames"],
        "invalid_waypoint_frames": pose["invalid_waypoint_frames"],
        "padding_frames": 0,
    }


def empty_log_summary(metadata_path: Path, total: int) -> dict[str, Any]:
    return {
        "metadata_path": str(metadata_path),
        "total": total,
        "processed": 0,
        "skipped": 0,
        "failed": 0,
        "pose_frames": 0,
        "valid_waypoint_frames": 0,
        "invalid_waypoint_frames": 0,
        "padding_frames": 0,
        "failures": [],
    }


def process_log_windows(
    metadata_path: Path,
    window_specs: list[NavSimWindowSpec],
    config: OfficialNavSimConfig,
) -> dict[str, Any]:
    summary = empty_log_summary(metadata_path, len(window_specs))
    try:
        all_records = load_pickle_records(metadata_path)
    except Exception as exc:
        summary["failed"] = len(window_specs)
        summary["failures"].append(
            {"metadata_path": str(metadata_path), "error": str(exc)}
        )
        return summary

    for spec in window_specs:
        try:
            result = process_window(spec, all_records, config)
        except Exception as exc:
            result = {
                "status": "failed",
                "sample_id": spec.sample_id,
                "error": str(exc),
            }
        status = result.get("status")
        if status == "processed":
            summary["processed"] += 1
        elif status == "skipped":
            summary["skipped"] += 1
        else:
            summary["failed"] += 1
            if len(summary["failures"]) < 20:
                summary["failures"].append(result)
        summary["pose_frames"] += parse_int(result.get("pose_frames")) or 0
        summary["valid_waypoint_frames"] += (
            parse_int(result.get("valid_waypoint_frames")) or 0
        )
        summary["invalid_waypoint_frames"] += (
            parse_int(result.get("invalid_waypoint_frames")) or 0
        )
        summary["padding_frames"] += parse_int(result.get("padding_frames")) or 0
    return summary


def merge_log_summaries(log_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "total": 0,
        "processed": 0,
        "skipped": 0,
        "failed": 0,
        "pose_frames": 0,
        "valid_waypoint_frames": 0,
        "invalid_waypoint_frames": 0,
        "padding_frames": 0,
        "failures": [],
    }
    for log_summary in log_summaries:
        for key in (
            "total",
            "processed",
            "skipped",
            "failed",
            "pose_frames",
            "valid_waypoint_frames",
            "invalid_waypoint_frames",
            "padding_frames",
        ):
            summary[key] += parse_int(log_summary.get(key)) or 0
        summary["failures"].extend(log_summary.get("failures", [])[:20])
    summary["failures"] = summary["failures"][:100]
    return summary


def validate_args(args: argparse.Namespace) -> None:
    if args.num_workers < 1:
        raise ValueError("--num-workers must be >= 1")
    if args.progress_interval < 1:
        raise ValueError("--progress-interval must be >= 1")
    if args.target_total_frames is not None and args.target_total_frames < 1:
        raise ValueError("--target-total-frames must be >= 1")
    require_positive_finite(args.fps, "--fps")
    require_positive_finite(args.waypoint_horizon_sec, "--waypoint-horizon-sec")
    require_positive_finite(args.waypoint_fps, "--waypoint-fps")
    if not args.dataset_name:
        raise ValueError("--dataset-name must not be empty")


def main() -> None:
    args = parse_args()
    validate_args(args)
    scene_filter = parse_scene_filter(args.scene_filter)
    target_total_frames = args.target_total_frames or scene_filter.num_frames
    if target_total_frames != scene_filter.num_frames:
        raise ValueError(
            f"strict official navtrain processing requires target_total_frames={scene_filter.num_frames}, "
            f"got {target_total_frames}"
        )
    has_route_filter = scene_filter.has_route and not args.no_has_route

    config = OfficialNavSimConfig(
        dataset_name=args.dataset_name,
        metadata_root=args.metadata_root,
        sensor_root=args.sensor_root,
        output_samples_dir=args.output_samples_dir,
        camera=args.camera,
        fps=args.fps,
        view_dir_name=args.view_dir_name,
        pose_dir_name=args.pose_dir_name,
        waypoint_horizon_sec=args.waypoint_horizon_sec,
        waypoint_fps=args.waypoint_fps,
        image_format=args.image_format,
        num_history_frames=scene_filter.num_history_frames,
        num_future_frames=scene_filter.num_future_frames,
        frame_interval=scene_filter.frame_interval,
        has_route=has_route_filter,
        target_total_frames=target_total_frames,
        pad_short_scenes=False,
        precheck_images=args.precheck_images,
        frame_storage=args.frame_storage,
        overwrite=args.overwrite,
    )
    if not config.metadata_root.is_dir():
        raise FileNotFoundError(f"metadata root not found: {config.metadata_root}")
    if not config.sensor_root.is_dir():
        raise FileNotFoundError(
            f"OpenScene sensor root not found: {config.sensor_root}"
        )

    windows_by_metadata_path, window_stats = load_official_window_specs(
        config, scene_filter, args.limit
    )
    total_windows = sum(len(windows) for windows in windows_by_metadata_path.values())
    if not total_windows:
        raise RuntimeError(
            "no official NAVSIM navtrain windows matched the filter and OpenScene camera availability"
        )
    if args.limit is None:
        missing_tokens = window_stats.get("missing_tokens", [])
        duplicate_tokens = window_stats.get("duplicate_matched_tokens", [])
        if missing_tokens or duplicate_tokens:
            raise RuntimeError(
                f"official token matching failed: missing={len(missing_tokens)} duplicate={len(duplicate_tokens)}"
            )
        if total_windows != len(scene_filter.tokens):
            raise RuntimeError(
                f"kept {total_windows} windows, expected {len(scene_filter.tokens)} official tokens"
            )

    config.output_samples_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Processing {total_windows} official NAVSIM navtrain windows from {len(windows_by_metadata_path)} logs into "
        f"{config.output_samples_dir}",
        flush=True,
    )
    print(
        f"Config: official_total_frames={config.official_total_frames} target_total_frames={config.target_total_frames} "
        f"current_frame_index={config.current_frame_index} token_whitelist={len(scene_filter.tokens)} "
        f"camera={config.camera} frame_storage={config.frame_storage}",
        flush=True,
    )

    log_summaries: list[dict[str, Any]] = []
    if args.num_workers == 1:
        for done, (metadata_path, window_specs) in enumerate(
            windows_by_metadata_path.items(), start=1
        ):
            log_summary = process_log_windows(metadata_path, window_specs, config)
            log_summaries.append(log_summary)
            if (
                done == 1
                or done == len(windows_by_metadata_path)
                or done % args.progress_interval == 0
            ):
                print(
                    f"[{done}/{len(windows_by_metadata_path)}] processed={log_summary['processed']} "
                    f"skipped={log_summary['skipped']} failed={log_summary['failed']} {metadata_path.name}",
                    flush=True,
                )
    else:
        with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
            futures = {
                executor.submit(
                    process_log_windows, metadata_path, window_specs, config
                ): metadata_path
                for metadata_path, window_specs in windows_by_metadata_path.items()
            }
            for done, future in enumerate(as_completed(futures), start=1):
                metadata_path = futures[future]
                try:
                    log_summary = future.result()
                except Exception as exc:
                    log_summary = empty_log_summary(
                        metadata_path, len(windows_by_metadata_path[metadata_path])
                    )
                    log_summary["failed"] = len(windows_by_metadata_path[metadata_path])
                    log_summary["failures"].append(
                        {"metadata_path": str(metadata_path), "error": str(exc)}
                    )
                log_summaries.append(log_summary)
                if (
                    done == 1
                    or done == len(windows_by_metadata_path)
                    or done % args.progress_interval == 0
                    or log_summary["failed"]
                ):
                    print(
                        f"[{done}/{len(windows_by_metadata_path)}] processed={log_summary['processed']} "
                        f"skipped={log_summary['skipped']} failed={log_summary['failed']} {metadata_path.name}",
                        flush=True,
                    )

    summary = merge_log_summaries(log_summaries)
    summary.update(
        {
            "dataset_name": config.dataset_name,
            "camera": config.camera,
            "output_samples_dir": str(config.output_samples_dir),
            "metadata_root": str(config.metadata_root),
            "sensor_root": str(config.sensor_root),
            "scene_filter": str(args.scene_filter),
            "source_schema": SOURCE_SCHEMA,
            "preprocess_version": PREPROCESS_VERSION,
            "tokens_requested": len(scene_filter.tokens),
            "num_history_frames": config.num_history_frames,
            "num_future_frames": config.num_future_frames,
            "official_total_frames": config.official_total_frames,
            "target_total_frames": config.target_total_frames,
            "frame_interval": config.frame_interval,
            "has_route": config.has_route,
            "pad_short_scenes": config.pad_short_scenes,
            "precheck_images": config.precheck_images,
            "frame_storage": config.frame_storage,
            "window_stats": window_stats,
        }
    )
    summary_path = config.output_samples_dir / "process_navsim_official_summary.json"
    write_json(summary_path, summary)
    print(
        "Done: "
        f"processed={summary['processed']} skipped={summary['skipped']} failed={summary['failed']} "
        f"pose_frames={summary['pose_frames']} padding_frames={summary['padding_frames']} "
        f"valid_waypoint_frames={summary['valid_waypoint_frames']} "
        f"invalid_waypoint_frames={summary['invalid_waypoint_frames']} summary={summary_path}",
        flush=True,
    )
    if summary["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
