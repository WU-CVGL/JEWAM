#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This utility preprocesses OpenScene CAM_F0 JPG frame sequences into a
# V-JEPA-friendly 2 FPS full-resolution frame view and per-frame pose records.

from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

MICROSECONDS_PER_SECOND = 1_000_000


@dataclass(frozen=True)
class ProcessConfig:
    dataset_name: str
    index_path: Path
    sensor_root: Path
    metadata_root: Path
    output_dir: Path
    camera: str
    fps: float
    view_dir_name: str
    pose_dir_name: str
    waypoint_horizon_sec: float
    waypoint_fps: float
    image_format: str
    overwrite: bool


def parse_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def normalize_json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return normalize_json_value(value.tolist())
    if isinstance(value, np.generic):
        return normalize_json_value(value.item())
    if isinstance(value, dict):
        return {str(key): normalize_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize_json_value(item) for item in value]
    if isinstance(value, (bool, str)) or value is None:
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    return value


def read_metadata(metadata_path: Path) -> dict[str, Any] | None:
    try:
        with metadata_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def write_json(path: Path, data: dict[str, Any]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(normalize_json_value(data), handle, indent=2, sort_keys=True)
        handle.write("\n")
    tmp_path.replace(path)


def count_files(path: Path, pattern: str) -> int:
    return sum(1 for _ in path.glob(pattern))


def indexed_name(index: int, suffix: str) -> str:
    return f"frame_{index:06d}.{suffix}"


def is_sample_complete(
    metadata_path: Path,
    view_dir: Path,
    pose_dir: Path,
    config: ProcessConfig,
) -> bool:
    metadata = read_metadata(metadata_path)
    if metadata is None:
        return False

    view = metadata.get("view")
    pose = metadata.get("pose")
    if not isinstance(view, dict) or not isinstance(pose, dict):
        return False
    if (
        view.get("path") != config.view_dir_name
        or pose.get("path") != config.pose_dir_name
    ):
        return False
    if view.get("image_format") != config.image_format:
        return False
    if not math.isclose(parse_float(view.get("frame_rate")) or 0.0, config.fps):
        return False
    if not math.isclose(
        parse_float(pose.get("waypoint_fps")) or 0.0, config.waypoint_fps
    ):
        return False
    if not math.isclose(
        parse_float(pose.get("waypoint_horizon_sec")) or 0.0,
        config.waypoint_horizon_sec,
    ):
        return False

    expected_view_frames = parse_int(view.get("num_frames"))
    expected_pose_frames = parse_int(pose.get("num_frames"))
    if expected_view_frames is None or expected_view_frames <= 0:
        return False
    if expected_pose_frames != expected_view_frames:
        return False
    if not view_dir.is_dir() or not pose_dir.is_dir():
        return False
    if count_files(view_dir, f"frame_*.{config.image_format}") != expected_view_frames:
        return False
    if count_files(pose_dir, "frame_*.json") != expected_pose_frames:
        return False

    return all(
        (view_dir / indexed_name(index, config.image_format)).is_file()
        and (pose_dir / indexed_name(index, "json")).is_file()
        for index in range(expected_view_frames)
    )


def get_image_size(image_path: Path) -> tuple[int, int]:
    with Image.open(image_path) as image:
        return image.size


def require_positive_finite(value: float, field_name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{field_name} must be a positive finite value")


def require_matrix(value: Any, rows: int, columns: int, field_name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (rows, columns):
        raise RuntimeError(
            f"{field_name} must have shape {(rows, columns)}, got {matrix.shape}"
        )
    if not np.all(np.isfinite(matrix)):
        raise RuntimeError(f"{field_name} contains non-finite values")
    return matrix


def require_vector(value: Any, length: int, field_name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (length,):
        raise RuntimeError(
            f"{field_name} must have shape {(length,)}, got {vector.shape}"
        )
    if not np.all(np.isfinite(vector)):
        raise RuntimeError(f"{field_name} contains non-finite values")
    return vector


def rigid_inverse(transform: np.ndarray) -> np.ndarray:
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -(rotation.T @ translation)
    return inverse


def matrix_to_quaternion(matrix: np.ndarray) -> list[float]:
    rotation = matrix[:3, :3]
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * scale
        qx = (rotation[2, 1] - rotation[1, 2]) / scale
        qy = (rotation[0, 2] - rotation[2, 0]) / scale
        qz = (rotation[1, 0] - rotation[0, 1]) / scale
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        scale = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
        qw = (rotation[2, 1] - rotation[1, 2]) / scale
        qx = 0.25 * scale
        qy = (rotation[0, 1] + rotation[1, 0]) / scale
        qz = (rotation[0, 2] + rotation[2, 0]) / scale
    elif rotation[1, 1] > rotation[2, 2]:
        scale = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
        qw = (rotation[0, 2] - rotation[2, 0]) / scale
        qx = (rotation[0, 1] + rotation[1, 0]) / scale
        qy = 0.25 * scale
        qz = (rotation[1, 2] + rotation[2, 1]) / scale
    else:
        scale = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
        qw = (rotation[1, 0] - rotation[0, 1]) / scale
        qx = (rotation[0, 2] + rotation[2, 0]) / scale
        qy = (rotation[1, 2] + rotation[2, 1]) / scale
        qz = 0.25 * scale

    quaternion = np.asarray([qx, qy, qz, qw], dtype=np.float64)
    norm = float(np.linalg.norm(quaternion))
    if norm <= 0.0:
        raise RuntimeError("cannot convert a zero-norm rotation to quaternion")
    quaternion /= norm
    if quaternion[3] < 0.0:
        quaternion *= -1.0
    return [float(item) for item in quaternion]


def transform_from_rotation_translation(
    rotation: np.ndarray, translation: np.ndarray
) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def estimate_fps(timestamps: list[int]) -> float | None:
    if len(timestamps) < 2:
        return None
    duration = (timestamps[-1] - timestamps[0]) / MICROSECONDS_PER_SECOND
    if duration <= 0:
        return None
    return (len(timestamps) - 1) / duration


def duration_sec(timestamps: list[int]) -> float | None:
    if len(timestamps) < 2:
        return None
    duration = (timestamps[-1] - timestamps[0]) / MICROSECONDS_PER_SECOND
    return duration if duration >= 0.0 else None


def source_image_relative_path(
    record: dict[str, Any], camera: str, frame_index: int
) -> str:
    cams = record.get("cams")
    if not isinstance(cams, dict) or camera not in cams:
        raise RuntimeError(f"record {frame_index} has no camera {camera}")
    camera_data = cams[camera]
    if not isinstance(camera_data, dict):
        raise RuntimeError(f"record {frame_index} camera {camera} is not a dict")
    data_path = camera_data.get("data_path")
    if not isinstance(data_path, str) or not data_path:
        raise RuntimeError(f"record {frame_index} camera {camera} has no data_path")
    return data_path


def source_lidar_relative_path(record: dict[str, Any], frame_index: int) -> str | None:
    lidar_path = record.get("lidar_path")
    if lidar_path is None:
        return None
    if not isinstance(lidar_path, str) or not lidar_path:
        raise RuntimeError(f"record {frame_index} has invalid lidar_path")
    return lidar_path


def scene_name_for_record(record: dict[str, Any], frame_index: int) -> str:
    scene_name = record.get("scene_name")
    if not isinstance(scene_name, str) or not scene_name:
        raise RuntimeError(f"record {frame_index} has invalid scene_name")
    return scene_name


def ego2global_for_record(record: dict[str, Any], frame_index: int) -> np.ndarray:
    return require_matrix(
        record.get("ego2global"), 4, 4, f"records[{frame_index}].ego2global"
    )


def lidar2ego_for_record(record: dict[str, Any], frame_index: int) -> np.ndarray:
    return require_matrix(
        record.get("lidar2ego"), 4, 4, f"records[{frame_index}].lidar2ego"
    )


def camera_data_for_record(
    record: dict[str, Any], camera: str, frame_index: int
) -> dict[str, Any]:
    cams = record.get("cams")
    if not isinstance(cams, dict) or camera not in cams:
        raise RuntimeError(f"record {frame_index} has no camera {camera}")
    camera_data = cams[camera]
    if not isinstance(camera_data, dict):
        raise RuntimeError(f"record {frame_index} camera {camera} is not a dict")
    return camera_data


def derive_waypoints_bev(
    ego2globals: list[np.ndarray],
    timestamps_us: list[int],
    scene_names: list[str],
    frame_index: int,
    config: ProcessConfig,
) -> tuple[list[list[float]], str | None]:
    waypoint_count = int(round(config.waypoint_horizon_sec * config.waypoint_fps))
    current_scene_name = scene_names[frame_index]
    current_global_from_ego = ego2globals[frame_index]
    current_ego_from_global = rigid_inverse(current_global_from_ego)
    current_timestamp_us = timestamps_us[frame_index]

    source_points: list[tuple[float, float, float]] = []
    for future_index in range(frame_index, len(ego2globals)):
        if scene_names[future_index] != current_scene_name:
            break
        relative_time_sec = (
            timestamps_us[future_index] - current_timestamp_us
        ) / MICROSECONDS_PER_SECOND
        if source_points and relative_time_sec <= source_points[-1][0]:
            return [], f"non-increasing timestamp at frame {future_index}"
        current_ego_from_future_ego = (
            current_ego_from_global @ ego2globals[future_index]
        )
        translation = current_ego_from_future_ego[:3, 3]
        source_points.append(
            (relative_time_sec, float(translation[0]), float(translation[1]))
        )

    if len(source_points) < 2:
        future_count = max(0, len(source_points) - 1)
        return [], f"insufficient future ego poses: {future_count} < 1"

    waypoints = []
    source_index = 1
    time_tolerance_sec = 0.005
    for waypoint_index in range(waypoint_count):
        target_time_sec = (waypoint_index + 1) / config.waypoint_fps

        while (
            source_index < len(source_points)
            and source_points[source_index][0] < target_time_sec
        ):
            source_index += 1

        if source_index >= len(source_points):
            last_time_sec, last_x, last_y = source_points[-1]
            if target_time_sec <= last_time_sec + time_tolerance_sec:
                waypoints.append([last_x, last_y])
            break

        right_time_sec, right_x, right_y = source_points[source_index]
        if abs(target_time_sec - right_time_sec) <= time_tolerance_sec:
            waypoints.append([right_x, right_y])
            continue

        left_time_sec, left_x, left_y = source_points[source_index - 1]
        if target_time_sec < left_time_sec - time_tolerance_sec:
            break
        if right_time_sec <= left_time_sec:
            return waypoints, f"non-increasing timestamp at frame {source_index}"

        alpha = (target_time_sec - left_time_sec) / (right_time_sec - left_time_sec)
        waypoints.append(
            [left_x + alpha * (right_x - left_x), left_y + alpha * (right_y - left_y)]
        )

    if len(waypoints) != waypoint_count:
        return (
            waypoints,
            f"insufficient interpolated waypoints: {len(waypoints)} < {waypoint_count}",
        )
    return waypoints, None


def build_pose_record(
    record: dict[str, Any],
    sample_id: str,
    sample_name: str,
    frame_index: int,
    ego2globals: list[np.ndarray],
    timestamps_us: list[int],
    scene_names: list[str],
    width: int,
    height: int,
    config: ProcessConfig,
) -> dict[str, Any]:
    timestamp_us = timestamps_us[frame_index]
    camera_data = camera_data_for_record(record, config.camera, frame_index)
    relative_image_path = source_image_relative_path(record, config.camera, frame_index)
    relative_lidar_path = source_lidar_relative_path(record, frame_index)
    source_image_path = config.sensor_root / relative_image_path
    source_lidar_path = (
        config.sensor_root / relative_lidar_path
        if relative_lidar_path is not None
        else None
    )

    intrinsic = require_matrix(
        camera_data.get("cam_intrinsic"),
        3,
        3,
        f"records[{frame_index}].cams[{config.camera}].cam_intrinsic",
    )
    sensor2lidar_rotation = require_matrix(
        camera_data.get("sensor2lidar_rotation"),
        3,
        3,
        f"records[{frame_index}].cams[{config.camera}].sensor2lidar_rotation",
    )
    sensor2lidar_translation = require_vector(
        camera_data.get("sensor2lidar_translation"),
        3,
        f"records[{frame_index}].cams[{config.camera}].sensor2lidar_translation",
    )
    lidar_from_camera = transform_from_rotation_translation(
        sensor2lidar_rotation, sensor2lidar_translation
    )
    global_from_ego = ego2globals[frame_index]
    ego_from_lidar = lidar2ego_for_record(record, frame_index)
    global_from_camera = global_from_ego @ ego_from_lidar @ lidar_from_camera
    camera_from_global = rigid_inverse(global_from_camera)
    camera_from_ego = camera_from_global @ global_from_ego
    ego_from_camera = rigid_inverse(camera_from_ego)
    qx, qy, qz, qw = matrix_to_quaternion(global_from_ego)
    waypoints_bev, waypoint_error = derive_waypoints_bev(
        ego2globals, timestamps_us, scene_names, frame_index, config
    )

    record_token = record.get("token")
    scene_token = record.get("scene_token")
    log_token = record.get("log_token")
    frame_idx = parse_int(record.get("frame_idx"))
    distortion = camera_data.get("distortion")

    pose_record: dict[str, Any] = {
        "sample_id": sample_id,
        "clip_id": sample_name,
        "view_frame_index": frame_index,
        "image_path": str(
            Path(config.view_dir_name) / indexed_name(frame_index, config.image_format)
        ),
        "camera_name": config.camera,
        "source_frame_index": frame_index,
        "source_image_path": str(source_image_path),
        "source_lidar_path": (
            str(source_lidar_path) if source_lidar_path is not None else None
        ),
        "frame_token": str(record_token) if record_token is not None else "",
        "timestamp_sec": timestamp_us / MICROSECONDS_PER_SECOND,
        "timestamp_us": timestamp_us,
        "camera_intrinsics": {
            "model": "pinhole",
            "matrix": intrinsic,
            "width": width,
            "height": height,
            "fx": intrinsic[0, 0],
            "fy": intrinsic[1, 1],
            "cx": intrinsic[0, 2],
            "cy": intrinsic[1, 2],
            "distortion": distortion,
            "source": f"record.cams[{config.camera}].cam_intrinsic",
        },
        "camera_extrinsics": {
            "coordinate_frame": "camera_from_openscene_global",
            "matrix": camera_from_global,
            "camera_from_ego_matrix": camera_from_ego,
            "ego_from_camera_matrix": ego_from_camera,
            "source": f"record.cams[{config.camera}].sensor2lidar + record.lidar2ego + record.ego2global",
        },
        "ego_pose": {
            "coordinate_frame": "openscene_global",
            "timestamp_sec": timestamp_us / MICROSECONDS_PER_SECOND,
            "timestamp_us": timestamp_us,
            "x": global_from_ego[0, 3],
            "y": global_from_ego[1, 3],
            "z": global_from_ego[2, 3],
            "qx": qx,
            "qy": qy,
            "qz": qz,
            "qw": qw,
            "source": "record.ego2global",
        },
        "ego_pose_matrix": global_from_ego,
        "camera_pose_matrix": global_from_camera,
        "camera_pose_coordinate_frame": "openscene_global_from_camera",
        "vehicle_state": {
            "can_bus": record.get("can_bus"),
            "ego_dynamic_state": record.get("ego_dynamic_state"),
            "driving_command": record.get("driving_command"),
            "traffic_lights": record.get("traffic_lights"),
        },
        "waypoint_spec": {
            "coordinate_frame": "current_ego_bev",
            "x_axis": "forward",
            "y_axis": "left",
            "unit": "meter",
            "horizon_sec": config.waypoint_horizon_sec,
            "fps": config.waypoint_fps,
            "num_points": int(round(config.waypoint_horizon_sec * config.waypoint_fps)),
            "source": "OpenScene ego2global future frames linearly interpolated by timestamp within scene_name",
            "source_fps": config.fps,
            "interpolated": True,
            "interpolation": "linear_xy_in_current_ego",
        },
        "waypoints_valid": waypoint_error is None,
        "waypoints_bev": waypoints_bev,
        "openscene": {
            "scene_name": scene_names[frame_index],
            "scene_token": str(scene_token) if scene_token is not None else "",
            "log_name": str(record.get("log_name", "")),
            "log_token": str(log_token) if log_token is not None else "",
            "frame_idx": frame_idx,
            "map_location": str(record.get("map_location", "")),
            "vehicle_name": str(record.get("vehicle_name", "")),
            "sample_prev": record.get("sample_prev"),
            "sample_next": record.get("sample_next"),
        },
    }
    if waypoint_error is not None:
        pose_record["waypoint_error"] = waypoint_error
    return pose_record


def write_pose_files(
    records: list[dict[str, Any]],
    sample_id: str,
    sample_name: str,
    sample_dir: Path,
    width: int,
    height: int,
    config: ProcessConfig,
) -> dict[str, Any]:
    pose_dir = sample_dir / config.pose_dir_name
    if pose_dir.exists():
        shutil.rmtree(pose_dir)
    pose_dir.mkdir(parents=True, exist_ok=True)

    timestamps_us: list[int] = []
    scene_names: list[str] = []
    ego2globals: list[np.ndarray] = []
    for frame_index, record in enumerate(records):
        timestamp_us = parse_int(record.get("timestamp"))
        if timestamp_us is None:
            raise RuntimeError(f"record {frame_index} has no valid timestamp")
        scene_name = scene_name_for_record(record, frame_index)
        if (
            timestamps_us
            and scene_names[-1] == scene_name
            and timestamp_us <= timestamps_us[-1]
        ):
            raise RuntimeError(
                f"record {frame_index} has non-increasing timestamp in scene {scene_name}"
            )
        timestamps_us.append(timestamp_us)
        scene_names.append(scene_name)
        ego2globals.append(ego2global_for_record(record, frame_index))

    valid_waypoint_frames = 0
    invalid_waypoint_frames = 0
    for frame_index, record in enumerate(records):
        pose_record = build_pose_record(
            record=record,
            sample_id=sample_id,
            sample_name=sample_name,
            frame_index=frame_index,
            ego2globals=ego2globals,
            timestamps_us=timestamps_us,
            scene_names=scene_names,
            width=width,
            height=height,
            config=config,
        )
        if pose_record["waypoints_valid"]:
            valid_waypoint_frames += 1
        else:
            invalid_waypoint_frames += 1
        write_json(pose_dir / indexed_name(frame_index, "json"), pose_record)

    return {
        "path": config.pose_dir_name,
        "frame_pattern": "frame_%06d.json",
        "num_frames": len(records),
        "valid_waypoint_frames": valid_waypoint_frames,
        "invalid_waypoint_frames": invalid_waypoint_frames,
        "waypoint_horizon_sec": config.waypoint_horizon_sec,
        "waypoint_fps": config.waypoint_fps,
        "waypoint_num_points": int(
            round(config.waypoint_horizon_sec * config.waypoint_fps)
        ),
        "coordinate_frame": "current_ego_bev",
        "source": "OpenScene ego2global future frames linearly interpolated by timestamp within scene_name",
        "source_fps": config.fps,
        "interpolated": True,
        "interpolation": "linear_xy_in_current_ego",
    }


def build_metadata(
    clip_name: str,
    sample_id: str,
    source_path: Path,
    metadata_path: Path,
    records: list[dict[str, Any]],
    relative_frame_paths: list[str],
    timestamps: list[int],
    width: int,
    height: int,
    pose: dict[str, Any],
    config: ProcessConfig,
) -> dict[str, Any]:
    scene_names = sorted(
        {
            str(record.get("scene_name", ""))
            for record in records
            if record.get("scene_name")
        }
    )
    scene_tokens = sorted(
        {
            str(record.get("scene_token", ""))
            for record in records
            if record.get("scene_token")
        }
    )
    map_locations = sorted(
        {
            str(record.get("map_location", ""))
            for record in records
            if record.get("map_location")
        }
    )
    frame_tokens = [str(record.get("token", "")) for record in records]

    source = {
        "dataset": "OpenScene",
        "source_schema": "openscene-v1.1",
        "clip_name": clip_name,
        "camera": config.camera,
        "fps": config.fps,
        "estimated_fps": estimate_fps(timestamps),
        "duration_sec": duration_sec(timestamps),
        "num_frames": len(relative_frame_paths),
        "width": width,
        "height": height,
        "timestamp_start": timestamps[0],
        "timestamp_end": timestamps[-1],
        "scene_names": scene_names,
        "scene_tokens": scene_tokens,
        "map_locations": map_locations,
        "frame_tokens": frame_tokens,
        "frame_paths": relative_frame_paths,
        "timestamps": timestamps,
    }

    return {
        "dataset_name": config.dataset_name,
        "sample_name": clip_name,
        "sample_id": sample_id,
        "source_path": str(source_path),
        "metadata_path": str(metadata_path),
        "source": source,
        "view": {
            "type": "frames",
            "path": config.view_dir_name,
            "frame_rate": config.fps,
            "width": width,
            "height": height,
            "num_frames": len(relative_frame_paths),
            "image_format": config.image_format,
            "frame_pattern": f"frame_%06d.{config.image_format}",
            "resize": None,
        },
        "pose": pose,
        "preprocess": {
            "version": "v1",
            "tool": "tools/process_openscene.py",
        },
    }
