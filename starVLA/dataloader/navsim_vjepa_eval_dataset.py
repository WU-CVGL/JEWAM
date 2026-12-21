"""NAVSIM validation dataset for VJEPA history-rollout evaluation."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, ListConfig, OmegaConf
from PIL import Image
from torch.utils.data import Dataset


def ensure_navsim_import_path() -> Path:
    """Make the vendored NAVSIM package importable as `navsim`."""
    eval_root = Path(__file__).resolve().parents[1] / "eval"
    eval_root_str = str(eval_root)
    if eval_root_str not in sys.path:
        sys.path.insert(0, eval_root_str)
    return eval_root


ensure_navsim_import_path()

from navsim.common.dataclasses import SceneFilter, SensorConfig  # noqa: E402
from navsim.common.dataloader import MetricCacheLoader, SceneLoader  # noqa: E402


def collate_fn(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return batch


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _to_plain(value: Any) -> Any:
    if hasattr(value, "unwrap"):
        value = value.unwrap()
    if isinstance(value, (DictConfig, ListConfig)):
        return OmegaConf.to_container(value, resolve=True)
    return value


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _optional_int(value: Any, default: int | None = None) -> int | None:
    if value is None:
        return default
    if isinstance(value, str) and value.lower() in {"", "none", "null"}:
        return default
    return int(value)


def _resolve_path(
    value: Any, *, base_dir: Path, output_dir: Path | None = None
) -> Path:
    if value is None:
        raise ValueError("Cannot resolve a null path.")
    path_text = str(value)
    if output_dir is not None:
        path_text = path_text.replace("${output_dir}", str(output_dir))
    path = Path(path_text).expanduser()
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def _first_existing_path(candidates: list[Path], fallback: Path) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return fallback


def _default_openscene_root() -> Path:
    env_root = os.environ.get("OPENSCENE_DATA_ROOT")
    if env_root:
        return Path(env_root).expanduser()
    return _repo_root() / "data/datasets/openscene"


def _default_navsim_exp_root() -> Path:
    env_root = os.environ.get("NAVSIM_EXP_ROOT")
    if env_root:
        return Path(env_root).expanduser()
    return _repo_root() / "outputs" / "navsim_exp"


def _as_pil_image(image: np.ndarray) -> Image.Image:
    if image is None:
        raise ValueError("NAVSIM cam_f0 image is missing.")
    image_array = np.asarray(image)
    if image_array.dtype != np.uint8:
        if image_array.max(initial=0) <= 1.0:
            image_array = image_array * 255.0
        image_array = np.clip(image_array, 0, 255).astype(np.uint8)
    return Image.fromarray(image_array).convert("RGB")


def _yaw_to_xyzw_quaternion(yaw: np.ndarray) -> np.ndarray:
    quaternion = np.zeros((yaw.shape[0], 4), dtype=np.float32)
    quaternion[:, 2] = np.sin(yaw * 0.5)
    quaternion[:, 3] = np.cos(yaw * 0.5)
    return quaternion


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _normalize_ego_state_coordinate_mode(value: Any) -> str:
    mode = str(value if value is not None else "raw").lower()
    if mode in {"none", "identity"}:
        mode = "raw"
    if mode not in {"raw", "current_frame"}:
        raise ValueError(
            "ego_state_coordinate_mode must be one of ['raw', 'current_frame'], "
            f"got {value!r}."
        )
    return mode


def _normalize_ego_state_value_normalization(value: Any) -> str:
    mode = str(value if value is not None else "none").lower()
    if mode in {"raw", "identity"}:
        mode = "none"
    if mode != "none":
        raise ValueError(
            "ego_state_value_normalization currently supports only 'none', "
            f"got {value!r}."
        )
    return mode


def _rotate_ego_dynamic_vectors_to_reference_frame(
    ego_pose_matrix: np.ndarray,
    ego_velocity: np.ndarray,
    ego_acceleration: np.ndarray,
    reference_frame_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    if ego_pose_matrix.ndim != 3 or ego_pose_matrix.shape[1:] != (4, 4):
        raise ValueError(
            f"Expected ego_pose_matrix shape [T, 4, 4], got {ego_pose_matrix.shape}."
        )
    frame_count = ego_pose_matrix.shape[0]
    if reference_frame_index < 0 or reference_frame_index >= frame_count:
        raise ValueError(
            f"ego_state_reference_frame_index={reference_frame_index} is outside "
            f"the available {frame_count} frames."
        )
    if ego_velocity.shape != (frame_count, 2):
        raise ValueError(
            f"Expected ego_velocity shape {(frame_count, 2)}, got {ego_velocity.shape}."
        )
    if ego_acceleration.shape != (frame_count, 2):
        raise ValueError(
            f"Expected ego_acceleration shape {(frame_count, 2)}, got {ego_acceleration.shape}."
        )

    relative_matrices = np.linalg.inv(
        ego_pose_matrix[reference_frame_index].astype(np.float64)
    ) @ ego_pose_matrix.astype(np.float64)
    rotations = relative_matrices[:, :2, :2].astype(np.float32, copy=False)
    rotated_velocity = np.einsum("tij,tj->ti", rotations, ego_velocity).astype(
        np.float32, copy=False
    )
    rotated_acceleration = np.einsum("tij,tj->ti", rotations, ego_acceleration).astype(
        np.float32, copy=False
    )
    return rotated_velocity, rotated_acceleration


def _build_first_frame_ego_poses(agent_input: Any, context_frames: int) -> np.ndarray:
    ego_poses, _ = _build_first_frame_ego_pose_data(agent_input, context_frames)
    return ego_poses


def _build_first_frame_ego_pose_data(
    agent_input: Any, context_frames: int
) -> tuple[np.ndarray, np.ndarray]:
    current_frame_poses = np.asarray(
        [status.ego_pose for status in agent_input.ego_statuses[:context_frames]],
        dtype=np.float32,
    )
    if current_frame_poses.shape != (context_frames, 3):
        raise ValueError(
            f"Expected NAVSIM ego poses shape {(context_frames, 3)}, got {current_frame_poses.shape}."
        )

    first_xy = current_frame_poses[0, :2]
    first_yaw = current_frame_poses[0, 2]
    delta_xy = current_frame_poses[:, :2] - first_xy[None, :]
    cos_yaw = np.cos(first_yaw)
    sin_yaw = np.sin(first_yaw)

    first_frame_xy = np.empty((context_frames, 2), dtype=np.float32)
    first_frame_xy[:, 0] = (cos_yaw * delta_xy[:, 0]) + (sin_yaw * delta_xy[:, 1])
    first_frame_xy[:, 1] = (-sin_yaw * delta_xy[:, 0]) + (cos_yaw * delta_xy[:, 1])
    first_frame_yaw = _wrap_angle(current_frame_poses[:, 2] - first_yaw).astype(
        np.float32
    )

    ego_poses = np.zeros((context_frames, 7), dtype=np.float32)
    ego_poses[:, :2] = first_frame_xy
    ego_poses[:, 3:7] = _yaw_to_xyzw_quaternion(first_frame_yaw)

    cos_relative_yaw = np.cos(first_frame_yaw)
    sin_relative_yaw = np.sin(first_frame_yaw)
    ego_pose_matrices = np.zeros((context_frames, 4, 4), dtype=np.float32)
    ego_pose_matrices[:, 0, 0] = cos_relative_yaw
    ego_pose_matrices[:, 0, 1] = -sin_relative_yaw
    ego_pose_matrices[:, 1, 0] = sin_relative_yaw
    ego_pose_matrices[:, 1, 1] = cos_relative_yaw
    ego_pose_matrices[:, 2, 2] = 1.0
    ego_pose_matrices[:, 3, 3] = 1.0
    ego_pose_matrices[:, :2, 3] = first_frame_xy
    return ego_poses, ego_pose_matrices


def _build_ego_state_data(
    agent_input: Any,
    context_frames: int,
    ego_pose_matrix: np.ndarray,
    coordinate_mode: str,
    reference_frame_index: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ego_statuses = agent_input.ego_statuses[:context_frames]
    ego_velocity = np.asarray(
        [status.ego_velocity for status in ego_statuses], dtype=np.float32
    )
    ego_acceleration = np.asarray(
        [status.ego_acceleration for status in ego_statuses], dtype=np.float32
    )
    driving_command = np.asarray(
        [status.driving_command for status in ego_statuses], dtype=np.float32
    )
    if ego_velocity.shape != (context_frames, 2):
        raise ValueError(
            f"Expected NAVSIM ego_velocity shape {(context_frames, 2)}, got {ego_velocity.shape}."
        )
    if ego_acceleration.shape != (context_frames, 2):
        raise ValueError(
            f"Expected NAVSIM ego_acceleration shape {(context_frames, 2)}, got {ego_acceleration.shape}."
        )
    if driving_command.shape != (context_frames, 4):
        raise ValueError(
            f"Expected NAVSIM driving_command shape {(context_frames, 4)}, got {driving_command.shape}."
        )
    if coordinate_mode == "current_frame":
        if reference_frame_index is None:
            raise ValueError(
                "ego_state_reference_frame_index must be set when "
                "ego_state_coordinate_mode='current_frame'."
            )
        ego_velocity, ego_acceleration = _rotate_ego_dynamic_vectors_to_reference_frame(
            ego_pose_matrix,
            ego_velocity,
            ego_acceleration,
            reference_frame_index,
        )
    ego_state = np.concatenate(
        [ego_velocity, ego_acceleration, driving_command], axis=-1
    ).astype(np.float32, copy=False)
    return ego_velocity, ego_acceleration, driving_command, ego_state


def _load_scene_filter(
    split: str,
    *,
    context_frames: int,
    future_frames: int,
    frame_interval: int,
    max_scenes: int | None,
) -> SceneFilter:
    filter_path = (
        _repo_root()
        / "starVLA"
        / "eval"
        / "navsim"
        / "planning"
        / "script"
        / "config"
        / "common"
        / "train_test_split"
        / "scene_filter"
        / f"{split}.yaml"
    )
    if not filter_path.is_file():
        raise FileNotFoundError(f"NAVSIM scene filter config not found: {filter_path}")

    filter_cfg = OmegaConf.to_container(OmegaConf.load(filter_path), resolve=True)
    if not isinstance(filter_cfg, dict):
        raise TypeError(f"Invalid NAVSIM scene filter config: {filter_path}")

    filter_cfg = {
        key: value for key, value in filter_cfg.items() if not key.startswith("_")
    }
    filter_cfg["num_history_frames"] = int(context_frames)
    filter_cfg["num_future_frames"] = int(future_frames)
    filter_cfg["frame_interval"] = int(frame_interval)
    filter_cfg["max_scenes"] = max_scenes
    return SceneFilter(**filter_cfg)


class NavsimVJepaEvalDataset(Dataset):
    """Dataset that adapts NAVSIM AgentInput into VJEPA history-rollout examples."""

    def __init__(
        self,
        navsim_log_path: Path | str,
        original_sensor_path: Path | str,
        metric_cache_path: Path | str,
        split: str = "navtest",
        data_split: str = "test",
        max_scenes: int | None = 100,
        context_frames: int = 4,
        future_frames: int = 10,
        frame_interval: int = 1,
        ego_state_coordinate_mode: str = "raw",
        ego_state_reference_frame_index: int | None = None,
        ego_state_value_normalization: str = "none",
    ) -> None:
        self.navsim_log_path = Path(navsim_log_path)
        self.original_sensor_path = Path(original_sensor_path)
        self.metric_cache_path = Path(metric_cache_path)
        self.split = str(split)
        self.data_split = str(data_split)
        self.max_scenes = max_scenes
        self.context_frames = int(context_frames)
        self.future_frames = int(future_frames)
        self.frame_interval = int(frame_interval)
        self.ego_state_coordinate_mode = _normalize_ego_state_coordinate_mode(
            ego_state_coordinate_mode
        )
        self.ego_state_reference_frame_index = ego_state_reference_frame_index
        self.ego_state_value_normalization = _normalize_ego_state_value_normalization(
            ego_state_value_normalization
        )
        if self.ego_state_coordinate_mode == "current_frame":
            if self.ego_state_reference_frame_index is None:
                raise ValueError(
                    "ego_state_reference_frame_index must be set when "
                    "ego_state_coordinate_mode='current_frame'."
                )
            if self.ego_state_reference_frame_index < 0:
                raise ValueError(
                    "ego_state_reference_frame_index must be non-negative, got "
                    f"{self.ego_state_reference_frame_index}."
                )
            if self.ego_state_reference_frame_index >= self.context_frames:
                raise ValueError(
                    f"ego_state_reference_frame_index={self.ego_state_reference_frame_index} "
                    f"is outside context_frames={self.context_frames}."
                )

        for path_name, path in (
            ("navsim_log_path", self.navsim_log_path),
            ("original_sensor_path", self.original_sensor_path),
            ("metric_cache_path", self.metric_cache_path),
        ):
            if not path.exists():
                raise FileNotFoundError(f"NAVSIM {path_name} does not exist: {path}")

        self.scene_filter = _load_scene_filter(
            self.split,
            context_frames=self.context_frames,
            future_frames=self.future_frames,
            frame_interval=self.frame_interval,
            max_scenes=self.max_scenes,
        )
        self.sensor_config = SensorConfig(
            cam_f0=list(range(self.context_frames)),
            cam_l0=False,
            cam_l1=False,
            cam_l2=False,
            cam_r0=False,
            cam_r1=False,
            cam_r2=False,
            cam_b0=False,
            lidar_pc=False,
        )
        self.scene_loader = SceneLoader(
            original_sensor_path=self.original_sensor_path,
            data_path=self.navsim_log_path,
            scene_filter=self.scene_filter,
            sensor_config=self.sensor_config,
        )
        self.metric_cache_loader = MetricCacheLoader(self.metric_cache_path)

        metric_tokens = set(self.metric_cache_loader.tokens)
        self.tokens = [
            token
            for token in self.scene_loader.tokens_stage_one
            if token in metric_tokens
        ]
        if not self.tokens:
            raise RuntimeError(
                "No overlapping NAVSIM tokens between the scene split and metric cache. "
                f"split={self.split}, navsim_log_path={self.navsim_log_path}, "
                f"metric_cache_path={self.metric_cache_path}."
            )

    @classmethod
    def from_config(
        cls, data_cfg: Any, output_dir: Path | str | None = None
    ) -> "NavsimVJepaEvalDataset":
        cfg = _to_plain(data_cfg)
        output_path = Path(output_dir).resolve() if output_dir is not None else None
        base_dir = _repo_root()

        split = str(_cfg_get(cfg, "split", "navtest"))
        data_split = str(_cfg_get(cfg, "data_split", "test"))
        max_scenes_cfg = _cfg_get(cfg, "max_scenes", _cfg_get(cfg, "max_scene", 100))
        max_scenes = _optional_int(max_scenes_cfg, None)
        context_frames = int(_cfg_get(cfg, "context_frames", 4))
        future_frames = int(_cfg_get(cfg, "future_frames", 10))
        frame_interval = int(_cfg_get(cfg, "frame_interval", 1))
        ego_state_coordinate_mode = _cfg_get(cfg, "ego_state_coordinate_mode", "raw")
        ego_state_reference_frame_index = _optional_int(
            _cfg_get(cfg, "ego_state_reference_frame_index", None), None
        )
        ego_state_value_normalization = _cfg_get(
            cfg, "ego_state_value_normalization", "none"
        )
        openscene_root = _resolve_path(
            _cfg_get(cfg, "openscene_root", _default_openscene_root()),
            base_dir=base_dir,
            output_dir=output_path,
        )
        navsim_exp_root = _resolve_path(
            _cfg_get(cfg, "navsim_exp_root", _default_navsim_exp_root()),
            base_dir=base_dir,
            output_dir=output_path,
        )

        navsim_input_root_cfg = _cfg_get(cfg, "navsim_input_root", None)
        if navsim_input_root_cfg is None:
            if output_path is None:
                raise ValueError(
                    "`navsim_input_root` must be configured when output_dir is unavailable."
                )
            navsim_input_root = output_path / "navsim_inputs"
        else:
            navsim_input_root = _resolve_path(
                navsim_input_root_cfg, base_dir=base_dir, output_dir=output_path
            )

        navsim_log_cfg = _cfg_get(cfg, "navsim_log_path", None)
        if navsim_log_cfg is None:
            navsim_log_path = _first_existing_path(
                [
                    openscene_root / "meta_datas" / data_split,
                    navsim_input_root / "navsim_logs" / data_split,
                    navsim_input_root / "meta_datas" / data_split,
                ],
                openscene_root / "meta_datas" / data_split,
            )
        else:
            navsim_log_path = _resolve_path(
                navsim_log_cfg, base_dir=base_dir, output_dir=output_path
            )

        original_sensor_cfg = _cfg_get(cfg, "original_sensor_path", None)
        if original_sensor_cfg is None:
            original_sensor_path = _first_existing_path(
                [
                    openscene_root / "sensor_blobs" / data_split,
                    navsim_input_root / "sensor_blobs" / data_split,
                ],
                openscene_root / "sensor_blobs" / data_split,
            )
        else:
            original_sensor_path = _resolve_path(
                original_sensor_cfg, base_dir=base_dir, output_dir=output_path
            )

        metric_cache_cfg = _cfg_get(cfg, "metric_cache_path", None)
        metric_cache_base_suffix = f"fi{frame_interval}"
        metric_cache_suffix = metric_cache_base_suffix
        if max_scenes is not None:
            metric_cache_suffix = f"{metric_cache_suffix}_max{max_scenes}"

        metric_cache_candidates = []
        if metric_cache_cfg is not None:
            metric_cache_candidates.append(
                _resolve_path(
                    metric_cache_cfg, base_dir=base_dir, output_dir=output_path
                )
            )
        metric_cache_candidates.append(navsim_input_root / "metric_cache")
        if output_path is not None:
            output_navsim_exp_root = output_path.parent / "navsim_exp"
            metric_cache_candidates.extend(
                [
                    output_navsim_exp_root
                    / f"metric_cache_{split}_{metric_cache_suffix}",
                    output_navsim_exp_root
                    / f"metric_cache_{split}_{metric_cache_base_suffix}",
                ]
            )
        metric_cache_candidates.extend(
            [
                navsim_exp_root / f"metric_cache_{split}_{metric_cache_suffix}",
                navsim_exp_root / f"metric_cache_{split}_{metric_cache_base_suffix}",
            ]
        )
        if metric_cache_cfg is None:
            metric_cache_path = _first_existing_path(
                metric_cache_candidates,
                navsim_input_root / "metric_cache",
            )
        else:
            explicit_metric_cache_path = metric_cache_candidates[0]
            metric_cache_path = _first_existing_path(
                metric_cache_candidates,
                explicit_metric_cache_path,
            )

        return cls(
            navsim_log_path=navsim_log_path,
            original_sensor_path=original_sensor_path,
            metric_cache_path=metric_cache_path,
            split=split,
            data_split=data_split,
            max_scenes=max_scenes,
            context_frames=context_frames,
            future_frames=future_frames,
            frame_interval=frame_interval,
            ego_state_coordinate_mode=ego_state_coordinate_mode,
            ego_state_reference_frame_index=ego_state_reference_frame_index,
            ego_state_value_normalization=ego_state_value_normalization,
        )

    def __len__(self) -> int:
        return len(self.tokens)

    def __str__(self) -> str:
        return (
            f"NAVSIM {self.split}/{self.data_split} "
            f"({len(self.tokens)} scenes, max_scenes={self.max_scenes})"
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        token = self.tokens[int(index) % len(self.tokens)]
        agent_input = self.scene_loader.get_agent_input_from_token(token)
        if len(agent_input.ego_statuses) < self.context_frames:
            raise ValueError(
                f"Expected at least {self.context_frames} NAVSIM history frames for token {token}, "
                f"got {len(agent_input.ego_statuses)}."
            )

        images = []
        for history_index in range(self.context_frames):
            camera = agent_input.cameras[history_index].cam_f0
            images.append(_as_pil_image(camera.image))

        ego_pose, ego_pose_matrix = _build_first_frame_ego_pose_data(
            agent_input, self.context_frames
        )
        ego_velocity, ego_acceleration, driving_command, ego_state = (
            _build_ego_state_data(
                agent_input,
                self.context_frames,
                ego_pose_matrix,
                self.ego_state_coordinate_mode,
                self.ego_state_reference_frame_index,
            )
        )
        metric_cache = self.metric_cache_loader.get_from_token(token)

        return {
            "image": images,
            "ego_pose": torch.as_tensor(ego_pose, dtype=torch.float32),
            "ego_pose_matrix": torch.as_tensor(ego_pose_matrix, dtype=torch.float32),
            "ego_velocity": torch.as_tensor(ego_velocity, dtype=torch.float32),
            "ego_acceleration": torch.as_tensor(ego_acceleration, dtype=torch.float32),
            "driving_command": torch.as_tensor(driving_command, dtype=torch.float32),
            "ego_state": torch.as_tensor(ego_state, dtype=torch.float32),
            "dataset_name": f"navsim_{self.split}",
            "sample_id": token,
            "sample_name": token,
            "frame_indices": np.arange(self.context_frames, dtype=np.int64),
            "navsim_token": token,
            "navsim_metric_cache": metric_cache,
        }


def get_navsim_vjepa_eval_dataset(
    data_cfg: Any, output_dir: Path | str | None = None
) -> NavsimVJepaEvalDataset:
    return NavsimVJepaEvalDataset.from_config(data_cfg, output_dir=output_dir)
