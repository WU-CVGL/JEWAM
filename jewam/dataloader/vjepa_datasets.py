import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch.utils.data import Dataset

SCENE_INDEX_CACHE_VERSION = 2


def collate_fn(batch):
    return batch


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _to_plain(value: Any) -> Any:
    try:
        from omegaconf import DictConfig, ListConfig, OmegaConf
    except ImportError:
        return value

    if hasattr(value, "unwrap"):
        value = value.unwrap()
    if isinstance(value, (DictConfig, ListConfig)):
        return OmegaConf.to_container(value, resolve=True)
    return value


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.lower() not in {"0", "false", "no", "off"}
    return bool(value)


def _parse_image_size(value: Any) -> tuple[int, int] | None:
    value = _to_plain(value)
    if value is None:
        return None
    if isinstance(value, int):
        return (value, value)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (int(value[0]), int(value[1]))
    raise ValueError(f"image_size must be an int or a two-item sequence, got {value!r}")


def _resolve_samples_root(data_root_dir: Path) -> Path:
    samples_root = data_root_dir / "samples"
    return samples_root if samples_root.is_dir() else data_root_dir


def _safe_hash(value: Any) -> int:
    digest = hashlib.blake2b(repr(value).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def _safe_hash_hex(value: Any) -> str:
    payload = json.dumps(_to_plain(value), sort_keys=True, default=str)
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=12).hexdigest()


def _sanitize_cache_name(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return sanitized or "dataset"


def _default_scene_index_cache_dir(data_root_dir: Path) -> Path:
    return data_root_dir / ".cache" / "vjepa_scene_indices"


def _dist_is_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def _dist_rank() -> int:
    return dist.get_rank() if _dist_is_initialized() else 0


def _parse_optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _format_indexed_name(pattern: str, frame_number: int, image_format: str) -> str:
    try:
        return pattern % frame_number
    except (TypeError, ValueError):
        try:
            return pattern.format(frame_number)
        except (IndexError, KeyError, ValueError):
            return f"frame_{frame_number:06d}.{image_format}"


def _infer_image_format(frame_pattern: str | None, image_format: str | None) -> str:
    if image_format:
        return str(image_format).lstrip(".")
    if frame_pattern:
        suffix = Path(_format_indexed_name(frame_pattern, 0, "jpg")).suffix
        if suffix:
            return suffix.lstrip(".")
    return "jpg"


def _infer_frame_start_index(
    view_dir: Path,
    frame_pattern: str,
    image_format: str,
) -> int | None:
    for frame_number in (0, 1):
        frame_path = view_dir / _format_indexed_name(
            frame_pattern, frame_number, image_format
        )
        if frame_path.is_file():
            return frame_number
    return None


def _parse_data_mix(data_mix: Any, samples_root: Path) -> list[tuple[str, float]]:
    data_mix = _to_plain(data_mix)
    if data_mix is None or data_mix == "all":
        return [
            (dataset_name, 1.0) for dataset_name in sorted(os.listdir(samples_root))
        ]

    if isinstance(data_mix, str):
        data_mix = data_mix.strip()
        if data_mix.startswith(("{", "[")):
            return _parse_data_mix(json.loads(data_mix), samples_root)

        mixture = []
        for item in data_mix.split(","):
            item = item.strip()
            if not item:
                continue
            if ":" in item:
                dataset_name, weight = item.split(":", 1)
                mixture.append((dataset_name.strip(), float(weight)))
            else:
                mixture.append((item, 1.0))
        return mixture

    if isinstance(data_mix, dict):
        mixture = []
        for dataset_name, spec in data_mix.items():
            if isinstance(spec, dict):
                weight = spec.get("weight", 1.0)
            else:
                weight = spec
            mixture.append((str(dataset_name), float(weight)))
        return mixture

    if isinstance(data_mix, (list, tuple)):
        mixture = []
        for item in data_mix:
            if isinstance(item, dict):
                dataset_name = item.get(
                    "name", item.get("dataset", item.get("dataset_name"))
                )
                if dataset_name is None:
                    raise ValueError(
                        f"Dataset mix item is missing a dataset name: {item!r}"
                    )
                mixture.append((str(dataset_name), float(item.get("weight", 1.0))))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                mixture.append((str(item[0]), float(item[1])))
            else:
                mixture.append((str(item), 1.0))
        return mixture

    raise ValueError(f"Unsupported data_mix format: {data_mix!r}")


def _sorted_frame_paths(view_dir: Path, image_format: str) -> list[Path]:
    frames = sorted(view_dir.glob(f"*.{image_format}"))
    if not frames and image_format.lower() != image_format:
        frames = sorted(view_dir.glob(f"*.{image_format.lower()}"))
    if not frames:
        frames = sorted(
            path
            for path in view_dir.iterdir()
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
    return frames


def _frame_number(frame_path: Path) -> int:
    stem = frame_path.stem
    digits = stem.rsplit("_", 1)[-1]
    return int(digits) if digits.isdigit() else -1


def _ego_pose_vector(pose_record: dict[str, Any]) -> list[float]:
    ego_pose = pose_record["ego_pose"]
    return [
        ego_pose["x"],
        ego_pose["y"],
        ego_pose["z"],
        ego_pose["qx"],
        ego_pose["qy"],
        ego_pose["qz"],
        ego_pose["qw"],
    ]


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


class CommandSchemaError(ValueError):
    """A command width mismatch cannot be fixed by retrying a different sample."""


def _ego_state_fields(
    pose_record: dict[str, Any],
    pose_path: Path,
    driving_command_num_classes: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vehicle_state = pose_record.get("vehicle_state")
    if not isinstance(vehicle_state, dict):
        raise ValueError(f"Missing vehicle_state in pose file: {pose_path}")

    ego_dynamic_state = vehicle_state.get("ego_dynamic_state")
    if ego_dynamic_state is None:
        raise ValueError(
            f"Missing vehicle_state.ego_dynamic_state in pose file: {pose_path}"
        )
    ego_dynamic_state = np.asarray(ego_dynamic_state, dtype=np.float32)
    if ego_dynamic_state.shape != (4,):
        raise ValueError(
            f"Expected vehicle_state.ego_dynamic_state shape [4], got {ego_dynamic_state.shape}: {pose_path}"
        )

    driving_command = vehicle_state.get("driving_command")
    if driving_command is None:
        raise ValueError(
            f"Missing vehicle_state.driving_command in pose file: {pose_path}"
        )
    driving_command = np.asarray(driving_command, dtype=np.float32)
    if driving_command.shape != (driving_command_num_classes,):
        raise CommandSchemaError(
            f"Expected vehicle_state.driving_command shape [{driving_command_num_classes}], got {driving_command.shape}: {pose_path}"
        )

    ego_velocity = ego_dynamic_state[:2]
    ego_acceleration = ego_dynamic_state[2:]
    return ego_velocity, ego_acceleration, driving_command


def _as_homogeneous_matrices(matrices: np.ndarray) -> np.ndarray:
    if matrices.ndim != 3 or matrices.shape[1:] not in {(3, 4), (4, 4)}:
        raise ValueError(
            f"Expected ego_pose_matrix shape [T, 4, 4] or [T, 3, 4], got {matrices.shape}."
        )
    if matrices.shape[1:] == (4, 4):
        return matrices.astype(np.float64, copy=False)

    homogeneous = np.tile(np.eye(4, dtype=np.float64), (matrices.shape[0], 1, 1))
    homogeneous[:, :3, :4] = matrices
    return homogeneous


def _rotate_ego_dynamic_vectors_to_reference_frame(
    ego_pose_matrix: np.ndarray,
    ego_velocity: np.ndarray,
    ego_acceleration: np.ndarray,
    reference_frame_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    homogeneous_matrices = _as_homogeneous_matrices(ego_pose_matrix)
    frame_count = homogeneous_matrices.shape[0]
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

    relative_matrices = (
        np.linalg.inv(homogeneous_matrices[reference_frame_index])
        @ homogeneous_matrices
    )
    rotations = relative_matrices[:, :2, :2].astype(np.float32, copy=False)
    rotated_velocity = np.einsum("tij,tj->ti", rotations, ego_velocity).astype(
        np.float32, copy=False
    )
    rotated_acceleration = np.einsum("tij,tj->ti", rotations, ego_acceleration).astype(
        np.float32, copy=False
    )
    return rotated_velocity, rotated_acceleration


def _rotation_matrix_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * scale
        qx = (rotation[2, 1] - rotation[1, 2]) / scale
        qy = (rotation[0, 2] - rotation[2, 0]) / scale
        qz = (rotation[1, 0] - rotation[0, 1]) / scale
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        scale = np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
        qw = (rotation[2, 1] - rotation[1, 2]) / scale
        qx = 0.25 * scale
        qy = (rotation[0, 1] + rotation[1, 0]) / scale
        qz = (rotation[0, 2] + rotation[2, 0]) / scale
    elif rotation[1, 1] > rotation[2, 2]:
        scale = np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
        qw = (rotation[0, 2] - rotation[2, 0]) / scale
        qx = (rotation[0, 1] + rotation[1, 0]) / scale
        qy = 0.25 * scale
        qz = (rotation[1, 2] + rotation[2, 1]) / scale
    else:
        scale = np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
        qw = (rotation[1, 0] - rotation[0, 1]) / scale
        qx = (rotation[0, 2] + rotation[2, 0]) / scale
        qy = (rotation[1, 2] + rotation[2, 1]) / scale
        qz = 0.25 * scale

    quaternion = np.asarray([qx, qy, qz, qw], dtype=np.float64)
    norm = np.linalg.norm(quaternion)
    if norm == 0.0:
        raise ValueError("Cannot convert a zero-norm rotation to quaternion.")
    quaternion /= norm
    if quaternion[3] < 0.0:
        quaternion *= -1.0
    return quaternion


def _pose_vectors_from_matrices(matrices: np.ndarray) -> np.ndarray:
    poses = np.empty((matrices.shape[0], 7), dtype=np.float32)
    poses[:, :3] = matrices[:, :3, 3]
    for index, matrix in enumerate(matrices):
        poses[index, 3:] = _rotation_matrix_to_quaternion(matrix[:3, :3])
    return poses


def _normalize_ego_poses_to_first_frame(
    ego_pose: np.ndarray,
    ego_pose_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    homogeneous_matrices = _as_homogeneous_matrices(ego_pose_matrix)
    if ego_pose.shape[0] != homogeneous_matrices.shape[0]:
        raise ValueError(
            f"ego_pose length {ego_pose.shape[0]} does not match ego_pose_matrix length {homogeneous_matrices.shape[0]}."
        )

    relative_matrices = np.linalg.inv(homogeneous_matrices[0]) @ homogeneous_matrices
    normalized_pose = _pose_vectors_from_matrices(relative_matrices)
    normalized_matrix = relative_matrices[
        :, : ego_pose_matrix.shape[1], : ego_pose_matrix.shape[2]
    ].astype(np.float32)
    return normalized_pose, normalized_matrix


@dataclass(frozen=True)
class _SampleRecord:
    sample_id: str
    sample_name: str
    sample_dir: Path
    view_dir: Path
    pose_dir: Path | None
    frame_pattern: str
    image_format: str
    frame_start_index: int
    view_frame_rate: float
    usable_frame_count: int
    stride: int


class VJepaProcessedSingleDataset(Dataset):
    def __init__(
        self,
        data_root_dir: Path | str,
        dataset_name: str,
        frame_count: int,
        sample_fps: float | None = None,
        image_size: tuple[int, int] | None = None,
        require_pose: bool = True,
        max_samples: int | None = None,
        clip_sampling: str = "all",
        mode: str = "train",
        seed: int = 42,
        use_index_cache: bool = True,
        rebuild_index_cache: bool = False,
        index_cache_dir: Path | str | None = None,
        ego_state_coordinate_mode: str = "raw",
        ego_state_reference_frame_index: int | None = None,
        ego_state_value_normalization: str = "none",
        dataset_type: str = "navsim",
    ) -> None:
        if dataset_type not in ("navsim", "b2d"):
            raise ValueError(f"dataset_type must be navsim or b2d, got {dataset_type!r}")
        self.dataset_type = dataset_type
        self.driving_command_num_classes = 7 if dataset_type == "b2d" else 4
        self.data_root_dir = Path(data_root_dir)
        self.samples_root = _resolve_samples_root(self.data_root_dir)
        self.dataset_name = dataset_name
        self.dataset_dir = self.samples_root / dataset_name
        self.frame_count = int(frame_count)
        self.sample_fps = float(sample_fps) if sample_fps is not None else None
        self.image_size = image_size
        self.require_pose = require_pose
        self.clip_sampling = str(clip_sampling)
        self.mode = str(mode)
        self.seed = int(seed)
        self.epoch = 0
        self.use_index_cache = use_index_cache
        self.rebuild_index_cache = rebuild_index_cache
        self.ego_state_coordinate_mode = _normalize_ego_state_coordinate_mode(
            ego_state_coordinate_mode
        )
        self.ego_state_reference_frame_index = ego_state_reference_frame_index
        self.ego_state_value_normalization = _normalize_ego_state_value_normalization(
            ego_state_value_normalization
        )
        self.index_cache_dir = (
            Path(index_cache_dir)
            if index_cache_dir is not None
            else _default_scene_index_cache_dir(self.data_root_dir)
        )

        if self.frame_count <= 0:
            raise ValueError(f"frame_count must be positive, got {frame_count}")
        if self.sample_fps is not None and self.sample_fps <= 0:
            raise ValueError(f"sample_fps must be positive, got {sample_fps}")
        if self.clip_sampling not in {"all", "scene_once"}:
            raise ValueError(
                f"clip_sampling must be one of ['all', 'scene_once'], got {clip_sampling!r}"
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
            if self.ego_state_reference_frame_index >= self.frame_count:
                raise ValueError(
                    f"ego_state_reference_frame_index={self.ego_state_reference_frame_index} "
                    f"is outside frame_count={self.frame_count}."
                )
        if not self.dataset_dir.is_dir():
            raise FileNotFoundError(
                f"V-JEPA dataset directory not found: {self.dataset_dir}"
            )

        self.samples: list[Path] = []
        self._build_or_load_scene_index(max_samples=max_samples)

    def _scene_index_config(self, max_samples: int | None) -> dict[str, Any]:
        return {
            "version": SCENE_INDEX_CACHE_VERSION,
            "dataset_name": self.dataset_name,
            "dataset_dir": str(self.dataset_dir),
            "max_samples": max_samples,
        }

    def _scene_index_cache_path(self, max_samples: int | None) -> Path:
        cache_config = self._scene_index_config(max_samples)
        cache_hash = _safe_hash_hex(cache_config)
        dataset_name = _sanitize_cache_name(self.dataset_name)
        return (
            self.index_cache_dir
            / f"vjepa_scene_index_v{SCENE_INDEX_CACHE_VERSION}_{dataset_name}_{cache_hash}.json"
        )

    def _load_scene_index_cache(self, max_samples: int | None) -> bool:
        cache_path = self._scene_index_cache_path(max_samples)
        if not cache_path.is_file():
            return False

        try:
            with cache_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            print(f"Unable to read V-JEPA scene index cache {cache_path}: {exc}")
            return False

        if payload.get("config") != self._scene_index_config(max_samples):
            return False
        try:
            self.samples = [
                self.dataset_dir / str(scene_name)
                for scene_name in payload["scene_names"]
            ]
        except (KeyError, TypeError, ValueError) as exc:
            print(f"Ignoring invalid V-JEPA scene index cache {cache_path}: {exc}")
            self.samples = []
            return False

        print(
            f"Loaded V-JEPA scene index cache for {self.dataset_name}: "
            f"{len(self.samples)} scenes from {cache_path}"
        )
        return True

    def _write_scene_index_cache(self, max_samples: int | None) -> None:
        cache_path = self._scene_index_cache_path(max_samples)
        payload = {
            "config": self._scene_index_config(max_samples),
            "scene_names": [sample_dir.name for sample_dir in self.samples],
        }
        tmp_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")

        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with tmp_path.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            tmp_path.replace(cache_path)
        except OSError as exc:
            print(f"Unable to write V-JEPA scene index cache {cache_path}: {exc}")
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    def _build_or_load_scene_index(self, max_samples: int | None = None) -> None:
        if not self.use_index_cache:
            self._build_scene_index(max_samples=max_samples)
            return

        if _dist_is_initialized():
            if _dist_rank() == 0:
                if not self.rebuild_index_cache and self._load_scene_index_cache(
                    max_samples=max_samples
                ):
                    pass
                else:
                    self._build_scene_index(max_samples=max_samples)
                    self._write_scene_index_cache(max_samples=max_samples)

            dist.barrier()

            if _dist_rank() != 0 and not self._load_scene_index_cache(
                max_samples=max_samples
            ):
                self._build_scene_index(max_samples=max_samples)
            return

        if not self.rebuild_index_cache and self._load_scene_index_cache(
            max_samples=max_samples
        ):
            return

        self._build_scene_index(max_samples=max_samples)
        self._write_scene_index_cache(max_samples=max_samples)

    def _build_scene_index(self, max_samples: int | None = None) -> None:
        sample_dirs = []
        skipped_missing_metadata = 0
        for scene_name in sorted(os.listdir(self.dataset_dir)):
            if scene_name.startswith("."):
                continue
            sample_dir = self.dataset_dir / scene_name
            if not sample_dir.is_dir():
                continue
            if not (sample_dir / "metadata.json").is_file():
                skipped_missing_metadata += 1
                continue
            sample_dirs.append(sample_dir)

        if skipped_missing_metadata:
            print(
                f"Skipping {skipped_missing_metadata} samples from {self.dataset_name}: "
                "missing metadata.json."
            )

        if max_samples is not None:
            sample_dirs = sample_dirs[:max_samples]
        self.samples = sample_dirs

    def __len__(self) -> int:
        return len(self.samples)

    def __str__(self) -> str:
        return f"{self.dataset_name} ({len(self.samples)} scenes)"

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _load_image(self, image_path: Path) -> Image.Image:
        image = Image.open(image_path).convert("RGB")
        if self.image_size is not None:
            image = image.resize(self.image_size)
        return image

    def _load_pose(self, pose_path: Path) -> dict[str, Any]:
        with pose_path.open("r", encoding="utf-8") as handle:
            pose_record = json.load(handle)

        if self.require_pose:
            has_required_fields = all(
                field in pose_record for field in ("ego_pose", "ego_pose_matrix")
            )
            if not has_required_fields:
                raise ValueError(f"Missing ego pose fields: {pose_path}")
        return pose_record

    def _load_sample_record(self, sample_dir: Path) -> _SampleRecord:
        metadata_path = sample_dir / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Missing V-JEPA metadata file: {metadata_path}")

        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)

        view_meta = metadata.get("view", {})
        view_dir = sample_dir / view_meta.get("path", "view")
        if not view_dir.is_dir():
            raise FileNotFoundError(f"Missing V-JEPA view directory: {view_dir}")

        frame_pattern = str(view_meta.get("frame_pattern", ""))
        image_format = _infer_image_format(
            frame_pattern or None, view_meta.get("image_format", "jpg")
        )
        if not frame_pattern:
            frame_pattern = f"frame_%06d.{image_format}"

        view_frame_count = _parse_optional_int(view_meta.get("num_frames"))
        frame_start_index = _infer_frame_start_index(
            view_dir, frame_pattern, image_format
        )
        if view_frame_count is None or frame_start_index is None:
            frame_paths = _sorted_frame_paths(view_dir, image_format)
            if not frame_paths:
                raise FileNotFoundError(f"No V-JEPA image frames found in {view_dir}")
            if view_frame_count is None:
                view_frame_count = len(frame_paths)
            if frame_start_index is None:
                first_frame_number = _frame_number(frame_paths[0])
                frame_start_index = max(first_frame_number, 0)

        if view_frame_count <= 0:
            raise ValueError(f"Sample {sample_dir} has no usable image frames.")

        pose_meta = metadata.get("pose")
        pose_dir = None
        usable_frame_count = view_frame_count
        if pose_meta is not None:
            pose_dir = sample_dir / pose_meta.get("path", "pose")
            pose_frame_count = _parse_optional_int(pose_meta.get("num_frames"))
            if pose_frame_count is not None:
                usable_frame_count = min(usable_frame_count, pose_frame_count)

        if self.require_pose and (
            pose_meta is None or pose_dir is None or not pose_dir.is_dir()
        ):
            raise FileNotFoundError(
                f"Missing V-JEPA pose metadata/directory for sample: {sample_dir}"
            )

        view_frame_rate = float(
            view_meta.get("frame_rate", metadata.get("source", {}).get("fps", 1.0))
        )
        stride = 1
        if self.sample_fps is not None:
            stride = max(1, int(round(view_frame_rate / self.sample_fps)))

        max_start = usable_frame_count - (self.frame_count - 1) * stride
        if max_start <= 0:
            raise ValueError(
                f"Sample {sample_dir} does not have enough frames for "
                f"frame_count={self.frame_count}, sample_fps={self.sample_fps}."
            )

        return _SampleRecord(
            sample_id=str(metadata.get("sample_id", sample_dir.name)),
            sample_name=str(metadata.get("sample_name", sample_dir.name)),
            sample_dir=sample_dir,
            view_dir=view_dir,
            pose_dir=pose_dir,
            frame_pattern=frame_pattern,
            image_format=image_format,
            frame_start_index=frame_start_index,
            view_frame_rate=view_frame_rate,
            usable_frame_count=usable_frame_count,
            stride=stride,
        )

    def _max_start(self, sample: _SampleRecord) -> int:
        return sample.usable_frame_count - (self.frame_count - 1) * sample.stride

    def _select_start(
        self,
        sample: _SampleRecord,
        sample_index: int,
        mode: str,
        rng: np.random.Generator | None = None,
    ) -> int:
        max_start = self._max_start(sample)
        if max_start <= 0:
            raise ValueError(
                f"Sample {sample.sample_id} has no valid {self.frame_count}-frame clip."
            )
        if mode == "train":
            if rng is None:
                seed = _safe_hash(
                    (self.dataset_name, self.epoch, sample_index, self.seed)
                )
                rng = np.random.default_rng(seed)
            return int(rng.integers(max_start))
        return (max_start - 1) // 2

    def _frame_path(self, sample: _SampleRecord, position: int) -> Path:
        frame_number = sample.frame_start_index + int(position)
        return sample.view_dir / _format_indexed_name(
            sample.frame_pattern, frame_number, sample.image_format
        )

    def get_item(
        self,
        index: int,
        mode: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        if not self.samples:
            raise IndexError(f"Cannot index empty V-JEPA dataset {self.dataset_name}.")

        sample_index = int(index) % len(self.samples)
        sample = self._load_sample_record(self.samples[sample_index])
        item_mode = self.mode if mode is None else mode
        start = self._select_start(
            sample, sample_index=sample_index, mode=item_mode, rng=rng
        )
        positions = [
            start + frame_id * sample.stride for frame_id in range(self.frame_count)
        ]
        frame_paths = [self._frame_path(sample, position) for position in positions]
        frame_indices = np.asarray(
            [sample.frame_start_index + position for position in positions],
            dtype=np.int64,
        )

        images = [self._load_image(frame_path) for frame_path in frame_paths]

        pose_records = []
        pose_paths = []
        if sample.pose_dir is not None:
            for frame_path in frame_paths:
                pose_path = sample.pose_dir / f"{frame_path.stem}.json"
                pose_paths.append(pose_path)
                pose_records.append(self._load_pose(pose_path))

        ego_pose = None
        ego_pose_matrix = None
        ego_velocity = None
        ego_acceleration = None
        driving_command = None
        ego_state = None
        waypoint = None
        if pose_records:
            ego_pose = np.asarray(
                [_ego_pose_vector(record) for record in pose_records], dtype=np.float32
            )
            ego_pose_matrix = np.asarray(
                [record["ego_pose_matrix"] for record in pose_records], dtype=np.float32
            )
            ego_pose, ego_pose_matrix = _normalize_ego_poses_to_first_frame(
                ego_pose, ego_pose_matrix
            )
            ego_pose = torch.as_tensor(ego_pose, dtype=torch.float32)
            ego_state_records = [
                _ego_state_fields(record, pose_path, self.driving_command_num_classes)
                for record, pose_path in zip(pose_records, pose_paths)
            ]
            ego_velocity_np = np.stack(
                [record[0] for record in ego_state_records], axis=0
            )
            ego_acceleration_np = np.stack(
                [record[1] for record in ego_state_records], axis=0
            )
            driving_command_np = np.stack(
                [record[2] for record in ego_state_records], axis=0
            )
            if self.ego_state_coordinate_mode == "current_frame":
                ego_velocity_np, ego_acceleration_np = (
                    _rotate_ego_dynamic_vectors_to_reference_frame(
                        ego_pose_matrix,
                        ego_velocity_np,
                        ego_acceleration_np,
                        self.ego_state_reference_frame_index,
                    )
                )

            ego_state_np = np.concatenate(
                [ego_velocity_np, ego_acceleration_np, driving_command_np], axis=-1
            ).astype(np.float32, copy=False)
            ego_velocity = torch.as_tensor(ego_velocity_np, dtype=torch.float32)
            ego_acceleration = torch.as_tensor(ego_acceleration_np, dtype=torch.float32)
            driving_command = torch.as_tensor(driving_command_np, dtype=torch.float32)
            ego_state = torch.as_tensor(
                ego_state_np,
                dtype=torch.float32,
            )
            waypoint_records = [record.get("waypoints_bev") for record in pose_records]
            if all(item is not None for item in waypoint_records):
                try:
                    waypoint = np.asarray(waypoint_records, dtype=np.float32)
                except ValueError:
                    waypoint = waypoint_records

        return {
            "image": images,
            "ego_pose": ego_pose,
            "ego_pose_matrix": ego_pose_matrix,
            "ego_velocity": ego_velocity,
            "ego_acceleration": ego_acceleration,
            "driving_command": driving_command,
            "ego_state": ego_state,
            "waypoint": waypoint,
            "waypoints": waypoint,
            "dataset_name": self.dataset_name,
            "sample_id": sample.sample_id,
            "sample_name": sample.sample_name,
            "frame_indices": frame_indices,
            "image_paths": [str(path) for path in frame_paths],
            "pose_paths": [str(path) for path in pose_paths],
            "view_frame_rate": sample.view_frame_rate,
            "sample_fps": self.sample_fps,
            "frame_stride": sample.stride,
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.mode != "train":
            return self.get_item(index, mode=self.mode)

        seed = _safe_hash((self.epoch, index, self.seed))
        rng = np.random.default_rng(seed)
        last_exception = None

        for _ in range(10):
            sample_index = int(rng.integers(len(self)))
            try:
                return self.get_item(sample_index, mode="train", rng=rng)
            except CommandSchemaError:
                raise
            except (
                FileNotFoundError,
                OSError,
                ValueError,
                json.JSONDecodeError,
            ) as exc:
                last_exception = exc

        raise RuntimeError(
            "Unable to sample a valid V-JEPA processed item after 10 attempts."
        ) from last_exception


class VJepaProcessedMixtureDataset(Dataset):
    def __init__(
        self,
        data_mixture: list[tuple[VJepaProcessedSingleDataset, float]],
        mode: str = "train",
        seed: int = 42,
        epoch_length: int | None = None,
    ) -> None:
        datasets = []
        weights = []
        for dataset, weight in data_mixture:
            if len(dataset) == 0:
                print(f"Skipping empty V-JEPA dataset {dataset.dataset_name}")
                continue
            if weight <= 0:
                print(
                    f"Skipping V-JEPA dataset {dataset.dataset_name}: non-positive weight {weight}"
                )
                continue
            datasets.append(dataset)
            weights.append(float(weight))

        if not datasets:
            raise ValueError("No valid V-JEPA processed datasets found.")

        self.datasets = datasets
        self.seed = int(seed)
        self.mode = mode
        self.epoch = 0
        self._dataset_lengths = np.asarray(
            [len(dataset) for dataset in self.datasets], dtype=np.int64
        )
        self._dataset_sampling_weights = np.asarray(weights, dtype=np.float64)
        self._dataset_sampling_weights /= self._dataset_sampling_weights.sum()
        self._sequential_length = int(self._dataset_lengths.sum())
        self._cumulative_lengths = np.cumsum(self._dataset_lengths)
        self._epoch_length = (
            int(epoch_length) if epoch_length is not None else self._sequential_length
        )

    @property
    def dataset_lengths(self) -> np.ndarray:
        return self._dataset_lengths

    @property
    def dataset_sampling_weights(self) -> np.ndarray:
        return self._dataset_sampling_weights

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        for dataset in self.datasets:
            dataset.set_epoch(epoch)

    def __len__(self) -> int:
        return self._epoch_length

    def __str__(self) -> str:
        mixture = []
        for dataset, weight in zip(
            self.datasets, self.dataset_sampling_weights, strict=False
        ):
            mixture.append({"Dataset": str(dataset), "Sampling weight": float(weight)})
        return json.dumps({"V-JEPA processed mixture": mixture}, indent=2)

    def _get_sequential_item(self, index: int) -> dict[str, Any]:
        if self._sequential_length <= 0:
            raise IndexError("Cannot index an empty V-JEPA dataset mixture.")

        sequential_index = int(index) % self._sequential_length
        dataset_index = int(
            np.searchsorted(self._cumulative_lengths, sequential_index, side="right")
        )
        previous_length = (
            0
            if dataset_index == 0
            else int(self._cumulative_lengths[dataset_index - 1])
        )
        sample_index = sequential_index - previous_length
        return self.datasets[dataset_index].get_item(sample_index, mode=self.mode)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.mode != "train":
            return self._get_sequential_item(index)

        seed = _safe_hash((self.epoch, index, self.seed))
        rng = np.random.default_rng(seed)
        last_exception = None

        for _ in range(10):
            dataset_index = int(
                rng.choice(len(self.datasets), p=self.dataset_sampling_weights)
            )
            dataset = self.datasets[dataset_index]
            sample_index = int(rng.integers(len(dataset)))
            try:
                return dataset.get_item(sample_index, mode="train", rng=rng)
            except CommandSchemaError:
                raise
            except (
                FileNotFoundError,
                OSError,
                ValueError,
                json.JSONDecodeError,
            ) as exc:
                last_exception = exc

        raise RuntimeError(
            "Unable to sample a valid V-JEPA processed item after 10 attempts."
        ) from last_exception


def get_vjepa_dataset(
    data_cfg: Any,
    mode: str = "train",
    seed: int = 42,
    **_: Any,
) -> VJepaProcessedMixtureDataset:
    data_root = _cfg_get(data_cfg, "data_root_dir")
    if data_root is None:
        raise ValueError("`data_root_dir` is required for vjepa_datasets.")

    data_root_dir = Path(data_root)
    samples_root = _resolve_samples_root(data_root_dir)
    data_mix = _parse_data_mix(_cfg_get(data_cfg, "data_mix", None), samples_root)

    frame_count = int(
        _cfg_get(data_cfg, "frame_count", _cfg_get(data_cfg, "num_frames", 16))
    )
    sample_fps = _cfg_get(
        data_cfg, "sample_fps", _cfg_get(data_cfg, "frame_rate", None)
    )
    image_size = _parse_image_size(
        _cfg_get(data_cfg, "image_size", _cfg_get(data_cfg, "obs_image_size", None))
    )
    require_pose = _as_bool(_cfg_get(data_cfg, "require_pose", True), default=True)
    max_samples = _cfg_get(data_cfg, "max_samples_per_dataset", None)
    epoch_length = _cfg_get(data_cfg, "epoch_length", None)
    clip_sampling = _cfg_get(data_cfg, "clip_sampling", "all")
    seed = int(_cfg_get(data_cfg, "seed", seed))
    use_index_cache = _as_bool(
        _cfg_get(data_cfg, "use_index_cache", True), default=True
    )
    rebuild_index_cache = _as_bool(
        _cfg_get(data_cfg, "rebuild_index_cache", False), default=False
    )
    index_cache_dir = _cfg_get(data_cfg, "index_cache_dir", None)
    ego_state_coordinate_mode = _cfg_get(data_cfg, "ego_state_coordinate_mode", "raw")
    ego_state_reference_frame_index = _parse_optional_int(
        _cfg_get(data_cfg, "ego_state_reference_frame_index", None)
    )
    ego_state_value_normalization = _cfg_get(
        data_cfg, "ego_state_value_normalization", "none"
    )

    dataset_mixture = []
    for dataset_name, weight in data_mix:
        dataset = VJepaProcessedSingleDataset(
            data_root_dir=data_root_dir,
            dataset_name=dataset_name,
            frame_count=frame_count,
            sample_fps=sample_fps,
            image_size=image_size,
            require_pose=require_pose,
            max_samples=int(max_samples) if max_samples is not None else None,
            clip_sampling=clip_sampling,
            mode=mode,
            seed=seed,
            use_index_cache=use_index_cache,
            rebuild_index_cache=rebuild_index_cache,
            index_cache_dir=index_cache_dir,
            ego_state_coordinate_mode=ego_state_coordinate_mode,
            ego_state_reference_frame_index=ego_state_reference_frame_index,
            ego_state_value_normalization=ego_state_value_normalization,
            dataset_type=_cfg_get(data_cfg, "dataset_type", "navsim"),
        )
        dataset_mixture.append((dataset, weight))

    return VJepaProcessedMixtureDataset(
        dataset_mixture,
        mode=mode,
        seed=seed,
        epoch_length=int(epoch_length) if epoch_length is not None else None,
    )
