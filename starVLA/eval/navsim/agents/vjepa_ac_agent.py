"""NAVSIM agent wrapper for StarVLA VJEPA_WAM."""

from __future__ import annotations

import fcntl
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from .abstract_agent import AbstractAgent
from starVLA.model.framework.base_framework import (
    build_framework,
    prepare_config_for_from_pretrained,
)
from starVLA.model.framework.share_tools import apply_config_compat
from starVLA.training.trainer_utils import initialize_overwatch

if TYPE_CHECKING:
    from navsim.common.dataclasses import AgentInput, SensorConfig, Trajectory

logger = initialize_overwatch(__name__)


def _resolve_path(path: str | Path, base_dir: Path) -> Path:
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    candidate = base_dir / path
    return (candidate if candidate.exists() or not path.exists() else path).resolve()


def _looks_like_state_dict(value: Any) -> bool:
    return isinstance(value, dict) and any(
        torch.is_tensor(item) for item in value.values()
    )


def _extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if _looks_like_state_dict(checkpoint):
        return checkpoint

    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model", "module"):
            nested = checkpoint.get(key)
            if _looks_like_state_dict(nested):
                return nested

    raise TypeError("Checkpoint does not look like a PyTorch model state dict.")


def _maybe_strip_known_prefixes(
    state_dict: dict[str, torch.Tensor], model_state_keys: set[str]
) -> dict[str, torch.Tensor]:
    if any(key in model_state_keys for key in state_dict):
        return state_dict

    for prefix in ("module.", "_orig_mod."):
        stripped = {
            key[len(prefix) :] if key.startswith(prefix) else key: value
            for key, value in state_dict.items()
        }
        if any(key in model_state_keys for key in stripped):
            return stripped

    return state_dict


def _load_model_checkpoint(model: torch.nn.Module, checkpoint_path: Path) -> None:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    logger.info(
        f"Loading trained VJEPA_WAM framework checkpoint from `{checkpoint_path}`."
    )
    if checkpoint_path.suffix == ".safetensors":
        from safetensors.torch import load_file

        checkpoint = load_file(str(checkpoint_path))
    else:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    state_dict = _extract_state_dict(checkpoint)
    model_state_keys = set(model.state_dict().keys())
    state_dict = _maybe_strip_known_prefixes(state_dict, model_state_keys)
    matched_keys = [key for key in state_dict if key in model_state_keys]
    if not matched_keys:
        raise RuntimeError(
            f"No checkpoint keys matched the model state dict in {checkpoint_path}."
        )

    incompatible = model.load_state_dict(state_dict, strict=True)
    logger.info(
        f"Loaded trained VJEPA_WAM framework checkpoint from `{checkpoint_path}` "
        f"(matched={len(matched_keys)}, missing={len(incompatible.missing_keys)}, "
        f"unexpected={len(incompatible.unexpected_keys)})."
    )


def _yaw_to_xyzw_quaternion(yaw: np.ndarray) -> np.ndarray:
    quaternion = np.zeros((yaw.shape[0], 4), dtype=np.float32)
    quaternion[:, 2] = np.sin(yaw * 0.5)
    quaternion[:, 3] = np.cos(yaw * 0.5)
    return quaternion


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _framework_encoder_cfg(cfg: Any) -> Any:
    framework_cfg = _cfg_get(cfg, "framework", {})
    return _cfg_get(framework_cfg, "vjepa2_1", {})


def _optional_int(value: Any, default: int | None = None) -> int | None:
    if value is None:
        return default
    if isinstance(value, str) and value.lower() in {"", "none", "null"}:
        return default
    return int(value)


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


def _as_pil_image(image: np.ndarray) -> Image.Image:
    if image is None:
        raise ValueError(
            "NAVSIM cam_f0 image is missing. Check the agent sensor config."
        )
    image_array = np.asarray(image)
    if image_array.dtype != np.uint8:
        if image_array.max(initial=0) <= 1.0:
            image_array = image_array * 255.0
        image_array = np.clip(image_array, 0, 255).astype(np.uint8)
    return Image.fromarray(image_array).convert("RGB")


class VJepaACNavsimAgent(AbstractAgent):
    """Runs StarVLA VJEPA_WAM as a NAVSIM one-stage PDM agent."""

    requires_scene = False

    def __init__(
        self,
        trajectory_sampling=None,
        config_yaml: str | Path | None = None,
        ckpt_path: str | Path | None = None,
        context_frames: int = 4,
        future_steps: int | None = None,
        device: str | None = None,
        predict_future_latents_at_inference: bool | None = None,
        save_latent_features: bool = False,
        save_root: str | Path | None = None,
    ) -> None:
        if trajectory_sampling is None:
            from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

            trajectory_sampling = TrajectorySampling(time_horizon=4, interval_length=0.5)
        super().__init__(trajectory_sampling=trajectory_sampling, requires_scene=False)
        if config_yaml is None:
            raise ValueError("VJepaACNavsimAgent requires `config_yaml`.")
        if ckpt_path is None:
            raise ValueError("VJepaACNavsimAgent requires `ckpt_path`.")

        self._repo_root = Path(__file__).resolve().parents[4]
        self._config_yaml = _resolve_path(config_yaml, self._repo_root)
        self._ckpt_path = _resolve_path(ckpt_path, self._repo_root)
        self._context_frames = int(context_frames)
        self._future_steps = (
            int(future_steps)
            if future_steps is not None
            else int(trajectory_sampling.num_poses)
        )
        if self._future_steps != int(trajectory_sampling.num_poses):
            raise ValueError(
                f"future_steps={self._future_steps} must match trajectory_sampling.num_poses="
                f"{trajectory_sampling.num_poses} for NAVSIM Trajectory."
            )
        self._device_name = device
        self._predict_future_latents_at_inference = (
            bool(predict_future_latents_at_inference)
            if predict_future_latents_at_inference is not None
            else None
        )
        self._save_latent_features = bool(save_latent_features)
        self._save_root = (
            Path(save_root).expanduser() if save_root is not None else None
        )
        if self._save_latent_features and self._save_root is None:
            raise ValueError(
                "VJepaACNavsimAgent requires `save_root` when "
                "save_latent_features=true."
            )
        self._model: torch.nn.Module | None = None
        self._ego_state_coordinate_mode = "raw"
        self._ego_state_reference_frame_index: int | None = None
        self._ego_state_value_normalization = "none"

    def name(self) -> str:
        return self.__class__.__name__

    def initialize(self) -> None:
        cfg = OmegaConf.load(self._config_yaml)
        cfg = apply_config_compat(cfg)
        if self._predict_future_latents_at_inference is not None:
            OmegaConf.update(
                cfg,
                "framework.wam.predict_future_latents_at_inference",
                self._predict_future_latents_at_inference,
                force_add=True,
            )
        wam_cfg = _cfg_get(_cfg_get(cfg, "framework", {}), "wam", {})
        predict_future_latents = _cfg_get(
            wam_cfg,
            "predict_future_latents_at_inference",
            False,
        )
        if self._save_latent_features and predict_future_latents is False:
            raise ValueError(
                "save_latent_features=true requires "
                "framework.wam.predict_future_latents_at_inference=true."
            )
        datasets_cfg = _cfg_get(cfg, "datasets", {})
        val_data_cfg = _cfg_get(datasets_cfg, "val_data", {})
        train_data_cfg = _cfg_get(datasets_cfg, "vla_data", {})
        encoder_cfg = _framework_encoder_cfg(cfg)
        self._ego_state_coordinate_mode = _normalize_ego_state_coordinate_mode(
            _cfg_get(
                val_data_cfg,
                "ego_state_coordinate_mode",
                _cfg_get(train_data_cfg, "ego_state_coordinate_mode", "raw"),
            )
        )
        self._ego_state_reference_frame_index = _optional_int(
            _cfg_get(
                val_data_cfg,
                "ego_state_reference_frame_index",
                _cfg_get(
                    train_data_cfg,
                    "ego_state_reference_frame_index",
                    _cfg_get(encoder_cfg, "pose_current_frame_index", None),
                ),
            ),
            None,
        )
        self._ego_state_value_normalization = _normalize_ego_state_value_normalization(
            _cfg_get(
                val_data_cfg,
                "ego_state_value_normalization",
                _cfg_get(train_data_cfg, "ego_state_value_normalization", "none"),
            )
        )
        if self._ego_state_coordinate_mode == "current_frame":
            if self._ego_state_reference_frame_index is None:
                raise ValueError(
                    "ego_state_reference_frame_index must be set when "
                    "ego_state_coordinate_mode='current_frame'."
                )
            if self._ego_state_reference_frame_index < 0:
                raise ValueError(
                    "ego_state_reference_frame_index must be non-negative, got "
                    f"{self._ego_state_reference_frame_index}."
                )
            if self._ego_state_reference_frame_index >= self._context_frames:
                raise ValueError(
                    f"ego_state_reference_frame_index={self._ego_state_reference_frame_index} "
                    f"is outside context_frames={self._context_frames}."
                )
        if int(encoder_cfg.get("driving_command_num_classes", 4)) != 4:
            raise ValueError("NAVSIM requires 4 driving command classes")
        cfg = prepare_config_for_from_pretrained(cfg, self._ckpt_path)
        self._resolve_framework_checkpoint_paths(cfg)
        model = build_framework(cfg)
        _load_model_checkpoint(model, self._ckpt_path)

        device = self._resolve_device()
        model.to(device)
        model.eval()
        self._model = model

    def get_sensor_config(self) -> SensorConfig:
        from navsim.common.dataclasses import SensorConfig

        requested_frames = self._context_frames
        if self._save_latent_features:
            requested_frames += self._future_steps
        front_camera_steps = list(range(requested_frames))
        return SensorConfig(
            cam_f0=front_camera_steps,
            cam_l0=False,
            cam_l1=False,
            cam_l2=False,
            cam_r0=False,
            cam_r1=False,
            cam_r2=False,
            cam_b0=False,
            lidar_pc=False,
        )

    def compute_trajectory(self, agent_input: AgentInput) -> Trajectory:
        return self.compute_trajectories([agent_input])[0]

    def compute_trajectories(self, agent_inputs: list[AgentInput]) -> list[Trajectory]:
        from navsim.common.dataclasses import Trajectory

        if self._model is None:
            raise RuntimeError(
                "VJepaACNavsimAgent.initialize() must be called before compute_trajectory()."
            )
        if not agent_inputs:
            return []

        for index, agent_input in enumerate(agent_inputs):
            if len(agent_input.ego_statuses) < self._context_frames:
                raise ValueError(
                    f"Expected at least {self._context_frames} NAVSIM history frames for batch item {index}, "
                    f"got {len(agent_input.ego_statuses)}."
                )

        examples = [
            self._build_vjepa_example(agent_input) for agent_input in agent_inputs
        ]
        device_type = next(self._model.parameters()).device.type
        with (
            torch.no_grad(),
            torch.autocast(
                device_type=device_type,
                dtype=torch.bfloat16,
                enabled=device_type == "cuda",
            ),
        ):
            output = self._model.history_rollout_eval(
                examples,
                context_frames=self._context_frames,
                future_frames=self._future_steps,
                return_latent_features=self._save_latent_features,
            )
        if self._save_latent_features:
            self._save_batch_latent_features(agent_inputs, output)
        poses = (
            output["predicted_navsim_poses"]
            .detach()
            .cpu()
            .float()
            .numpy()
            .astype(np.float32)
        )
        if poses.shape[0] != len(agent_inputs):
            raise RuntimeError(
                f"VJEPA_WAM returned {poses.shape[0]} trajectories for {len(agent_inputs)} agent inputs."
            )
        return [
            Trajectory(poses[index], self._trajectory_sampling)
            for index in range(len(agent_inputs))
        ]

    def _save_batch_latent_features(
        self,
        agent_inputs: list[AgentInput],
        output: dict[str, Any],
    ) -> None:
        if self._save_root is None:
            raise RuntimeError(
                "Latent feature saving is enabled, but `save_root` is missing."
            )

        history_latent = output.get("history_latent_features")
        if not torch.is_tensor(history_latent):
            raise RuntimeError(
                "VJEPA_WAM did not return `history_latent_features` while latent "
                "feature saving was enabled."
            )
        future_latent = output.get("predictions")
        if not torch.is_tensor(future_latent):
            raise RuntimeError(
                "VJEPA_WAM did not return future latent predictions while latent "
                "feature saving was enabled."
            )
        batch_size = len(agent_inputs)
        if history_latent.shape[0] != batch_size:
            raise RuntimeError(
                "VJEPA_WAM returned history latent features for "
                f"{history_latent.shape[0]} samples, expected {batch_size}."
            )
        if future_latent.shape[0] != batch_size:
            raise RuntimeError(
                "VJEPA_WAM returned future latent features for "
                f"{future_latent.shape[0]} samples, expected {batch_size}."
            )

        required_frame_count = self._context_frames + self._future_steps
        save_items: list[tuple[Path, list[tuple[str, Image.Image]]]] = []
        for index, agent_input in enumerate(agent_inputs):
            scene_id = agent_input.scene_id
            frame_id = agent_input.frame_id
            if not isinstance(scene_id, str) or not scene_id:
                raise ValueError(
                    f"Missing scene_id for NAVSIM batch item {index}; cannot save latent features."
                )
            if Path(scene_id).name != scene_id:
                raise ValueError(
                    f"Invalid scene_id={scene_id!r} for NAVSIM batch item {index}; "
                    "scene_id must be a single path component."
                )
            if not isinstance(frame_id, str) or not frame_id:
                raise ValueError(
                    f"Missing frame_id for NAVSIM batch item {index}; cannot save latent features."
                )
            all_frame_cameras = agent_input.all_frame_cameras
            if (
                all_frame_cameras is None
                or len(all_frame_cameras) < required_frame_count
            ):
                available_count = (
                    0 if all_frame_cameras is None else len(all_frame_cameras)
                )
                raise ValueError(
                    f"NAVSIM batch item {index} has {available_count} original camera frames; "
                    f"expected at least {required_frame_count} to save the "
                    f"{self._context_frames}+{self._future_steps} frame window."
                )
            all_frame_tokens = agent_input.all_frame_tokens
            if all_frame_tokens is None or len(all_frame_tokens) < required_frame_count:
                available_count = (
                    0 if all_frame_tokens is None else len(all_frame_tokens)
                )
                raise ValueError(
                    f"NAVSIM batch item {index} has {available_count} original frame tokens; "
                    f"expected at least {required_frame_count}."
                )

            original_images = []
            for frame_index in range(required_frame_count):
                frame_token = all_frame_tokens[frame_index]
                if not isinstance(frame_token, str) or not frame_token:
                    raise ValueError(
                        f"Missing original frame token {frame_index} for NAVSIM batch item {index}."
                    )
                if Path(frame_token).name != frame_token:
                    raise ValueError(
                        f"Invalid original frame token {frame_token!r} for NAVSIM batch item {index}."
                    )
                camera = all_frame_cameras[frame_index].cam_f0
                try:
                    image = _as_pil_image(camera.image)
                except Exception as exc:
                    raise ValueError(
                        f"Missing or invalid NAVSIM cam_f0 image at frame index {frame_index} "
                        f"for scene_id={scene_id!r}."
                    ) from exc
                original_images.append((frame_token, image))

            save_items.append(
                (self._save_root / "latent_feature" / scene_id, original_images)
            )

        for index, (scene_dir, original_images) in enumerate(save_items):
            try:
                scene_dir.mkdir(parents=True, exist_ok=True)
                scene_dir_fd = os.open(scene_dir, os.O_RDONLY)
                try:
                    # Multiple NAVSIM windows can share one scene_token and Ray
                    # may evaluate them concurrently. Lock the directory so the
                    # 12 images and their hidden features are replaced together.
                    fcntl.flock(scene_dir_fd, fcntl.LOCK_EX)
                    origin_image_dir = scene_dir / "origin_img"
                    origin_image_dir.mkdir(exist_ok=True)
                    for stale_image_path in origin_image_dir.glob("*.png"):
                        stale_image_path.unlink()
                    for frame_index, (frame_token, image) in enumerate(original_images):
                        image.save(
                            origin_image_dir / f"{frame_index:02d}_{frame_token}.png",
                            format="PNG",
                        )
                    torch.save(
                        {
                            "history_latent": history_latent[index].detach().cpu(),
                            "future_latent": future_latent[index].detach().cpu(),
                        },
                        scene_dir / "hidden_feature.pt",
                    )
                finally:
                    fcntl.flock(scene_dir_fd, fcntl.LOCK_UN)
                    os.close(scene_dir_fd)
            except Exception as exc:
                raise RuntimeError(
                    "Failed to save NAVSIM original images and latent features for "
                    f"scene_id={agent_inputs[index].scene_id!r}, "
                    f"frame_id={agent_inputs[index].frame_id!r} to {scene_dir}."
                ) from exc

    def _resolve_device(self) -> torch.device:
        if self._device_name:
            return torch.device(self._device_name)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _resolve_framework_checkpoint_paths(self, cfg) -> None:
        encoder_cfg = _framework_encoder_cfg(cfg)
        if not encoder_cfg:
            return

        for key in ("checkpoint", "encoder_checkpoint", "predictor_checkpoint"):
            path_value = _cfg_get(encoder_cfg, key, None)
            if path_value in {None, "", "none", "null"}:
                continue
            encoder_cfg[key] = str(_resolve_path(path_value, self._repo_root))

    def _build_vjepa_example(self, agent_input: AgentInput) -> dict[str, Any]:
        ego_poses, ego_pose_matrices = self._build_first_frame_ego_pose_data(
            agent_input
        )
        ego_velocity, ego_acceleration, driving_command, ego_state = (
            self._build_ego_state_data(agent_input, ego_pose_matrices)
        )
        images = []
        for history_index in range(self._context_frames):
            camera = agent_input.cameras[history_index].cam_f0
            images.append(_as_pil_image(camera.image))
        return {
            "image": images,
            "ego_pose": torch.as_tensor(ego_poses, dtype=torch.float32),
            "ego_pose_matrix": torch.as_tensor(ego_pose_matrices, dtype=torch.float32),
            "ego_velocity": torch.as_tensor(ego_velocity, dtype=torch.float32),
            "ego_acceleration": torch.as_tensor(ego_acceleration, dtype=torch.float32),
            "driving_command": torch.as_tensor(driving_command, dtype=torch.float32),
            "ego_state": torch.as_tensor(ego_state, dtype=torch.float32),
        }

    def _build_ego_state_data(
        self, agent_input: AgentInput, ego_pose_matrices: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ego_statuses = agent_input.ego_statuses[: self._context_frames]
        ego_velocity = np.asarray(
            [status.ego_velocity for status in ego_statuses], dtype=np.float32
        )
        ego_acceleration = np.asarray(
            [status.ego_acceleration for status in ego_statuses], dtype=np.float32
        )
        driving_command = np.asarray(
            [status.driving_command for status in ego_statuses], dtype=np.float32
        )
        if ego_velocity.shape != (self._context_frames, 2):
            raise ValueError(
                f"Expected NAVSIM ego_velocity shape {(self._context_frames, 2)}, got {ego_velocity.shape}."
            )
        if ego_acceleration.shape != (self._context_frames, 2):
            raise ValueError(
                f"Expected NAVSIM ego_acceleration shape {(self._context_frames, 2)}, got {ego_acceleration.shape}."
            )
        if driving_command.shape != (self._context_frames, 4):
            raise ValueError(
                f"Expected NAVSIM driving_command shape {(self._context_frames, 4)}, got {driving_command.shape}."
            )
        if self._ego_state_coordinate_mode == "current_frame":
            if self._ego_state_reference_frame_index is None:
                raise ValueError(
                    "ego_state_reference_frame_index must be set when "
                    "ego_state_coordinate_mode='current_frame'."
                )
            ego_velocity, ego_acceleration = (
                _rotate_ego_dynamic_vectors_to_reference_frame(
                    ego_pose_matrices,
                    ego_velocity,
                    ego_acceleration,
                    self._ego_state_reference_frame_index,
                )
            )
        ego_state = np.concatenate(
            [ego_velocity, ego_acceleration, driving_command], axis=-1
        ).astype(np.float32, copy=False)
        return ego_velocity, ego_acceleration, driving_command, ego_state

    def _build_first_frame_ego_poses(self, agent_input: AgentInput) -> np.ndarray:
        ego_poses, _ = self._build_first_frame_ego_pose_data(agent_input)
        return ego_poses

    def _build_first_frame_ego_pose_data(
        self, agent_input: AgentInput
    ) -> tuple[np.ndarray, np.ndarray]:
        current_frame_poses = np.asarray(
            [
                status.ego_pose
                for status in agent_input.ego_statuses[: self._context_frames]
            ],
            dtype=np.float32,
        )
        if current_frame_poses.shape != (self._context_frames, 3):
            raise ValueError(
                f"Expected NAVSIM ego poses shape {(self._context_frames, 3)}, got {current_frame_poses.shape}."
            )

        first_xy = current_frame_poses[0, :2]
        first_yaw = current_frame_poses[0, 2]
        delta_xy = current_frame_poses[:, :2] - first_xy[None, :]
        cos_yaw = np.cos(first_yaw)
        sin_yaw = np.sin(first_yaw)

        first_frame_xy = np.empty((self._context_frames, 2), dtype=np.float32)
        first_frame_xy[:, 0] = (cos_yaw * delta_xy[:, 0]) + (sin_yaw * delta_xy[:, 1])
        first_frame_xy[:, 1] = (-sin_yaw * delta_xy[:, 0]) + (cos_yaw * delta_xy[:, 1])
        first_frame_yaw = _wrap_angle(current_frame_poses[:, 2] - first_yaw).astype(
            np.float32
        )

        ego_poses = np.zeros((self._context_frames, 7), dtype=np.float32)
        ego_poses[:, :2] = first_frame_xy
        ego_poses[:, 3:7] = _yaw_to_xyzw_quaternion(first_frame_yaw)

        cos_relative_yaw = np.cos(first_frame_yaw)
        sin_relative_yaw = np.sin(first_frame_yaw)
        ego_pose_matrices = np.zeros((self._context_frames, 4, 4), dtype=np.float32)
        ego_pose_matrices[:, 0, 0] = cos_relative_yaw
        ego_pose_matrices[:, 0, 1] = -sin_relative_yaw
        ego_pose_matrices[:, 1, 0] = sin_relative_yaw
        ego_pose_matrices[:, 1, 1] = cos_relative_yaw
        ego_pose_matrices[:, 2, 2] = 1.0
        ego_pose_matrices[:, 3, 3] = 1.0
        ego_pose_matrices[:, :2, 3] = first_frame_xy
        return ego_poses, ego_pose_matrices
