# Copyright 2026 starVLA community.
# Licensed under the MIT License.
"""Shared checkpoint, video, and pose transforms for JEWAM."""
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torchvision.transforms import functional as TVF

from starVLA.model.framework.base_framework import baseframework
from starVLA.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)

ARCH_NAME_MAP = {
    "vjepa2_1_vit_giant_384": (
        "vit_giant_xformers",
        "vjepa2_1_vitg_384",
        "target_encoder",
    ),
}

def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    return cfg.get(key, default) if hasattr(cfg, "get") else getattr(cfg, key, default)


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.lower() not in {"0", "false", "no", "off"}
    return bool(value)


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, str) and value.lower() in {"none", "null"}:
        return None
    return int(value)


def _as_hw_tuple(value: Any) -> tuple[int, int]:
    if isinstance(value, int):
        return (int(value), int(value))
    if not isinstance(value, (str, bytes)):
        try:
            if len(value) == 2:
                return (int(value[0]), int(value[1]))
        except (TypeError, KeyError, IndexError):
            pass
    raise ValueError(
        f"img_size must be an int or a two-item [height, width] sequence, got {value!r}"
    )


def _clean_backbone_key(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cleaned = {}
    for key, val in state_dict.items():
        key = key.replace("module.", "")
        key = key.replace("backbone.", "")
        cleaned[key] = val
    return cleaned


def _is_tensor_state_dict(value: Any) -> bool:
    return isinstance(value, dict) and any(
        torch.is_tensor(item) for item in value.values()
    )


def _load_torch_checkpoint(path: str) -> dict[str, Any]:
    checkpoint_path = Path(path)
    if checkpoint_path.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(checkpoint_path))
    return torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)


def _select_nested_state_dict(
    checkpoint: dict[str, Any],
    explicit_key: str | None,
    key_candidates: list[str],
) -> tuple[str | None, dict[str, torch.Tensor]]:
    for key in [explicit_key, *key_candidates]:
        if key and key in checkpoint and _is_tensor_state_dict(checkpoint[key]):
            return key, checkpoint[key]
    if _is_tensor_state_dict(checkpoint):
        return None, checkpoint
    raise KeyError(
        f"Could not find tensor state dict. Tried keys: {[explicit_key, *key_candidates]}"
    )


def _extract_prefixed_state_dict(
    state_dict: dict[str, torch.Tensor],
    prefixes: tuple[str, ...],
) -> dict[str, torch.Tensor]:
    cleaned = _clean_backbone_key(state_dict)
    for prefix in prefixes:
        sub_state = {
            key[len(prefix) :]: val
            for key, val in cleaned.items()
            if key.startswith(prefix)
        }
        if sub_state:
            return sub_state
    return cleaned


class VJEPA_AC(baseframework):
    """Input transforms shared by training and deployment."""

    def _load_encoder_checkpoint(
        self, checkpoint: str, vjepa_cfg: Any, model_name: str
    ) -> None:
        checkpoint_path = Path(checkpoint)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"V-JEPA 2.1 encoder checkpoint not found: {checkpoint_path}"
            )

        raw_checkpoint = _load_torch_checkpoint(str(checkpoint_path))
        explicit_key = _cfg_get(
            vjepa_cfg,
            "encoder_checkpoint_key",
            _cfg_get(vjepa_cfg, "checkpoint_key", None),
        )
        default_key = ARCH_NAME_MAP[model_name][2]
        selected_key, state_dict = _select_nested_state_dict(
            raw_checkpoint,
            explicit_key,
            [
                default_key,
                "ema_encoder",
                "target_encoder",
                "encoder",
                "state_dict",
                "model",
            ],
        )
        state_dict = _extract_prefixed_state_dict(
            state_dict, ("encoder.", "target_encoder.", "ema_encoder.")
        )

        logger.info(
            f"Loading V-JEPA 2.1 encoder from `{checkpoint_path}` key `{selected_key}`"
        )
        self._load_module_state_dict(
            self.encoder,
            state_dict,
            strict=_as_bool(_cfg_get(vjepa_cfg, "encoder_strict", True), default=True),
            module_name="encoder",
        )

    def _load_module_state_dict(
        self,
        module: torch.nn.Module,
        state_dict: dict[str, torch.Tensor],
        strict: bool,
        module_name: str,
    ) -> None:
        if strict:
            result = module.load_state_dict(state_dict, strict=True)
            logger.info(f"Loaded {module_name} checkpoint with result: {result}")
            return

        target_state = module.state_dict()
        matched_state = {
            key: value
            for key, value in state_dict.items()
            if key in target_state
            and tuple(target_state[key].shape) == tuple(value.shape)
        }
        skipped = len(state_dict) - len(matched_state)
        if not matched_state:
            logger.warning(
                f"No matching parameters found while loading {module_name} checkpoint with strict=false."
            )
        result = module.load_state_dict(matched_state, strict=False)
        logger.info(
            f"Loaded {len(matched_state)} {module_name} tensors, skipped {skipped}; result: {result}"
        )

    def _prepare_video_tensor(
        self, examples: list[dict[str, Any]], frame_count: int | None = None
    ) -> torch.Tensor:
        height, width = self.img_size
        videos = []
        expected_frames = self.num_frames if frame_count is None else int(frame_count)
        if expected_frames <= 0:
            raise ValueError(f"frame_count must be positive, got {expected_frames}.")

        for example in examples:
            frames = example.get("image")
            if frames is None:
                raise KeyError(
                    "VJEPA_AC expects each example to contain an `image` frame list."
                )
            if len(frames) < expected_frames:
                raise ValueError(
                    f"Expected at least {expected_frames} frames, got {len(frames)}."
                )

            frame_tensors = []
            for frame in frames[:expected_frames]:
                if torch.is_tensor(frame):
                    tensor = frame.detach().float()
                    if tensor.ndim != 3:
                        raise ValueError(
                            f"Expected image tensor with 3 dims, got {tuple(tensor.shape)}."
                        )
                    if tensor.shape[0] not in {1, 3}:
                        tensor = tensor.permute(2, 0, 1)
                    if tensor.max() > 2:
                        tensor = tensor / 255.0
                    if tensor.shape[-2:] != (height, width):
                        tensor = TVF.resize(tensor, [height, width], antialias=True)
                else:
                    frame = TVF.resize(frame, [height, width], antialias=True)
                    tensor = TVF.to_tensor(frame)
                frame_tensors.append(tensor)

            video = torch.stack(frame_tensors, dim=1)
            videos.append(video)

        video_tensor = torch.stack(videos, dim=0).to(
            device=self.image_mean.device, dtype=torch.float32
        )
        return video_tensor.sub_(self.image_mean).div_(self.image_std)

    def _prepare_ego_poses(
        self,
        examples: list[dict[str, Any]],
        device: torch.device,
        frame_count: int | None = None,
    ) -> torch.Tensor:
        ego_poses_list = []
        expected_frames = self.num_frames if frame_count is None else int(frame_count)
        if expected_frames <= 0:
            raise ValueError(f"frame_count must be positive, got {expected_frames}.")

        for example in examples:
            ego_pose = example.get("ego_pose")
            if ego_pose is None:
                raise KeyError("VJEPA_AC requires each example to contain `ego_pose`.")
            pose = torch.as_tensor(ego_pose, dtype=torch.float32, device=device)
            if pose.ndim != 2 or pose.shape[-1] < 2:
                raise ValueError(
                    f"Expected ego_pose shape [T, >=2], got {tuple(pose.shape)}."
                )
            if pose.shape[0] < expected_frames:
                raise ValueError(
                    f"Expected at least {expected_frames} ego_pose rows, got {pose.shape[0]}."
                )
            ego_poses_list.append(pose[:expected_frames])
        return torch.stack(ego_poses_list)

    def _prepare_ego_pose_matrices(
        self,
        examples: list[dict[str, Any]],
        device: torch.device,
        frame_count: int | None = None,
    ) -> torch.Tensor:
        ego_pose_matrices_list = []
        expected_frames = self.num_frames if frame_count is None else int(frame_count)
        if expected_frames <= 0:
            raise ValueError(f"frame_count must be positive, got {expected_frames}.")

        for example in examples:
            ego_pose_matrix = example.get("ego_pose_matrix")
            if ego_pose_matrix is None:
                raise KeyError(
                    "VJEPA_AC requires each example to contain `ego_pose_matrix` "
                    "when pose_target_mode uses matrix-based pose targets."
                )
            matrices = torch.as_tensor(
                ego_pose_matrix, dtype=torch.float32, device=device
            )
            if matrices.ndim != 3 or matrices.shape[-2:] not in ((3, 4), (4, 4)):
                raise ValueError(
                    f"Expected ego_pose_matrix shape [T, 3, 4] or [T, 4, 4], got {tuple(matrices.shape)}."
                )
            if matrices.shape[0] < expected_frames:
                raise ValueError(
                    f"Expected at least {expected_frames} ego_pose_matrix rows, got {matrices.shape[0]}."
                )
            ego_pose_matrices_list.append(matrices[:expected_frames])
        return torch.stack(ego_pose_matrices_list)

    def _prepare_ego_dynamic_frames(
        self,
        examples: list[dict[str, Any]],
        device: torch.device,
        frame_count: int | None = None,
    ) -> torch.Tensor:
        dynamics_list = []
        expected_frames = self.num_frames if frame_count is None else int(frame_count)
        if expected_frames <= 0:
            raise ValueError(f"frame_count must be positive, got {expected_frames}.")

        for example in examples:
            velocity = example.get("ego_velocity")
            acceleration = example.get("ego_acceleration")
            if velocity is None or acceleration is None:
                ego_state = example.get("ego_state")
                if ego_state is None:
                    raise KeyError(
                        "VJEPA_AC requires `ego_velocity` and `ego_acceleration` "
                        "or `ego_state` when use_ego_dynamic_tokens=true."
                    )
                dynamics = torch.as_tensor(
                    ego_state, dtype=torch.float32, device=device
                )
                if dynamics.ndim != 2 or dynamics.shape[-1] < self.ego_dynamic_dim:
                    raise ValueError(
                        f"Expected ego_state shape [T, >={self.ego_dynamic_dim}], "
                        f"got {tuple(dynamics.shape)}."
                    )
                dynamics = dynamics[:, : self.ego_dynamic_dim]
            else:
                velocity = torch.as_tensor(velocity, dtype=torch.float32, device=device)
                acceleration = torch.as_tensor(
                    acceleration, dtype=torch.float32, device=device
                )
                if velocity.ndim != 2 or velocity.shape[-1] != 2:
                    raise ValueError(
                        f"Expected ego_velocity shape [T, 2], got {tuple(velocity.shape)}."
                    )
                if acceleration.ndim != 2 or acceleration.shape[-1] != 2:
                    raise ValueError(
                        f"Expected ego_acceleration shape [T, 2], got {tuple(acceleration.shape)}."
                    )
                if velocity.shape[0] != acceleration.shape[0]:
                    raise ValueError(
                        "ego_velocity and ego_acceleration must have the same frame count, "
                        f"got {velocity.shape[0]} and {acceleration.shape[0]}."
                    )
                dynamics = torch.cat([velocity, acceleration], dim=-1)

            if dynamics.shape[0] < expected_frames:
                raise ValueError(
                    f"Expected at least {expected_frames} ego dynamic rows, got {dynamics.shape[0]}."
                )
            dynamics_list.append(dynamics[:expected_frames])
        return torch.stack(dynamics_list)

    def _prepare_driving_command_frames(
        self,
        examples: list[dict[str, Any]],
        device: torch.device,
        frame_count: int | None = None,
    ) -> torch.Tensor:
        commands_list = []
        expected_frames = self.num_frames if frame_count is None else int(frame_count)
        if expected_frames <= 0:
            raise ValueError(f"frame_count must be positive, got {expected_frames}.")

        for example in examples:
            command = example.get("driving_command")
            if command is None:
                ego_state = example.get("ego_state")
                if ego_state is None:
                    raise KeyError(
                        "VJEPA_AC requires `driving_command` or `ego_state` "
                        "when use_driving_command_tokens=true."
                    )
                ego_state = torch.as_tensor(
                    ego_state, dtype=torch.float32, device=device
                )
                start = self.ego_dynamic_dim
                end = start + self.driving_command_num_classes
                if ego_state.ndim != 2 or ego_state.shape[-1] < end:
                    raise ValueError(
                        f"Expected ego_state shape [T, >={end}], got {tuple(ego_state.shape)}."
                    )
                command = ego_state[:, start:end]
            else:
                command = torch.as_tensor(command, dtype=torch.float32, device=device)
            if (
                command.ndim != 2
                or command.shape[-1] != self.driving_command_num_classes
            ):
                raise ValueError(
                    "Expected driving_command shape "
                    f"[T, {self.driving_command_num_classes}], got {tuple(command.shape)}."
                )
            if command.shape[0] < expected_frames:
                raise ValueError(
                    f"Expected at least {expected_frames} driving_command rows, got {command.shape[0]}."
                )
            commands_list.append(command[:expected_frames])
        return torch.stack(commands_list)

    def _reshape_tubelet_conditioning(
        self,
        values: torch.Tensor,
        latent_steps: int,
        value_dim: int,
        name: str,
    ) -> torch.Tensor:
        required_frames = latent_steps * self.tubelet_size
        if values.shape[1] < required_frames:
            raise ValueError(
                f"Expected at least {required_frames} {name} rows for {latent_steps} latent steps, "
                f"got {values.shape[1]}."
            )
        if values.shape[-1] != value_dim:
            raise ValueError(
                f"Expected {name} dimension {value_dim}, got {values.shape[-1]}."
            )
        return values[:, :required_frames].view(
            values.shape[0],
            latent_steps,
            self.tubelet_size,
            value_dim,
        )

    @staticmethod
    def _wrap_to_pi(angles: torch.Tensor) -> torch.Tensor:
        return torch.atan2(torch.sin(angles), torch.cos(angles))

    @staticmethod
    def _as_homogeneous_pose_matrices(pose_matrices: torch.Tensor) -> torch.Tensor:
        if pose_matrices.ndim != 4 or pose_matrices.shape[-2:] not in (
            (3, 4),
            (4, 4),
        ):
            raise ValueError(
                f"Expected batched pose matrices shape [B, T, 3, 4] or [B, T, 4, 4], "
                f"got {tuple(pose_matrices.shape)}."
            )
        if pose_matrices.shape[-2:] == (4, 4):
            return pose_matrices

        homogeneous = torch.zeros(
            *pose_matrices.shape[:-2],
            4,
            4,
            device=pose_matrices.device,
            dtype=pose_matrices.dtype,
        )
        homogeneous[..., :3, :4] = pose_matrices
        homogeneous[..., 3, 3] = 1.0
        return homogeneous

    def _build_pose_values_m(
        self,
        ego_poses_xy: torch.Tensor,
        ego_pose_matrices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if ego_pose_matrices is None:
            raise KeyError(
                f"ego_pose_matrix is required for pose_target_mode='{self.pose_target_mode}'."
            )
        pose_frame_count = ego_poses_xy.shape[1]
        if ego_pose_matrices.shape[1] < pose_frame_count:
            raise ValueError(
                f"Expected at least {pose_frame_count} ego_pose_matrix rows, "
                f"got {ego_pose_matrices.shape[1]}."
            )
        if self.pose_current_frame_index >= pose_frame_count:
            raise ValueError(
                f"pose_current_frame_index={self.pose_current_frame_index} is outside "
                f"the available {pose_frame_count} pose frames."
            )

        pose_matrices = self._as_homogeneous_pose_matrices(
            ego_pose_matrices[:, :pose_frame_count]
        ).float()
        current_inverse = torch.linalg.inv(
            pose_matrices[:, self.pose_current_frame_index]
        )
        relative_poses = torch.matmul(current_inverse[:, None], pose_matrices)

        pose_values = ego_poses_xy.new_empty(
            ego_poses_xy.shape[0], pose_frame_count, self.pose_target_dim
        )
        pose_values[..., :2] = relative_poses[..., :2, 3].to(
            dtype=ego_poses_xy.dtype
        )
        pose_values[..., 2] = torch.atan2(
            relative_poses[..., 1, 0], relative_poses[..., 0, 0]
        ).to(dtype=ego_poses_xy.dtype)
        return pose_values

    def _build_pose_tokens(
        self,
        ego_poses_xy: torch.Tensor,
        latent_steps: int,
        ego_pose_matrices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        required_pose_frames = latent_steps * self.tubelet_size
        if ego_poses_xy.shape[1] < required_pose_frames:
            raise ValueError(
                f"Expected at least {required_pose_frames} ego_pose rows for {latent_steps} latent steps, "
                f"got {ego_poses_xy.shape[1]}."
            )
        pose_values_m = self._build_pose_values_m(
            ego_poses_xy[:, :required_pose_frames],
            (
                None
                if ego_pose_matrices is None
                else ego_pose_matrices[:, :required_pose_frames]
            ),
        )
        pose_tokens_m = pose_values_m.view(
            ego_poses_xy.shape[0],
            latent_steps,
            self.tubelet_size,
            pose_values_m.shape[-1],
        )
        if pose_tokens_m.shape[-1] != self.action_embed_dim:
            raise ValueError(
                f"Built pose token dimension {pose_tokens_m.shape[-1]} does not match "
                f"action_embed_dim={self.action_embed_dim}."
            )
        return self._normalize_pose_tokens(pose_tokens_m), pose_tokens_m

    @staticmethod
    def _pose_buffer_like(buffer: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return buffer.to(device=target.device, dtype=target.dtype).view(
            *([1] * (target.ndim - 1)), target.shape[-1]
        )

    def _normalize_pose_tokens(self, pose_tokens_m: torch.Tensor) -> torch.Tensor:
        if pose_tokens_m.shape[-1] != self.pose_target_dim:
            raise ValueError(
                f"Expected pose token dimension {self.pose_target_dim}, got {pose_tokens_m.shape[-1]}."
            )
        pose_min = self._pose_buffer_like(self.pose_min, pose_tokens_m)
        pose_max = self._pose_buffer_like(self.pose_max, pose_tokens_m)
        normalized = 2.0 * (pose_tokens_m - pose_min) / (pose_max - pose_min) - 1.0
        if self.pose_clip:
            normalized = normalized.clamp(-1.0, 1.0)
        return normalized

    def _denormalize_pose_tokens(self, pose_tokens: torch.Tensor) -> torch.Tensor:
        if pose_tokens.shape[-1] != self.pose_target_dim:
            raise ValueError(
                f"Expected pose token dimension {self.pose_target_dim}, got {pose_tokens.shape[-1]}."
            )
        normalized = pose_tokens.clamp(-1.0, 1.0) if self.pose_clip else pose_tokens
        pose_min = self._pose_buffer_like(self.pose_min, normalized)
        pose_max = self._pose_buffer_like(self.pose_max, normalized)
        return 0.5 * (normalized + 1.0) * (pose_max - pose_min) + pose_min

    def _compute_pose_loss(
        self, predicted_poses: torch.Tensor, target_poses: torch.Tensor
    ) -> torch.Tensor:
        return F.l1_loss(
            predicted_poses.float(),
            target_poses.float(),
            reduction="mean",
        )

    def _pose_component_l1_metrics(
        self,
        predicted_pose_values: torch.Tensor,
        target_pose_values: torch.Tensor,
        prefix: str,
    ) -> dict[str, torch.Tensor]:
        xy_error = torch.abs(
            predicted_pose_values[..., :2].float() - target_pose_values[..., :2].float()
        )
        metrics = {f"{prefix}_xy_l1_m": xy_error.mean()}
        if predicted_pose_values.shape[-1] >= 3 and target_pose_values.shape[-1] >= 3:
            yaw_error = torch.abs(
                self._wrap_to_pi(
                    predicted_pose_values[..., 2].float()
                    - target_pose_values[..., 2].float()
                )
            )
            metrics[f"{prefix}_yaw_l1_rad"] = yaw_error.mean()
            metrics[f"{prefix}_yaw_l1_deg"] = torch.rad2deg(yaw_error).mean()
        return metrics

    @staticmethod
    def _yaw_from_xyzw_quaternion(quaternion: torch.Tensor) -> torch.Tensor:
        if quaternion.shape[-1] != 4:
            raise ValueError(
                f"Expected quaternion shape [..., 4], got {tuple(quaternion.shape)}."
            )
        qx, qy, qz, qw = quaternion.unbind(dim=-1)
        siny_cosp = 2.0 * ((qw * qz) + (qx * qy))
        cosy_cosp = 1.0 - (2.0 * ((qy * qy) + (qz * qz)))
        return torch.atan2(siny_cosp, cosy_cosp)


    def _waypoints_to_first_frame(
        self, waypoints_current_frame_m: torch.Tensor, current_ego_pose: torch.Tensor
    ) -> torch.Tensor:
        if current_ego_pose.shape[-1] < 7:
            raise ValueError(
                "First-frame waypoint conversion requires ego_pose with XY and quaternion columns."
            )

        current_xy = current_ego_pose[:, :2].to(
            device=waypoints_current_frame_m.device,
            dtype=waypoints_current_frame_m.dtype,
        )
        current_quaternion = current_ego_pose[:, 3:7].to(
            device=waypoints_current_frame_m.device,
            dtype=waypoints_current_frame_m.dtype,
        )
        current_yaw = self._yaw_from_xyzw_quaternion(current_quaternion)
        cos_yaw = torch.cos(current_yaw)[:, None]
        sin_yaw = torch.sin(current_yaw)[:, None]
        first_x = (
            current_xy[:, None, 0]
            + (cos_yaw * waypoints_current_frame_m[..., 0])
            - (sin_yaw * waypoints_current_frame_m[..., 1])
        )
        first_y = (
            current_xy[:, None, 1]
            + (sin_yaw * waypoints_current_frame_m[..., 0])
            + (cos_yaw * waypoints_current_frame_m[..., 1])
        )
        return torch.stack([first_x, first_y], dim=-1)
