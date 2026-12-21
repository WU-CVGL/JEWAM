# Copyright 2026 starVLA community.
# Licensed under the MIT License.
"""V-JEPA 2.1 world/action framework with direct learnable-query actions."""

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from starVLA.model.framework.base_framework import baseframework
from starVLA.model.framework.share_tools import merge_framework_config
from starVLA.model.framework.WM4A.VJEPA_AC import (
    ARCH_NAME_MAP,
    VJEPA_AC,
    _as_bool,
    _as_hw_tuple,
    _cfg_get,
    _extract_prefixed_state_dict,
    _load_torch_checkpoint,
    _optional_int,
    _select_nested_state_dict,
)
from starVLA.model.modules.projector.vjepa2_1 import (
    wam_world_predictor as vit_wam_world_predictor,
)
from starVLA.model.modules.world_model.vjepa2_1 import vision_transformer as vit_encoder
from starVLA.model.modules.world_model.vjepa2_1.utils.tensors import trunc_normal_
from starVLA.model.tools import FRAMEWORK_REGISTRY
from starVLA.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)


def _default_vjepa_wam_vjepa_cfg() -> dict[str, Any]:
    return {
        "img_size": [240, 320],
        "patch_size": 16,
        "predictor_depth": 24,
        "predictor_embed_dim": 768,
        "predictor_num_heads": 12,
        "n_output_distillation": 4,
        "use_history_ego_pose_tokens": False,
        "train_encoder": True,
        "freeze_vjepa_mlp": False,
        "use_activation_checkpointing": False,
        "model_name": "vjepa2_1_vit_giant_384",
        "predictor_type": "wam_ff",
        "num_frames": 12,
        "tubelet_size": 2,
        "latent_chunk_size": 1,
        "encoder_causal_mask_type": "frame",
        "action_embed_dim": 3,
        "eval_context_frames": 4,
        "eval_future_frames": 8,
        "pose_target_mode": "current_frame_xy_yaw",
        "pose_target_normalization": "minmax_signed",
        "pose_current_frame_index": 3,
        "pose_min": [-1.57, -19.68, -1.67],
        "pose_max": [65.17, 22.32, 1.86],
        "use_ego_dynamic_tokens": True,
        "use_driving_command_tokens": True,
        "dynamic_command_token_route": "latent",
        "dynamic_command_frame_indices": [3],
        "use_multilayer_feature_fuse": True,
        "pose_loss_weight": 1.0,
        "pose_loss_type": "l1",
        "rollout_loss_enabled": False,
        "use_ema_teacher": True,
        "ema_momentum": 0.99925,
        "ema_update_after_optimizer_step": True,
        "teacher_encode_all_frames": True,
        "student_context_frames": 4,
    }


@dataclass
class VJEPA_WAMDefaultConfig:
    name: str = "VJEPA_WAM"
    vjepa2_1: dict = field(default_factory=_default_vjepa_wam_vjepa_cfg)
    wam: dict = field(
        default_factory=lambda: {
            "context_frames": 4,
            "future_frames": 8,
            "latent_loss_weight": 1.0,
            "use_future_latent_tokens": True,
            "predictor_mask": "asymmetric",
            "predict_future_latents_at_inference": False,
            "compute_future_latent_loss": True,
            "context_loss_weight": 0.0,
        }
    )


@FRAMEWORK_REGISTRY.register("VJEPA_WAM")
class VJEPA_WAM(VJEPA_AC):
    """Joint latent/action predictor with direct normalized-action L1 training."""

    @classmethod
    def _prepare_config_for_from_pretrained(
        cls,
        model_config: Any,
        pretrained_checkpoint: Path,
    ) -> Any:
        if not hasattr(model_config, "framework") or not hasattr(
            model_config.framework, "vjepa2_1"
        ):
            return model_config
        vjepa_cfg = model_config.framework.vjepa2_1
        if _as_bool(_cfg_get(vjepa_cfg, "pretrained", None), default=False):
            logger.info(
                "VJEPA_WAM trained checkpoint restore: disabling original V-JEPA "
                f"initialization before loading `{pretrained_checkpoint}`."
            )
        vjepa_cfg.pretrained = False
        vjepa_cfg.encoder_checkpoint = None
        vjepa_cfg.predictor_checkpoint = None
        vjepa_cfg.checkpoint = None
        return model_config

    def __init__(self, config: Optional[dict] = None, **kwargs) -> None:
        baseframework.__init__(self)
        self.config = merge_framework_config(VJEPA_WAMDefaultConfig, config)
        vjepa_cfg = self.config.framework.vjepa2_1
        wam_cfg = self.config.framework.wam
        self.vjepa_cfg = vjepa_cfg
        self.wam_cfg = wam_cfg

        checkpoint = _cfg_get(vjepa_cfg, "checkpoint", None)
        encoder_checkpoint = _cfg_get(vjepa_cfg, "encoder_checkpoint", checkpoint)
        predictor_checkpoint = _cfg_get(vjepa_cfg, "predictor_checkpoint", checkpoint)
        model_name = vjepa_cfg.model_name
        if model_name not in ARCH_NAME_MAP:
            raise ValueError(f"Expected V-JEPA 2.1 ViT-G/16, got {model_name!r}")
        for section, required in (
            (vjepa_cfg, {
                "predictor_type": "wam_ff",
                "encoder_causal_mask_type": "frame",
                "latent_chunk_size": 1,
                "dynamic_command_token_route": "latent",
                "use_ego_dynamic_tokens": True,
                "use_driving_command_tokens": True,
                "use_history_ego_pose_tokens": False,
                "use_multilayer_feature_fuse": True,
                "use_ema_teacher": True,
                "rollout_loss_enabled": False,
                "pose_target_mode": "current_frame_xy_yaw",
                "pose_target_normalization": "minmax_signed",
            }),
            (wam_cfg, {
                "predictor_mask": "asymmetric",
                "context_loss_weight": 0.0,
                "compute_future_latent_loss": True,
                "use_future_latent_tokens": True,
            }),
        ):
            for key, expected in required.items():
                if section.get(key) != expected:
                    raise ValueError(f"{key} must be {expected!r}, got {section.get(key)!r}")
        self.model_name = model_name
        self.arch_name = ARCH_NAME_MAP[model_name][0]
        self.encoder_causal_mask_type = vjepa_cfg.encoder_causal_mask_type
        self.predictor_type = "wam_ff"
        self.img_size = _as_hw_tuple(_cfg_get(vjepa_cfg, "img_size", [240, 320]))
        self.patch_size = int(_cfg_get(vjepa_cfg, "patch_size", 16))
        self.tubelet_size = int(_cfg_get(vjepa_cfg, "tubelet_size", 2))
        self.latent_chunk_size = 1
        self.num_frames = int(_cfg_get(vjepa_cfg, "num_frames", 12))
        self.wam_context_frames = int(_cfg_get(wam_cfg, "context_frames", 4))
        self.wam_future_frames = int(_cfg_get(wam_cfg, "future_frames", 8))
        self.eval_context_frames = int(
            _cfg_get(vjepa_cfg, "eval_context_frames", self.wam_context_frames)
        )
        self.eval_future_frames = _optional_int(
            _cfg_get(vjepa_cfg, "eval_future_frames", self.wam_future_frames)
        )
        if self.eval_future_frames is None:
            self.eval_future_frames = self.wam_future_frames
        self.use_action_expert = True
        self.use_future_latent_tokens = _as_bool(
            _cfg_get(wam_cfg, "use_future_latent_tokens", True), default=True
        )
        self.predictor_mask = wam_cfg.predictor_mask
        self.predict_future_latents_at_inference = _as_bool(
            wam_cfg.predict_future_latents_at_inference
        )
        self.compute_future_latent_loss = True
        self.use_ema_teacher = True
        self.latent_loss_weight = float(_cfg_get(wam_cfg, "latent_loss_weight", 1.0))
        self.ema_momentum = float(_cfg_get(vjepa_cfg, "ema_momentum", 0.99925))
        self.ema_update_after_optimizer_step = _as_bool(
            _cfg_get(vjepa_cfg, "ema_update_after_optimizer_step", True),
            default=True,
        )
        self.teacher_encode_all_frames = _as_bool(
            _cfg_get(vjepa_cfg, "teacher_encode_all_frames", True), default=True
        )
        if self.use_ema_teacher and not self.teacher_encode_all_frames:
            raise ValueError(
                "VJEPA_WAM EMA teacher requires teacher_encode_all_frames=true."
            )
        self.student_context_frames = int(
            _cfg_get(vjepa_cfg, "student_context_frames", self.wam_context_frames)
        )
        if not 0.0 <= self.ema_momentum < 1.0:
            raise ValueError(
                "framework.vjepa2_1.ema_momentum must be in [0, 1), "
                f"got {self.ema_momentum}."
            )
        if self.wam_context_frames % self.tubelet_size != 0:
            raise ValueError(
                f"framework.wam.context_frames={self.wam_context_frames} must be "
                f"divisible by tubelet_size={self.tubelet_size}."
            )
        if self.wam_future_frames % self.tubelet_size != 0:
            raise ValueError(
                f"framework.wam.future_frames={self.wam_future_frames} must be "
                f"divisible by tubelet_size={self.tubelet_size}."
            )
        if self.student_context_frames != self.wam_context_frames:
            raise ValueError(
                "VJEPA_WAM requires student_context_frames to equal wam.context_frames, "
                f"got {self.student_context_frames} != {self.wam_context_frames}."
            )
        if self.wam_context_frames + self.wam_future_frames != self.num_frames:
            raise ValueError(
                "VJEPA_WAM requires wam.context_frames + wam.future_frames to equal "
                f"num_frames, got {self.wam_context_frames} + {self.wam_future_frames} "
                f"!= {self.num_frames}."
            )
        self.context_latent_steps = self.wam_context_frames // self.tubelet_size
        self.future_latent_steps = self.wam_future_frames // self.tubelet_size
        self.action_horizon = self.wam_future_frames

        self.train_encoder = _as_bool(
            _cfg_get(vjepa_cfg, "train_encoder", False), default=False
        )
        self.detach_encoder_features = _as_bool(
            _cfg_get(vjepa_cfg, "detach_encoder_features", True), default=True
        )
        if self.train_encoder:
            self.detach_encoder_features = False
        self.action_source = _cfg_get(vjepa_cfg, "action_source", "ego_pose_delta")
        self.pose_target_mode = vjepa_cfg.pose_target_mode
        self.pose_target_dim = 3
        self.action_embed_dim = int(_cfg_get(vjepa_cfg, "action_embed_dim", 3))
        if self.action_embed_dim != self.pose_target_dim:
            raise ValueError(
                f"action_embed_dim={self.action_embed_dim} must match pose target "
                f"dimension {self.pose_target_dim}."
            )
        self.pose_target_normalization = vjepa_cfg.pose_target_normalization
        self.pose_current_frame_index = int(
            _cfg_get(
                vjepa_cfg,
                "pose_current_frame_index",
                self.wam_context_frames - 1,
            )
        )
        if self.pose_current_frame_index != self.wam_context_frames - 1:
            raise ValueError(
                "VJEPA_WAM current-frame targets require pose_current_frame_index "
                f"to equal {self.wam_context_frames - 1}, got "
                f"{self.pose_current_frame_index}."
            )
        self.pose_clip = _as_bool(
            _cfg_get(vjepa_cfg, "pose_clip", False), default=False
        )
        self.pose_loss_weight = float(_cfg_get(self.vjepa_cfg, "pose_loss_weight", 1.0))
        self.pose_loss_type = str(
            _cfg_get(self.vjepa_cfg, "pose_loss_type", "l1")
        ).lower()
        if self.pose_loss_type != "l1":
            raise ValueError(
                "VJEPA_WAM requires framework.vjepa2_1.pose_loss_type='l1', "
                f"got {self.pose_loss_type!r}."
            )
        pose_scale = torch.ones(self.pose_target_dim, dtype=torch.float32)
        self.register_buffer(
            "pose_scale",
            pose_scale.view(1, 1, 1, self.pose_target_dim),
            persistent=False,
        )
        self.register_buffer(
            "pose_xy_scale",
            pose_scale[:2].view(1, 1, 1, 2),
            persistent=False,
        )
        pose_min = torch.tensor(
            _cfg_get(vjepa_cfg, "pose_min", [-1.57, -19.68, -1.67]),
            dtype=torch.float32,
        ).view(-1)
        pose_max = torch.tensor(
            _cfg_get(vjepa_cfg, "pose_max", [65.17, 22.32, 1.86]),
            dtype=torch.float32,
        ).view(-1)
        if (
            pose_min.numel() != self.pose_target_dim
            or pose_max.numel() != self.pose_target_dim
        ):
            raise ValueError(
                f"pose_min/pose_max must contain {self.pose_target_dim} values."
            )
        if bool(torch.any(pose_max <= pose_min).item()):
            raise ValueError(
                "pose_max values must be strictly greater than pose_min values."
            )
        self.register_buffer(
            "pose_min",
            pose_min.view(1, 1, 1, self.pose_target_dim),
            persistent=False,
        )
        self.register_buffer(
            "pose_max",
            pose_max.view(1, 1, 1, self.pose_target_dim),
            persistent=False,
        )

        self.use_history_ego_pose_tokens = _as_bool(
            _cfg_get(vjepa_cfg, "use_history_ego_pose_tokens", True), default=True
        )
        self.use_ego_dynamic_tokens = _as_bool(
            _cfg_get(vjepa_cfg, "use_ego_dynamic_tokens", False), default=False
        )
        self.use_driving_command_tokens = _as_bool(
            _cfg_get(vjepa_cfg, "use_driving_command_tokens", False), default=False
        )
        self.dynamic_command_token_route = vjepa_cfg.dynamic_command_token_route
        self.ego_dynamic_dim = int(_cfg_get(vjepa_cfg, "ego_dynamic_dim", 4))
        self.driving_command_num_classes = int(
            _cfg_get(vjepa_cfg, "driving_command_num_classes", 4)
        )
        if self.use_ego_dynamic_tokens and self.ego_dynamic_dim != 4:
            raise ValueError(
                "VJEPA_WAM ego dynamic tokens expect [vx, vy, ax, ay], "
                f"got ego_dynamic_dim={self.ego_dynamic_dim}."
            )
        if self.use_driving_command_tokens and self.driving_command_num_classes not in (4, 7):
            raise ValueError(
                "VJEPA_WAM driving command tokens expect 4 or 7 one-hot classes, "
                f"got driving_command_num_classes={self.driving_command_num_classes}."
            )
        self.dynamic_command_frame_indices = _cfg_get(
            vjepa_cfg, "dynamic_command_frame_indices", None
        )
        self.condition_frame_index = self._resolve_condition_frame_index(
            self.dynamic_command_frame_indices
        )
        self.ego_dynamic_frame_interval_sec = float(
            _cfg_get(vjepa_cfg, "ego_dynamic_frame_interval_sec", 0.5)
        )
        if self.ego_dynamic_frame_interval_sec <= 0:
            raise ValueError(
                "ego_dynamic_frame_interval_sec must be positive, "
                f"got {self.ego_dynamic_frame_interval_sec}."
            )

        image_mean = torch.tensor(
            _cfg_get(vjepa_cfg, "image_mean", [0.485, 0.456, 0.406]),
            dtype=torch.float32,
        )
        image_std = torch.tensor(
            _cfg_get(vjepa_cfg, "image_std", [0.229, 0.224, 0.225]),
            dtype=torch.float32,
        )
        self.register_buffer(
            "image_mean", image_mean.view(1, 3, 1, 1, 1), persistent=False
        )
        self.register_buffer(
            "image_std", image_std.view(1, 3, 1, 1, 1), persistent=False
        )

        self.encoder, self.encoder_embed, self.predictor = (
            self._build_vjepa_wam_modules(
                vjepa_cfg=vjepa_cfg,
                model_name=model_name,
            )
        )
        pretrained = _cfg_get(vjepa_cfg, "pretrained", None)
        if pretrained is None:
            pretrained = (
                encoder_checkpoint is not None or predictor_checkpoint is not None
            )
        if pretrained:
            if not encoder_checkpoint:
                raise ValueError(
                    "framework.vjepa2_1.encoder_checkpoint is required when pretrained=true."
                )
            self._load_encoder_checkpoint(
                encoder_checkpoint,
                vjepa_cfg=vjepa_cfg,
                model_name=model_name,
            )
            if predictor_checkpoint:
                self._load_predictor_checkpoint(
                    predictor_checkpoint,
                    vjepa_cfg=vjepa_cfg,
                )
        else:
            logger.info(
                "VJEPA_WAM construction: skipping original V-JEPA initialization checkpoint loading."
            )
        if self.use_ema_teacher:
            self._initialize_ema_teacher()

        self.freeze_encoder = _as_bool(
            _cfg_get(vjepa_cfg, "freeze_encoder", True), default=True
        )
        if self.train_encoder:
            self.freeze_encoder = False
        if self.freeze_encoder:
            self.encoder.requires_grad_(False)
            if hasattr(self.encoder, "use_activation_checkpointing"):
                self.encoder.use_activation_checkpointing = False
        if _as_bool(_cfg_get(vjepa_cfg, "freeze_vjepa_mlp", True), default=True):
            self.encoder_embed.requires_grad_(False)
        if _as_bool(_cfg_get(vjepa_cfg, "freeze_predictor", False), default=False):
            self.predictor.requires_grad_(False)

    def _resolve_condition_frame_index(self, frame_indices: Any) -> int:
        if frame_indices is None:
            frame_index = self.pose_current_frame_index
        else:
            indices = (
                [frame_indices]
                if isinstance(frame_indices, int)
                else list(frame_indices)
            )
            indices = [int(value) for value in indices]
            if len(indices) != 1:
                raise ValueError(
                    "VJEPA_WAM expects exactly one dynamic/command frame index, "
                    f"got {indices}."
                )
            frame_index = indices[0]
        if frame_index < 0 or frame_index >= self.wam_context_frames:
            raise ValueError(
                "VJEPA_WAM dynamic/command conditioning frame must be within "
                f"context frames, got {frame_index}."
            )
        return frame_index

    def _build_vjepa_wam_modules(self, vjepa_cfg: Any, model_name: str):
        n_output_distillation = int(vjepa_cfg.n_output_distillation)
        use_activation_checkpointing = _as_bool(
            _cfg_get(vjepa_cfg, "use_activation_checkpointing", True), default=True
        )
        encoder = vit_encoder.__dict__[self.arch_name](
            patch_size=self.patch_size,
            img_size=self.img_size,
            num_frames=self.num_frames,
            tubelet_size=self.tubelet_size,
            use_sdpa=True,
            use_silu=False,
            wide_silu=True,
            uniform_power=False,
            use_rope=True,
            use_activation_checkpointing=use_activation_checkpointing,
            img_temporal_dim_size=1,
            interpolate_rope=True,
            n_output_distillation=n_output_distillation,
            causal_mask_type=self.encoder_causal_mask_type,
            latent_chunk_size=self.latent_chunk_size,
            flex_attention_block_size=int(
                _cfg_get(vjepa_cfg, "encoder_flex_attention_block_size", 128)
            ),
        )
        predictor = vit_wam_world_predictor.__dict__["vit_wam_wm_predictor"](
            img_size=self.img_size,
            patch_size=self.patch_size,
            num_frames=self.num_frames,
            tubelet_size=self.tubelet_size,
            embed_dim=encoder.embed_dim,
            predictor_embed_dim=int(_cfg_get(vjepa_cfg, "predictor_embed_dim", 384)),
            out_embed_dim=_cfg_get(vjepa_cfg, "out_embed_dim", None),
            depth=int(vjepa_cfg.predictor_depth),
            num_heads=int(_cfg_get(vjepa_cfg, "predictor_num_heads", 12)),
            latent_expert_dim=_cfg_get(vjepa_cfg, "latent_expert_dim", None),
            ego_expert_dim=_cfg_get(vjepa_cfg, "ego_expert_dim", None),
            latent_mlp_ratio=_cfg_get(vjepa_cfg, "latent_mlp_ratio", None),
            ego_mlp_ratio=_cfg_get(vjepa_cfg, "ego_mlp_ratio", None),
            action_embed_dim=self.action_embed_dim,
            use_ego_dynamic_tokens=self.use_ego_dynamic_tokens,
            ego_dynamic_dim=self.ego_dynamic_dim,
            use_driving_command_tokens=self.use_driving_command_tokens,
            driving_command_num_classes=self.driving_command_num_classes,
            use_history_ego_pose_tokens=self.use_history_ego_pose_tokens,
            dynamic_command_token_route=self.dynamic_command_token_route,
            context_frames=self.wam_context_frames,
            future_frames=self.wam_future_frames,
            use_future_latent_tokens=self.use_future_latent_tokens,
            predictor_mask=self.predictor_mask,
            use_activation_checkpointing=use_activation_checkpointing,
            use_rope=_as_bool(
                _cfg_get(vjepa_cfg, "predictor_use_rope", True), default=True
            ),
            use_sdpa=_as_bool(
                _cfg_get(vjepa_cfg, "predictor_use_sdpa", True), default=True
            ),
            use_silu=False,
            freeze_vjepa_mlp=_as_bool(
                _cfg_get(vjepa_cfg, "freeze_vjepa_mlp", True), default=True
            ),
            n_output_distillation=n_output_distillation,
        )
        encoder_embed = self._build_encoder_embed(
            embed_dim=encoder.embed_dim,
            predictor_embed_dim=predictor.predictor_embed_dim,
            input_feature_dim=predictor.input_feature_dim,
            hierarchical_layers=predictor.hierarchical_layers,
            use_silu=False,
        )
        self._init_encoder_embed_weights(encoder_embed, init_std=predictor.init_std)
        return encoder, encoder_embed, predictor

    @staticmethod
    def _build_encoder_embed(
        embed_dim: int,
        predictor_embed_dim: int,
        input_feature_dim: int,
        hierarchical_layers: list[int],
        use_silu: bool,
    ) -> nn.Module:
        act_layer = nn.SiLU if use_silu else nn.GELU
        if len(hierarchical_layers) == 1:
            return nn.Linear(embed_dim, predictor_embed_dim, bias=True)
        return nn.Sequential(
            nn.Linear(input_feature_dim, embed_dim, bias=True),
            act_layer(),
            nn.Linear(embed_dim, predictor_embed_dim, bias=True),
        )

    @staticmethod
    def _init_encoder_embed_weights(encoder_embed: nn.Module, init_std: float) -> None:
        def init_weights(module):
            if isinstance(module, nn.Linear):
                trunc_normal_(module.weight, std=init_std)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        encoder_embed.apply(init_weights)

    def _initialize_ema_teacher(self) -> None:
        self.teacher_encoder = deepcopy(self.encoder)
        self.teacher_encoder.requires_grad_(False)
        self.teacher_encoder.eval()
        if hasattr(self.teacher_encoder, "use_activation_checkpointing"):
            self.teacher_encoder.use_activation_checkpointing = False
        logger.info(
            "Initialized VJEPA_WAM EMA teacher encoder from current student weights."
        )

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        key = "predictor.driving_command_embedding.weight"
        weight = state_dict.get(key)
        if (self.driving_command_num_classes == 7 and weight is not None
                and weight.ndim == 2 and weight.shape[0] == 4):
            state_dict = state_dict.copy()
            state_dict[key] = weight[[0, 1, 2, 3, 0, 2, 1]].clone()
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    @torch.no_grad()
    def update_ema_teacher(self) -> float | None:
        if (
            not self.use_ema_teacher
            or not self.ema_update_after_optimizer_step
            or not hasattr(self, "teacher_encoder")
        ):
            return None
        momentum = float(self.ema_momentum)
        for teacher_param, student_param in zip(
            self.teacher_encoder.parameters(), self.encoder.parameters()
        ):
            teacher_data = getattr(teacher_param, "ds_tensor", teacher_param.data)
            student_data = getattr(student_param, "ds_tensor", student_param.data)
            if teacher_data.numel() == 0 or teacher_data.shape != student_data.shape:
                raise RuntimeError(
                    "EMA parameter shards are unavailable or mismatched."
                )
            teacher_data.lerp_(student_data, 1.0 - momentum)
        for teacher_buffer, student_buffer in zip(
            self.teacher_encoder.buffers(), self.encoder.buffers()
        ):
            teacher_buffer.copy_(student_buffer)
        self.teacher_encoder.eval()
        return momentum

    def train(self, mode: bool = True):
        super().train(mode)
        if self.use_ema_teacher and hasattr(self, "teacher_encoder"):
            self.teacher_encoder.eval()
        return self

    def _load_predictor_checkpoint(self, checkpoint: str, vjepa_cfg: Any) -> None:
        checkpoint_path = Path(checkpoint)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"V-JEPA 2.1 predictor checkpoint not found: {checkpoint_path}"
            )
        raw_checkpoint = _load_torch_checkpoint(str(checkpoint_path))
        selected_key, state_dict = _select_nested_state_dict(
            raw_checkpoint,
            _cfg_get(vjepa_cfg, "predictor_checkpoint_key", "predictor"),
            [
                "predictor",
                "projector",
                "ac_predictor",
                "mot_ac_predictor",
                "state_dict",
                "model",
            ],
        )
        state_dict = _extract_prefixed_state_dict(
            state_dict,
            ("predictor.", "projector.", "ac_predictor.", "mot_ac_predictor."),
        )
        predictor_embed_state = {
            key: value
            for key, value in state_dict.items()
            if key == "predictor_embed" or key.startswith("predictor_embed.")
        }
        encoder_embed_state = {}
        for key, value in predictor_embed_state.items():
            target_key = (
                "encoder_embed"
                if key == "predictor_embed"
                else f"encoder_embed.{key.removeprefix('predictor_embed.')}"
            )
            encoder_embed_state[target_key] = value
        target_state = self.state_dict()
        matched_state = {
            key: value
            for key, value in encoder_embed_state.items()
            if key in target_state
            and tuple(target_state[key].shape) == tuple(value.shape)
        }
        if not matched_state:
            raise ValueError(
                "Predictor checkpoint did not contain shape-compatible "
                "predictor_embed tensors for VJEPA_WAM encoder_embed."
            )
        self.load_state_dict(matched_state, strict=False)
        logger.info(
            f"Loaded {len(matched_state)} predictor_embed tensors into VJEPA_WAM "
            f"encoder_embed from `{checkpoint_path}` key `{selected_key}`; WAM "
            "predictor blocks remain randomly initialized."
        )

    def _select_frame_conditioning(
        self,
        ego_dynamics: torch.Tensor | None,
        driving_commands: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        latent_step = self.condition_frame_index // self.tubelet_size
        frame_slot = self.condition_frame_index % self.tubelet_size
        selected_dynamics = (
            None if ego_dynamics is None else ego_dynamics[:, latent_step, frame_slot]
        )
        selected_commands = (
            None
            if driving_commands is None
            else driving_commands[:, latent_step, frame_slot]
        )
        return selected_dynamics, selected_commands

    def _prepare_wam_conditioning(
        self,
        examples: list[dict[str, Any]],
        device: torch.device,
        latent_steps: int,
        frame_count: int | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self.use_ego_dynamic_tokens and not self.use_driving_command_tokens:
            return None, None
        ego_dynamic_frames = (
            self._prepare_ego_dynamic_frames(
                examples,
                device=device,
                frame_count=frame_count,
            )
            if self.use_ego_dynamic_tokens
            else None
        )
        driving_command_frames = (
            self._prepare_driving_command_frames(
                examples,
                device=device,
                frame_count=frame_count,
            )
            if self.use_driving_command_tokens
            else None
        )
        ego_dynamics = (
            self._reshape_tubelet_conditioning(
                ego_dynamic_frames,
                latent_steps,
                self.ego_dynamic_dim,
                "ego dynamics",
            )
            if ego_dynamic_frames is not None
            else None
        )
        driving_commands = (
            self._reshape_tubelet_conditioning(
                driving_command_frames,
                latent_steps,
                self.driving_command_num_classes,
                "driving commands",
            )
            if driving_command_frames is not None
            else None
        )
        return self._select_frame_conditioning(ego_dynamics, driving_commands)

    def _embed_history_latents(self, history_latents: torch.Tensor) -> torch.Tensor:
        if history_latents.ndim != 4:
            raise ValueError(
                "Expected history_latents shape [B, T, L, D], "
                f"got {tuple(history_latents.shape)}."
            )
        batch_size, latent_steps, tokens_per_frame, feature_dim = history_latents.shape
        if latent_steps != self.context_latent_steps:
            raise ValueError(
                f"Expected {self.context_latent_steps} history latent steps, got {latent_steps}."
            )
        if tokens_per_frame != self.predictor.tokens_per_frame:
            raise ValueError(
                f"Expected {self.predictor.tokens_per_frame} tokens per latent step, "
                f"got {tokens_per_frame}."
            )
        if feature_dim != self.predictor.input_feature_dim:
            raise ValueError(
                f"Expected raw V-JEPA feature dim {self.predictor.input_feature_dim}, "
                f"got {feature_dim}."
            )
        return self.encoder_embed(history_latents.flatten(1, 2)).view(
            batch_size,
            self.context_latent_steps,
            self.predictor.tokens_per_frame,
            self.predictor.predictor_embed_dim,
        )

    def _encode_video_features_with_encoder(
        self,
        frames: torch.Tensor,
        encoder: nn.Module,
    ) -> torch.Tensor:
        encoder_features = encoder(frames, training=True)
        tokens_per_step = (self.img_size[0] // self.patch_size) * (
            self.img_size[1] // self.patch_size
        )
        if encoder_features.shape[1] % tokens_per_step != 0:
            raise ValueError(
                f"Encoder token count {encoder_features.shape[1]} is not divisible "
                f"by tokens_per_step {tokens_per_step}."
            )
        encoder_features = encoder_features.view(
            encoder_features.shape[0],
            -1,
            tokens_per_step,
            encoder_features.shape[-1],
        )
        if encoder_features.shape[1] < 2:
            raise ValueError(
                "Expected at least 2 latent steps for WAM prediction, "
                f"got {encoder_features.shape[1]}."
            )
        return encoder_features

    def _encode_training_video(
        self,
        frames: torch.Tensor,
        encoder: nn.Module | None = None,
        requires_grad: bool | None = None,
    ) -> torch.Tensor:
        encoder = self.encoder if encoder is None else encoder
        if requires_grad is None:
            requires_grad = encoder is self.encoder and self.train_encoder
        grad_context = nullcontext() if requires_grad else torch.no_grad()
        with grad_context:
            encoder_features = self._encode_video_features_with_encoder(frames, encoder)
        expected_latent_steps = frames.shape[2] // self.tubelet_size
        if encoder_features.shape[1] != expected_latent_steps:
            raise ValueError(
                f"Expected {expected_latent_steps} encoded latent steps, "
                f"got {encoder_features.shape[1]}."
            )
        return encoder_features

    def forward(self, batch=None, global_step: int | None = None, **kwargs):
        if batch is None:
            batch = kwargs.get("examples", kwargs)
        examples = [batch] if isinstance(batch, dict) else batch
        if not isinstance(examples, list):
            raise TypeError(
                f"VJEPA_WAM expects a list of examples, got {type(examples).__name__}."
            )

        frames = self._prepare_video_tensor(examples)
        device = frames.device
        ego_poses = self._prepare_ego_poses(examples, device=device)
        ego_poses_xy = ego_poses[:, :, :2]
        ego_pose_matrices = self._prepare_ego_pose_matrices(examples, device=device)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            student_frames = frames[:, :, : self.student_context_frames]
            encoder_features = self._encode_training_video(
                student_frames,
                requires_grad=self.train_encoder,
            )
            target_encoder_features = self._encode_training_video(
                frames, encoder=self.teacher_encoder, requires_grad=False
            ).detach()

            predictor_features = (
                encoder_features.detach()
                if self.detach_encoder_features
                else encoder_features
            )
            history_latents = predictor_features[:, : self.context_latent_steps]
            history_latent_tokens = self._embed_history_latents(history_latents)
            target_future_latents = target_encoder_features[:, self.context_latent_steps:]

            total_latent_steps = self.context_latent_steps + self.future_latent_steps
            pose_tokens, _ = self._build_pose_tokens(
                ego_poses_xy,
                latent_steps=total_latent_steps,
                ego_pose_matrices=ego_pose_matrices,
            )
            target_ego_poses = pose_tokens[
                :,
                self.context_latent_steps : self.context_latent_steps
                + self.future_latent_steps,
            ].detach()
            ego_dynamic, driving_command = self._prepare_wam_conditioning(
                examples,
                device=device,
                latent_steps=total_latent_steps,
            )
            pred_future_latents, pred_actions = self.predictor.forward_tokens(
                history_latent_tokens,
                None,
                ego_dynamic=ego_dynamic,
                driving_command=driving_command,
                include_future_latent_tokens=self.use_future_latent_tokens,
            )

        future_latent_l1_loss = F.l1_loss(
            pred_future_latents.float(),
            target_future_latents.float(),
            reduction="mean",
        )
        predicted_ego_poses = pred_actions.view(
            pred_actions.shape[0],
            self.future_latent_steps,
            self.tubelet_size,
            self.pose_target_dim,
        )
        action_l1_loss = self._compute_pose_loss(
            predicted_ego_poses,
            target_ego_poses,
        )

        action_loss = (
            self.latent_loss_weight * future_latent_l1_loss
            + self.pose_loss_weight * action_l1_loss
        )
        predicted_ego_poses_m = self._denormalize_pose_tokens(predicted_ego_poses)
        target_ego_poses_m = self._denormalize_pose_tokens(target_ego_poses)
        ego_pose_l1_m = F.l1_loss(
            predicted_ego_poses_m.float(),
            target_ego_poses_m.float(),
            reduction="mean",
        )
        ego_pose_rmse_m = torch.sqrt(
            F.mse_loss(
                predicted_ego_poses_m.float(),
                target_ego_poses_m.float(),
                reduction="mean",
            )
        )
        output = {
            "action_loss": action_loss,
            "feature_loss": future_latent_l1_loss,
            "latent_l1_loss": future_latent_l1_loss,
            "future_latent_l1_loss": future_latent_l1_loss,
            "future_latent_loss": future_latent_l1_loss,
            "ema_momentum": future_latent_l1_loss.new_tensor(
                self.ema_momentum if self.use_ema_teacher else 0.0
            ),
            "action_l1_loss": action_l1_loss,
            "ego_pose_loss": action_l1_loss,
            "ego_pose_l1_m": ego_pose_l1_m,
            "ego_pose_rmse_m": ego_pose_rmse_m,
            "pred_future_latents": pred_future_latents,
            "predictions": pred_future_latents,
            "target_features": target_future_latents,
            "predicted_ego_poses": predicted_ego_poses,
            "target_ego_poses": target_ego_poses,
            "predicted_ego_poses_m": predicted_ego_poses_m,
            "target_ego_poses_m": target_ego_poses_m,
            "normalized_actions": pred_actions,
        }
        output.update(
            self._pose_component_l1_metrics(
                predicted_ego_poses_m,
                target_ego_poses_m,
                prefix="ego_pose",
            )
        )
        return output

    def encode_context_once(
        self,
        batch=None,
        context_frames: int | None = None,
        return_latent_features: bool = False,
        **kwargs,
    ) -> dict[str, Any]:
        if batch is None:
            batch = kwargs.get("examples", kwargs)
        examples = [batch] if isinstance(batch, dict) else batch
        if not isinstance(examples, list):
            raise TypeError(
                f"VJEPA_WAM expects a list of examples, got {type(examples).__name__}."
            )
        context = (
            self.wam_context_frames if context_frames is None else int(context_frames)
        )
        if context != self.wam_context_frames:
            raise ValueError(
                "VJEPA_WAM has a fixed context length from wam.context_frames, "
                f"got {context}, expected {self.wam_context_frames}."
            )
        context_frames_tensor = self._prepare_video_tensor(
            examples,
            frame_count=context,
        )
        device = context_frames_tensor.device
        context_encoder_features = self._encode_video_features_with_encoder(context_frames_tensor, self.encoder)
        if context_encoder_features.shape[1] != self.context_latent_steps:
            raise ValueError(
                f"Expected {self.context_latent_steps} context latent steps, "
                f"got {context_encoder_features.shape[1]}."
            )
        ego_dynamic, driving_command = self._prepare_wam_conditioning(
            examples,
            device=device,
            latent_steps=self.context_latent_steps,
            frame_count=context,
        )
        predictor_context = (
            context_encoder_features.detach()
            if self.detach_encoder_features
            else context_encoder_features
        )
        history_latent_tokens = self._embed_history_latents(predictor_context)
        context_cache = {
            "history_latents": history_latent_tokens,
            "history_ego_poses": None,
            "ego_dynamic": ego_dynamic,
            "driving_command": driving_command,
            "batch_size": history_latent_tokens.shape[0],
            "device": history_latent_tokens.device,
            "dtype": history_latent_tokens.dtype,
        }
        if return_latent_features:
            context_cache["history_latent_features"] = context_encoder_features
        return context_cache

    def _resolve_wam_history_lengths(
        self,
        examples: list[dict[str, Any]],
        context_frames: int | None = None,
        future_frames: int | None = None,
        future_steps: int | None = None,
    ) -> tuple[int, int, int, int]:
        available_frames = min(len(example.get("image", [])) for example in examples)
        context = (
            self.wam_context_frames if context_frames is None else int(context_frames)
        )
        if future_frames is not None:
            future = int(future_frames)
        elif future_steps is not None:
            future = int(future_steps)
        else:
            future = self.wam_future_frames
        if context != self.wam_context_frames:
            raise ValueError(
                "VJEPA_WAM has a fixed context length from wam.context_frames, "
                f"got {context}, expected {self.wam_context_frames}."
            )
        if future != self.wam_future_frames:
            raise ValueError(
                "VJEPA_WAM has a fixed action horizon from wam.future_frames, "
                f"got {future}, expected {self.wam_future_frames}."
            )
        if available_frames < context:
            raise ValueError(
                f"History sample has {available_frames} image frames, but "
                f"VJEPA_WAM requires {context}."
            )
        return (
            context,
            future,
            self.context_latent_steps,
            self.future_latent_steps,
        )

    def sample_action_direct(
        self,
        context_cache: dict[str, Any],
    ) -> dict[str, torch.Tensor | None]:
        pred_future_latents, normalized_actions = self.predictor.forward_tokens(
            context_cache["history_latents"],
            context_cache["history_ego_poses"],
            ego_dynamic=context_cache.get("ego_dynamic"),
            driving_command=context_cache.get("driving_command"),
            include_future_latent_tokens=self.predict_future_latents_at_inference,
        )
        batch_size = normalized_actions.shape[0]
        actions = self._denormalize_pose_tokens(
            normalized_actions.view(
                batch_size,
                self.future_latent_steps,
                self.tubelet_size,
                self.pose_target_dim,
            )
        ).view(batch_size, self.action_horizon, self.pose_target_dim)
        return {
            "normalized_actions": normalized_actions,
            "actions": actions,
            "pred_future_latents": pred_future_latents,
        }

    def history_rollout_eval(
        self,
        batch=None,
        context_frames: int | None = None,
        future_frames: int | None = None,
        future_steps: int | None = None,
        return_latent_features: bool = False,
        **kwargs,
    ) -> dict[str, Any]:
        if batch is None:
            batch = kwargs.get("examples", kwargs)
        examples = [batch] if isinstance(batch, dict) else batch
        if not isinstance(examples, list):
            raise TypeError(
                f"VJEPA_WAM expects a list of examples, got {type(examples).__name__}."
            )

        context, future, context_steps, resolved_future_steps = (
            self._resolve_wam_history_lengths(
                examples,
                context_frames=context_frames,
                future_frames=future_frames,
                future_steps=future_steps,
            )
        )
        with torch.no_grad():
            context_cache = self.encode_context_once(
                examples,
                context_frames=context,
                return_latent_features=return_latent_features,
            )
            direct_output = self.sample_action_direct(context_cache)

        normalized_actions = direct_output["normalized_actions"]
        predicted_navsim_poses = direct_output["actions"].float()
        predicted_ego_poses = normalized_actions.view(
            normalized_actions.shape[0],
            resolved_future_steps,
            self.tubelet_size,
            self.pose_target_dim,
        )
        predicted_ego_poses_m = predicted_navsim_poses.view(
            predicted_navsim_poses.shape[0],
            resolved_future_steps,
            self.tubelet_size,
            self.pose_target_dim,
        )
        current_ego_poses = self._prepare_ego_poses(
            examples,
            device=predicted_navsim_poses.device,
            frame_count=context,
        )[:, context - 1].float()
        predicted_waypoints_current_frame_m = predicted_navsim_poses[..., :2]
        predicted_waypoints_first_frame_m = self._waypoints_to_first_frame(
            predicted_waypoints_current_frame_m,
            current_ego_poses,
        )
        output = {
            "predictions": direct_output["pred_future_latents"],
            "predicted_ego_poses": predicted_ego_poses,
            "predicted_ego_poses_m": predicted_ego_poses_m,
            "predicted_waypoints_first_frame_m": predicted_waypoints_first_frame_m,
            "predicted_waypoints_current_frame_m": predicted_waypoints_current_frame_m,
            "predicted_navsim_poses": predicted_navsim_poses,
            "normalized_actions": normalized_actions,
            "eval_context_frames": context,
            "eval_future_frames": future,
            "eval_context_steps": context_steps,
            "eval_future_steps": resolved_future_steps,
        }
        if return_latent_features:
            output["history_latent_features"] = context_cache["history_latent_features"]
        return output

    def predict_action(self, examples=None, **kwargs):
        if examples is None:
            examples = kwargs.get("batch", kwargs)
        output = self.history_rollout_eval(examples, **kwargs)
        return {
            "normalized_actions": output["normalized_actions"]
            .detach()
            .cpu()
            .float()
            .numpy(),
        }


__all__ = ["VJEPA_WAM", "VJEPA_WAMDefaultConfig"]
