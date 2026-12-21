# Copyright 2026 starVLA community.
# Licensed under the MIT License.
"""Direct feed-forward world/action predictor for V-JEPA 2.1 features."""

import math
from functools import partial

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from starVLA.model.modules.projector.vjepa2_1.ac_predictor import (
    _hierarchical_layers_for_depth,
)
from starVLA.model.modules.projector.vjepa2_1.mot_ac_predictor import MoTACBlock
from starVLA.model.modules.world_model.vjepa2_1.utils.tensors import trunc_normal_


class VisionTransformerWAMWMPredictor(nn.Module):
    """Joint latent/action predictor initialized from learnable action queries."""

    def __init__(
        self,
        img_size=(224, 224),
        patch_size=16,
        num_frames=12,
        tubelet_size=2,
        embed_dim=768,
        predictor_embed_dim=384,
        out_embed_dim=None,
        depth=12,
        num_heads=8,
        latent_expert_dim=None,
        ego_expert_dim=None,
        mlp_ratio=4.0,
        latent_mlp_ratio=None,
        ego_mlp_ratio=None,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        init_std=0.02,
        use_silu=False,
        wide_silu=True,
        use_activation_checkpointing=False,
        use_rope=True,
        use_sdpa=True,
        action_embed_dim=3,
        use_ego_dynamic_tokens=True,
        ego_dynamic_dim=4,
        use_driving_command_tokens=True,
        driving_command_num_classes=4,
        use_history_ego_pose_tokens=False,
        dynamic_command_token_route="latent",
        context_frames=4,
        future_frames=8,
        use_future_latent_tokens=True,
        predictor_mask="asymmetric",
        freeze_vjepa_mlp=True,
        **kwargs,
    ):
        super().__init__()
        if predictor_embed_dim % num_heads != 0:
            raise ValueError(
                f"predictor_embed_dim={predictor_embed_dim} must be divisible by num_heads={num_heads}."
            )
        if type(img_size) is int:
            img_size = (img_size, img_size)
        self.img_height, self.img_width = img_size
        self.patch_size = int(patch_size)
        self.grid_height = self.img_height // self.patch_size
        self.grid_width = self.img_width // self.patch_size
        self.num_frames = int(num_frames)
        self.tubelet_size = int(tubelet_size)
        self.context_frames = int(context_frames)
        self.future_frames = int(future_frames)
        if self.context_frames % self.tubelet_size != 0:
            raise ValueError(
                f"context_frames={self.context_frames} must be divisible by tubelet_size={self.tubelet_size}."
            )
        if self.future_frames % self.tubelet_size != 0:
            raise ValueError(
                f"future_frames={self.future_frames} must be divisible by tubelet_size={self.tubelet_size}."
            )
        self.context_latent_steps = self.context_frames // self.tubelet_size
        self.future_latent_steps = self.future_frames // self.tubelet_size
        self.total_latent_steps = self.context_latent_steps + self.future_latent_steps
        self.tokens_per_frame = self.grid_height * self.grid_width
        self.action_horizon = self.future_frames
        self.use_action_expert = True
        self.use_future_latent_tokens = bool(use_future_latent_tokens)
        if predictor_mask != "asymmetric":
            raise ValueError(f"Unsupported predictor_mask: {predictor_mask!r}.")
        self.predictor_mask = predictor_mask
        self.action_embed_dim = int(action_embed_dim)
        self.predictor_embed_dim = int(predictor_embed_dim)
        self.latent_expert_dim = (
            predictor_embed_dim if latent_expert_dim is None else int(latent_expert_dim)
        )
        self.ego_expert_dim = (
            predictor_embed_dim if ego_expert_dim is None else int(ego_expert_dim)
        )
        if self.latent_expert_dim <= 0:
            raise ValueError(
                f"latent_expert_dim must be positive, got {self.latent_expert_dim}."
            )
        if self.ego_expert_dim <= 0:
            raise ValueError(
                f"ego_expert_dim must be positive, got {self.ego_expert_dim}."
            )
        if self.action_embed_dim <= 0:
            raise ValueError(
                f"action_embed_dim must be positive, got {self.action_embed_dim}."
            )

        if not (use_ego_dynamic_tokens and use_driving_command_tokens and use_future_latent_tokens and use_rope):
            raise ValueError("JEWAM requires dynamics, commands, future slots and RoPE")
        if use_history_ego_pose_tokens or dynamic_command_token_route != "latent":
            raise ValueError("Expected latent conditioning without history pose tokens")
        self.ego_dynamic_dim = int(ego_dynamic_dim)
        self.driving_command_num_classes = int(driving_command_num_classes)
        self.dynamic_command_token_route = dynamic_command_token_route
        self.use_activation_checkpointing = bool(use_activation_checkpointing)
        self.use_rope = bool(use_rope)
        self.use_sdpa = bool(use_sdpa)
        self.freeze_vjepa_mlp = bool(freeze_vjepa_mlp)

        all_hierarchical_layers = _hierarchical_layers_for_depth(depth)
        n_output_distillation = int(
            kwargs.get("n_output_distillation", len(all_hierarchical_layers))
        )
        if not 1 <= n_output_distillation <= len(all_hierarchical_layers):
            raise ValueError(
                "n_output_distillation must be in "
                f"[1, {len(all_hierarchical_layers)}], got {n_output_distillation}."
            )
        self.hierarchical_layers = all_hierarchical_layers[-n_output_distillation:]
        self.input_feature_dim = int(embed_dim) * len(self.hierarchical_layers)
        if out_embed_dim is None:
            out_embed_dim = embed_dim
        self.output_feature_dim = len(self.hierarchical_layers) * int(out_embed_dim)

        self.future_latent_slots = nn.Parameter(
            torch.zeros(
                1,
                self.future_latent_steps,
                self.tokens_per_frame,
                predictor_embed_dim,
            )
        )
        self.future_action_queries = nn.Parameter(
            torch.zeros(1, self.action_horizon, predictor_embed_dim)
        )
        self.latent_position_embed = nn.Parameter(
            torch.zeros(
                1,
                self.total_latent_steps,
                self.tokens_per_frame,
                predictor_embed_dim,
            )
        )
        # Positional weights remain part of the released state even with RoPE.
        self.condition_position_embed = nn.Parameter(torch.zeros(1, 2, predictor_embed_dim))
        self.action_position_embed = nn.Parameter(
            torch.zeros(1, self.action_horizon, predictor_embed_dim)
        )
        self.action_type_embed = nn.Parameter(torch.zeros(1, 1, predictor_embed_dim))
        self.ego_dynamic_encoder = nn.Linear(self.ego_dynamic_dim, predictor_embed_dim, bias=True)
        self.driving_command_embedding = nn.Embedding(self.driving_command_num_classes, predictor_embed_dim)

        act_layer = nn.SiLU if use_silu else nn.GELU
        latent_mlp_ratio = mlp_ratio if latent_mlp_ratio is None else latent_mlp_ratio
        ego_mlp_ratio = mlp_ratio if ego_mlp_ratio is None else ego_mlp_ratio
        dpr = [value.item() for value in torch.linspace(0, drop_path_rate, depth)]
        self.predictor_blocks = nn.ModuleList(
            [
                MoTACBlock(
                    use_rope=self.use_rope,
                    grid_size=self.grid_height,
                    dim=predictor_embed_dim,
                    num_heads=num_heads,
                    latent_expert_dim=self.latent_expert_dim,
                    ego_expert_dim=self.ego_expert_dim,
                    latent_mlp_ratio=latent_mlp_ratio,
                    ego_mlp_ratio=ego_mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[layer_id],
                    act_layer=act_layer,
                    wide_silu=wide_silu,
                    norm_layer=norm_layer,
                    use_sdpa=self.use_sdpa,
                    is_causal=False,
                    use_ego_expert=True,
                )
                for layer_id in range(depth)
            ]
        )
        self.latent_predictor_norm = norm_layer(predictor_embed_dim)
        self.latent_predictor_proj = nn.Linear(
            predictor_embed_dim,
            self.output_feature_dim,
            bias=True,
        )
        self.context_predictor_norm = norm_layer(predictor_embed_dim)
        self.context_predictor_proj = nn.Linear(
            predictor_embed_dim,
            self.output_feature_dim,
            bias=True,
        )
        self.action_norm = norm_layer(predictor_embed_dim)
        self.action_head = nn.Linear(
            predictor_embed_dim,
            self.action_embed_dim,
            bias=True,
        )

        self.init_std = float(init_std)
        self.apply(self._init_weights)
        self._rescale_blocks()
        for parameter in (
            self.future_latent_slots,
            self.future_action_queries,
            self.latent_position_embed,
            self.condition_position_embed,
            self.action_position_embed,
            self.action_type_embed,
        ):
            if parameter is not None:
                trunc_normal_(parameter, std=self.init_std)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=self.init_std)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Embedding):
            trunc_normal_(module.weight, std=self.init_std)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)

    def _rescale_blocks(self):
        def rescale(parameter, layer_id):
            parameter.div_(math.sqrt(2.0 * layer_id))

        for layer_id, layer in enumerate(self.predictor_blocks, start=1):
            for expert in (layer.latent_expert, layer.ego_expert):
                mlp_proj = (
                    expert.mlp.fc3 if hasattr(expert.mlp, "fc3") else expert.mlp.fc2
                )
                if isinstance(expert.attn_residual_proj, nn.Linear):
                    rescale(expert.attn_residual_proj.weight.data, layer_id)
                else:
                    rescale(expert.proj.weight.data, layer_id)
                if isinstance(expert.mlp_residual_proj, nn.Linear):
                    rescale(expert.mlp_residual_proj.weight.data, layer_id)
                else:
                    rescale(mlp_proj.weight.data, layer_id)

    def _validate_history_latents(self, history_latents):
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
        if tokens_per_frame != self.tokens_per_frame:
            raise ValueError(
                f"Expected {self.tokens_per_frame} tokens per latent step, got {tokens_per_frame}."
            )
        if feature_dim != self.predictor_embed_dim:
            raise ValueError(
                "Expected projected latent feature dim "
                f"{self.predictor_embed_dim}, got {feature_dim}."
            )
        return batch_size

    @staticmethod
    def _validate_condition_token(token, dim, name, batch_size):
        if token is None:
            raise ValueError(f"{name} is required by this predictor configuration.")
        expected_shape = (batch_size, dim)
        if tuple(token.shape) != expected_shape:
            raise ValueError(
                f"Expected {name} shape {expected_shape}, got {tuple(token.shape)}."
            )

    def _build_condition_tokens(
        self,
        ego_dynamic,
        driving_command,
        batch_size,
        dtype,
    ):
        self._validate_condition_token(ego_dynamic, self.ego_dynamic_dim, "ego_dynamic", batch_size)
        self._validate_condition_token(
            driving_command, self.driving_command_num_classes, "driving_command", batch_size
        )
        dynamics = self.ego_dynamic_encoder(ego_dynamic).to(dtype=dtype)
        command_ids = driving_command.argmax(dim=-1).long()
        commands = self.driving_command_embedding(command_ids).to(dtype=dtype)
        return torch.stack([dynamics, commands], dim=1)

    def _build_joint_sequence(
        self,
        history_latents,
        history_ego_poses=None,
        ego_dynamic=None,
        driving_command=None,
        include_future_latent_tokens=None,
    ):
        if include_future_latent_tokens is None:
            include_future_latent_tokens = self.use_future_latent_tokens
        include_future_latent_tokens = bool(include_future_latent_tokens)
        batch_size = self._validate_history_latents(history_latents)
        latent_tokens = history_latents
        if history_ego_poses is not None:
            raise ValueError("JEWAM does not use history ego poses")
        visual_tokens = latent_tokens
        if include_future_latent_tokens:
            future_slots = self.future_latent_slots.to(
                device=latent_tokens.device,
                dtype=latent_tokens.dtype,
            ).expand(batch_size, -1, -1, -1)
            visual_tokens = torch.cat([latent_tokens, future_slots], dim=1)
        action_tokens = self.future_action_queries.to(
            device=visual_tokens.device,
            dtype=visual_tokens.dtype,
        ).expand(batch_size, -1, -1)
        action_tokens = action_tokens + self.action_type_embed.to(
            device=action_tokens.device,
            dtype=action_tokens.dtype,
        )
        action_tokens = action_tokens.view(
            batch_size,
            self.future_latent_steps,
            self.tubelet_size,
            self.predictor_embed_dim,
        )

        latent_condition_tokens = self._build_condition_tokens(
            ego_dynamic,
            driving_command,
            batch_size=batch_size,
            dtype=visual_tokens.dtype,
        )

        sequence_parts = []
        future_action_slices = []
        future_visual_slices = []
        ego_token_positions = []
        visual_token_positions = []
        latent_rope_token_indices = []
        ego_latent_ids = []
        ego_slot_ids = []
        cursor = 0
        condition_latent_step = self.context_latent_steps - 1
        for latent_step in range(self.total_latent_steps):
            if latent_step >= self.context_latent_steps:
                future_step = latent_step - self.context_latent_steps
                step_action_tokens = action_tokens[:, future_step]
                future_action_slices.append((cursor, cursor + self.tubelet_size))
                sequence_parts.append(step_action_tokens)
                token_count = step_action_tokens.shape[1]
                ego_token_positions.extend(range(cursor, cursor + token_count))
                ego_latent_ids.extend([latent_step] * token_count)
                ego_slot_ids.extend(range(token_count))
                cursor += token_count

            if latent_step < self.context_latent_steps or include_future_latent_tokens:
                visual_start = cursor
                sequence_parts.append(visual_tokens[:, latent_step])
                cursor += self.tokens_per_frame
                latent_rope_start = len(visual_token_positions)
                visual_token_positions.extend(range(visual_start, cursor))
                latent_rope_token_indices.extend(
                    range(
                        latent_rope_start,
                        latent_rope_start + self.tokens_per_frame,
                    )
                )
                if latent_step >= self.context_latent_steps:
                    future_visual_slices.append((visual_start, cursor))

            if (
                latent_condition_tokens is not None
                and latent_step == condition_latent_step
            ):
                condition_count = latent_condition_tokens.shape[1]
                sequence_parts.append(latent_condition_tokens)
                visual_token_positions.extend(range(cursor, cursor + condition_count))
                cursor += condition_count

        metadata_device = visual_tokens.device
        token_metadata = {
            "seq_len": cursor,
            "visual_token_positions": torch.tensor(
                visual_token_positions,
                dtype=torch.long,
                device=metadata_device,
            ),
            "ego_token_positions": torch.tensor(
                ego_token_positions,
                dtype=torch.long,
                device=metadata_device,
            ),
            "ego_latent_ids": torch.tensor(
                ego_latent_ids,
                dtype=torch.long,
                device=metadata_device,
            ),
            "ego_slot_ids": torch.tensor(
                ego_slot_ids,
                dtype=torch.long,
                device=metadata_device,
            ),
            "latent_rope_token_indices": torch.tensor(
                latent_rope_token_indices,
                dtype=torch.long,
                device=metadata_device,
            ),
            "latent_rope_steps": (
                self.total_latent_steps
                if include_future_latent_tokens
                else self.context_latent_steps
            ),
        }
        return (
            torch.cat(sequence_parts, dim=1),
            future_action_slices,
            future_visual_slices,
            token_metadata,
        )

    def _build_predictor_attention_mask(
        self,
        seq_len,
        future_action_slices,
        future_visual_slices,
        device,
    ):
        # SDPA True means visible. Future visual queries can also see actions.
        group_ids = torch.zeros(seq_len, dtype=torch.long, device=device)
        for start, end in future_action_slices:
            group_ids[start:end] = 1
        for start, end in future_visual_slices:
            group_ids[start:end] = 2
        allow = (group_ids[:, None] == group_ids[None, :]) | (group_ids[None, :] == 0)
        allow |= (group_ids[:, None] == 2) & (group_ids[None, :] == 1)
        return allow

    def forward_tokens(
        self,
        history_latents,
        history_ego_poses=None,
        *,
        ego_dynamic=None,
        driving_command=None,
        include_future_latent_tokens=None,
    ):
        if include_future_latent_tokens is None:
            include_future_latent_tokens = self.use_future_latent_tokens
        include_future_latent_tokens = bool(include_future_latent_tokens)
        (
            x,
            future_action_slices,
            future_visual_slices,
            token_metadata,
        ) = self._build_joint_sequence(
            history_latents,
            history_ego_poses,
            ego_dynamic=ego_dynamic,
            driving_command=driving_command,
            include_future_latent_tokens=include_future_latent_tokens,
        )
        attn_mask = self._build_predictor_attention_mask(
            token_metadata["seq_len"],
            future_action_slices,
            future_visual_slices,
            x.device,
        )
        block_kwargs = {
            "mask": None,
            "attn_mask": attn_mask,
            "block_mask": None,
            "T": self.total_latent_steps,
            "H": self.grid_height,
            "W": self.grid_width,
            "action_tokens": self.tubelet_size,
            "token_metadata": token_metadata,
        }
        for block in self.predictor_blocks:
            if self.use_activation_checkpointing:
                x = checkpoint(
                    block,
                    x,
                    **block_kwargs,
                    use_reentrant=False,
                )
            else:
                x = block(x, **block_kwargs)

        pred_future_latents = None
        if include_future_latent_tokens:
            future_hidden = torch.stack(
                [x[:, start:end] for start, end in future_visual_slices],
                dim=1,
            )
            pred_future_latents = self.latent_predictor_proj(
                self.latent_predictor_norm(future_hidden)
            )
        action_hidden = torch.cat(
            [x[:, start:end] for start, end in future_action_slices],
            dim=1,
        )
        pred_actions = self.action_head(self.action_norm(action_hidden))
        return pred_future_latents, pred_actions

    def forward(
        self,
        history_latents,
        history_ego_poses=None,
        *,
        ego_dynamic=None,
        driving_command=None,
        include_future_latent_tokens=None,
    ):
        return self.forward_tokens(
            history_latents,
            history_ego_poses,
            ego_dynamic=ego_dynamic,
            driving_command=driving_command,
            include_future_latent_tokens=include_future_latent_tokens,
        )


def vit_wam_wm_predictor(**kwargs):
    return VisionTransformerWAMWMPredictor(
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )


__all__ = ["VisionTransformerWAMWMPredictor", "vit_wam_wm_predictor"]
