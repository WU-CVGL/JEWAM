# Copyright 2026 starVLA community.
# Licensed under the MIT License.
#
# MoT-style action-conditioned V-JEPA2.1 predictor. Ego tokens and latent tokens
# use independent expert parameters, while attention is computed over the same
# globally ordered token sequence used by ac_predictor.py.


import torch
import torch.nn as nn

from starVLA.model.modules.projector.vjepa2_1.ac_predictor import (
    _attention,
    _rotate_queries_or_keys,
)
from starVLA.model.modules.world_model.vjepa2_1.utils.modules import (
    DropPath,
    MLP,
    SwiGLUFFN,
)


class _MoTACExpert(nn.Module):
    def __init__(
        self,
        input_dim,
        expert_dim,
        attn_dim,
        mlp_ratio=4.0,
        qkv_bias=False,
        drop=0.0,
        act_layer=nn.GELU,
        wide_silu=True,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.expert_dim = expert_dim
        self.attn_dim = attn_dim
        self.input_proj = (
            nn.Identity()
            if input_dim == expert_dim
            else nn.Linear(input_dim, expert_dim)
        )
        self.attn_residual_proj = (
            nn.Identity()
            if expert_dim == input_dim
            else nn.Linear(expert_dim, input_dim)
        )
        self.mlp_residual_proj = (
            nn.Identity()
            if expert_dim == input_dim
            else nn.Linear(expert_dim, input_dim)
        )

        self.norm1 = norm_layer(expert_dim)
        self.qkv = nn.Linear(expert_dim, attn_dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(attn_dim, expert_dim)
        self.proj_drop = nn.Dropout(drop)
        self.norm2 = norm_layer(expert_dim)

        mlp_hidden_dim = int(expert_dim * mlp_ratio)
        if act_layer is nn.SiLU:
            self.mlp = SwiGLUFFN(
                in_features=expert_dim,
                hidden_features=mlp_hidden_dim,
                act_layer=act_layer,
                wide_silu=wide_silu,
                drop=drop,
            )
        else:
            self.mlp = MLP(
                in_features=expert_dim,
                hidden_features=mlp_hidden_dim,
                act_layer=act_layer,
                drop=drop,
            )

    def project_input(self, x):
        return self.input_proj(x)

    def project_attention_output(self, x):
        return self.attn_residual_proj(self.proj_drop(self.proj(x)))

    def project_mlp_output(self, x):
        return self.mlp_residual_proj(self.mlp(self.norm2(x)))


class MoTACBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        latent_expert_dim=None,
        ego_expert_dim=None,
        latent_mlp_ratio=4.0,
        ego_mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        wide_silu=True,
        norm_layer=nn.LayerNorm,
        use_sdpa=True,
        is_causal=False,
        grid_size=16,
        use_rope=False,
        use_ego_expert=True,
        **kwargs,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(
                f"dim ({dim}) must be divisible by num_heads ({num_heads})."
            )
        self.use_ego_expert = bool(use_ego_expert)
        latent_expert_dim = dim if latent_expert_dim is None else int(latent_expert_dim)
        ego_expert_dim = dim if ego_expert_dim is None else int(ego_expert_dim)
        if latent_expert_dim <= 0:
            raise ValueError(
                f"latent_expert_dim must be positive, got {latent_expert_dim}."
            )
        if self.use_ego_expert and ego_expert_dim <= 0:
            raise ValueError(
                f"ego_expert_dim must be positive when use_ego_expert=True, got {ego_expert_dim}."
            )
        self.input_dim = dim
        self.attn_dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop_prob = drop
        self.use_sdpa = use_sdpa
        self.is_causal = is_causal
        self.grid_size = grid_size
        self.use_rope = use_rope

        self.d_dim = int(2 * ((head_dim // 3) // 2))
        self.h_dim = int(2 * ((head_dim // 3) // 2))
        self.w_dim = int(2 * ((head_dim // 3) // 2))
        self.ego_time_dim = int(2 * ((head_dim // 2) // 2))
        self.ego_slot_dim = int(2 * (((head_dim - self.ego_time_dim) // 2)))

        self.latent_expert = _MoTACExpert(
            input_dim=dim,
            expert_dim=latent_expert_dim,
            attn_dim=self.attn_dim,
            mlp_ratio=latent_mlp_ratio,
            qkv_bias=qkv_bias,
            drop=drop,
            act_layer=act_layer,
            wide_silu=wide_silu,
            norm_layer=norm_layer,
        )
        self.ego_expert = (
            _MoTACExpert(
                input_dim=dim,
                expert_dim=ego_expert_dim,
                attn_dim=self.attn_dim,
                mlp_ratio=ego_mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop,
                act_layer=act_layer,
                wide_silu=wide_silu,
                norm_layer=norm_layer,
            )
            if self.use_ego_expert
            else None
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def _validate_ego_expert_usage(self, action_tokens, token_metadata=None):
        if self.use_ego_expert:
            return
        if action_tokens != 0:
            raise ValueError(
                "MoTACBlock was constructed with use_ego_expert=False and only supports action_tokens=0."
            )
        if token_metadata is None:
            return
        ego_positions = token_metadata.get("ego_token_positions")
        if ego_positions is not None and ego_positions.numel() > 0:
            raise ValueError(
                "MoTACBlock was constructed with use_ego_expert=False but token_metadata contains ego tokens."
            )

    def _get_frame_pos(self, ids, H_patches, W_patches):
        tokens_per_frame = int(H_patches * W_patches)
        return ids // tokens_per_frame

    def _get_height_pos(self, ids, H_patches, W_patches):
        tokens_per_frame = int(H_patches * W_patches)
        tokens_per_row = W_patches
        frame_ids = self._get_frame_pos(ids, H_patches, W_patches)
        ids = ids - tokens_per_frame * frame_ids
        return ids // tokens_per_row

    def separate_positions(self, ids, H_patches, W_patches):
        tokens_per_frame = int(H_patches * W_patches)
        tokens_per_row = W_patches
        frame_ids = self._get_frame_pos(ids, H_patches, W_patches)
        height_ids = self._get_height_pos(ids, H_patches, W_patches)
        width_ids = (ids - tokens_per_frame * frame_ids) - tokens_per_row * height_ids
        return 1.0 * frame_ids, 1.0 * height_ids, 1.0 * width_ids

    def _split_modal_tokens(self, x, T, H, W, action_tokens, token_metadata=None):
        if token_metadata is not None:
            ego_positions = token_metadata["ego_token_positions"]
            visual_positions = token_metadata["visual_token_positions"]
            ego_tokens = x.index_select(1, ego_positions)
            latent_tokens = x.index_select(1, visual_positions)
            return ego_tokens, latent_tokens

        B = x.size(0)
        C = x.size(-1)
        tokens_per_step = action_tokens + (H * W)
        x = x.view(B, T, tokens_per_step, C)
        ego_tokens = None
        if action_tokens > 0:
            ego_tokens = x[:, :, :action_tokens, :].flatten(1, 2)
        latent_tokens = x[:, :, action_tokens:, :].flatten(1, 2)
        return ego_tokens, latent_tokens

    def _merge_modal_tokens(
        self, ego_tokens, latent_tokens, T, H, W, action_tokens, token_metadata=None
    ):
        if token_metadata is not None:
            B = latent_tokens.size(0)
            C = latent_tokens.size(-1)
            out = latent_tokens.new_empty(B, int(token_metadata["seq_len"]), C)
            out[:, token_metadata["visual_token_positions"], :] = latent_tokens
            ego_positions = token_metadata["ego_token_positions"]
            if ego_positions.numel() > 0:
                out[:, ego_positions, :] = ego_tokens
            return out

        B = latent_tokens.size(0)
        C = latent_tokens.size(-1)
        latent_tokens = latent_tokens.view(B, T, H * W, C)
        if action_tokens <= 0:
            return latent_tokens.flatten(1, 2)

        ego_tokens = ego_tokens.view(B, T, action_tokens, C)
        return torch.cat([ego_tokens, latent_tokens], dim=2).flatten(1, 2)

    def _compute_qkv(self, expert, x):
        B, N, _ = x.shape
        return (
            expert.qkv(x)
            .reshape(B, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )

    def _merge_modal_attention(
        self, ego_x, latent_x, T, H, W, action_tokens, token_metadata=None
    ):
        if token_metadata is not None:
            B = latent_x.size(0)
            out = latent_x.new_empty(
                B, self.num_heads, int(token_metadata["seq_len"]), latent_x.size(-1)
            )
            out[:, :, token_metadata["visual_token_positions"], :] = latent_x
            ego_positions = token_metadata["ego_token_positions"]
            if ego_positions.numel() > 0:
                out[:, :, ego_positions, :] = ego_x
            return out

        B = latent_x.size(0)
        latent_x = latent_x.view(B, self.num_heads, T, H * W, -1)
        if action_tokens <= 0:
            return latent_x.flatten(2, 3)

        ego_x = ego_x.view(B, self.num_heads, T, action_tokens, -1)
        return torch.cat([ego_x, latent_x], dim=3).flatten(2, 3)

    def _apply_ego_rope(
        self,
        q,
        k,
        T,
        action_tokens,
        ego_latent_ids=None,
        ego_slot_ids=None,
    ):
        if self.ego_time_dim <= 0 and self.ego_slot_dim <= 0:
            return q, k

        if ego_latent_ids is None:
            time_pos = torch.arange(T, device=q.device).repeat_interleave(action_tokens)
        else:
            time_pos = ego_latent_ids
        if ego_slot_ids is None:
            slot_pos = torch.arange(action_tokens, device=q.device).repeat(T)
        else:
            slot_pos = ego_slot_ids

        q_parts = []
        k_parts = []
        s = 0
        if self.ego_time_dim > 0:
            e = s + self.ego_time_dim
            q_parts.append(_rotate_queries_or_keys(q[..., s:e], pos=time_pos))
            k_parts.append(_rotate_queries_or_keys(k[..., s:e], pos=time_pos))
            s = e
        if self.ego_slot_dim > 0:
            e = s + self.ego_slot_dim
            q_parts.append(_rotate_queries_or_keys(q[..., s:e], pos=slot_pos))
            k_parts.append(_rotate_queries_or_keys(k[..., s:e], pos=slot_pos))
            s = e
        if s < self.head_dim:
            q_parts.append(q[..., s:])
            k_parts.append(k[..., s:])
        return torch.cat(q_parts, dim=-1), torch.cat(k_parts, dim=-1)

    def _latent_rope_positions(self, mask, T, H, W, device):
        if mask is not None:
            mask = mask.unsqueeze(1).repeat(1, self.num_heads, 1)
            d_mask, h_mask, w_mask = self.separate_positions(mask, H, W)
        else:
            mask = torch.arange(int(T * H * W), device=device)
            d_mask, h_mask, w_mask = self.separate_positions(mask, H, W)

        h_mask *= self.grid_size / H
        w_mask *= self.grid_size / W
        return d_mask, h_mask, w_mask

    def _apply_latent_rope(self, q, k, mask, T, H, W):
        d_mask, h_mask, w_mask = self._latent_rope_positions(mask, T, H, W, q.device)

        s = 0
        qd = _rotate_queries_or_keys(q[..., s : s + self.d_dim], pos=d_mask)
        kd = _rotate_queries_or_keys(k[..., s : s + self.d_dim], pos=d_mask)
        s += self.d_dim
        qh = _rotate_queries_or_keys(q[..., s : s + self.h_dim], pos=h_mask)
        kh = _rotate_queries_or_keys(k[..., s : s + self.h_dim], pos=h_mask)
        s += self.h_dim
        qw = _rotate_queries_or_keys(q[..., s : s + self.w_dim], pos=w_mask)
        kw = _rotate_queries_or_keys(k[..., s : s + self.w_dim], pos=w_mask)
        s += self.w_dim

        if s < self.head_dim:
            qr = q[..., s:]
            kr = k[..., s:]
            return torch.cat([qd, qh, qw, qr], dim=-1), torch.cat(
                [kd, kh, kw, kr], dim=-1
            )

        return torch.cat([qd, qh, qw], dim=-1), torch.cat([kd, kh, kw], dim=-1)

    def _apply_latent_rope_with_metadata(
        self, q, k, mask, T, H, W, token_metadata=None
    ):
        if token_metadata is None or "latent_rope_token_indices" not in token_metadata:
            return self._apply_latent_rope(q, k, mask, T, H, W)

        rope_indices = token_metadata["latent_rope_token_indices"].to(device=q.device)
        latent_rope_steps = int(token_metadata.get("latent_rope_steps", T))
        expected_rope_tokens = int(latent_rope_steps * H * W)
        if rope_indices.numel() != expected_rope_tokens:
            raise ValueError(
                "latent_rope_token_indices must select exactly the visual latent tokens: "
                f"expected {expected_rope_tokens}, got {rope_indices.numel()}."
            )

        rope_q = q.index_select(2, rope_indices)
        rope_k = k.index_select(2, rope_indices)
        rope_q, rope_k = self._apply_latent_rope(
            rope_q,
            rope_k,
            mask,
            latent_rope_steps,
            H,
            W,
        )
        q = q.index_copy(2, rope_indices, rope_q)
        k = k.index_copy(2, rope_indices, rope_k)
        return q, k

    def _attention(self, q, k, v, attn_mask=None, block_mask=None):
        if block_mask is not None or attn_mask is not None or self.use_sdpa:
            return _attention(
                q,
                k,
                v,
                dropout_p=self.proj_drop_prob,
                is_causal=self.is_causal,
                attn_mask=attn_mask,
                block_mask=block_mask,
            )

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        return attn @ v

    def _attention_output(
        self,
        x,
        mask,
        attn_mask,
        block_mask,
        T,
        H,
        W,
        action_tokens,
        token_metadata=None,
    ):
        self._validate_ego_expert_usage(action_tokens, token_metadata=token_metadata)
        B, N, C = x.size()
        if C != self.input_dim:
            raise ValueError(f"Expected input dim {self.input_dim}, got {C}.")
        expected_tokens = (
            int(token_metadata["seq_len"])
            if token_metadata is not None
            else T * (action_tokens + (H * W))
        )
        if N != expected_tokens:
            raise ValueError(
                f"Expected {expected_tokens} tokens for T={T}, action_tokens={action_tokens}, "
                f"H={H}, W={W}; got {N}."
            )

        ego_tokens, latent_tokens = self._split_modal_tokens(
            x, T, H, W, action_tokens, token_metadata=token_metadata
        )
        latent_tokens = self.latent_expert.project_input(latent_tokens)
        latent_tokens = self.latent_expert.norm1(latent_tokens)
        latent_qkv = self._compute_qkv(self.latent_expert, latent_tokens)
        latent_q, latent_k, latent_v = latent_qkv[0], latent_qkv[1], latent_qkv[2]

        ego_q = ego_k = ego_v = None
        if action_tokens > 0:
            ego_tokens = self.ego_expert.project_input(ego_tokens)
            ego_tokens = self.ego_expert.norm1(ego_tokens)
            ego_qkv = self._compute_qkv(self.ego_expert, ego_tokens)
            ego_q, ego_k, ego_v = ego_qkv[0], ego_qkv[1], ego_qkv[2]

        if self.use_rope:
            latent_q, latent_k = self._apply_latent_rope_with_metadata(
                latent_q,
                latent_k,
                mask,
                T,
                H,
                W,
                token_metadata=token_metadata,
            )
            if action_tokens > 0:
                ego_latent_ids = (
                    None if token_metadata is None else token_metadata["ego_latent_ids"]
                )
                ego_slot_ids = (
                    None if token_metadata is None else token_metadata["ego_slot_ids"]
                )
                ego_q, ego_k = self._apply_ego_rope(
                    ego_q,
                    ego_k,
                    T,
                    action_tokens,
                    ego_latent_ids=ego_latent_ids,
                    ego_slot_ids=ego_slot_ids,
                )

        q = self._merge_modal_attention(
            ego_q, latent_q, T, H, W, action_tokens, token_metadata=token_metadata
        )
        k = self._merge_modal_attention(
            ego_k, latent_k, T, H, W, action_tokens, token_metadata=token_metadata
        )
        v = self._merge_modal_attention(
            ego_v, latent_v, T, H, W, action_tokens, token_metadata=token_metadata
        )

        x = self._attention(q, k, v, attn_mask=attn_mask, block_mask=block_mask)
        x = x.transpose(1, 2).reshape(B, N, self.attn_dim)

        ego_out, latent_out = self._split_modal_tokens(
            x, T, H, W, action_tokens, token_metadata=token_metadata
        )
        latent_out = self.latent_expert.project_attention_output(latent_out)
        if action_tokens > 0:
            ego_out = self.ego_expert.project_attention_output(ego_out)
        return self._merge_modal_tokens(
            ego_out, latent_out, T, H, W, action_tokens, token_metadata=token_metadata
        )

    def _mlp_output(self, x, T, H, W, action_tokens, token_metadata=None):
        self._validate_ego_expert_usage(action_tokens, token_metadata=token_metadata)
        ego_tokens, latent_tokens = self._split_modal_tokens(
            x, T, H, W, action_tokens, token_metadata=token_metadata
        )
        latent_tokens = self.latent_expert.project_input(latent_tokens)
        latent_out = self.latent_expert.project_mlp_output(latent_tokens)
        ego_out = None
        if action_tokens > 0:
            ego_tokens = self.ego_expert.project_input(ego_tokens)
            ego_out = self.ego_expert.project_mlp_output(ego_tokens)
        return self._merge_modal_tokens(
            ego_out, latent_out, T, H, W, action_tokens, token_metadata=token_metadata
        )

    def forward(
        self,
        x,
        mask=None,
        attn_mask=None,
        block_mask=None,
        T=None,
        H=None,
        W=None,
        action_tokens=0,
        token_metadata=None,
    ):
        x = x + self.drop_path(
            self._attention_output(
                x,
                mask=mask,
                attn_mask=attn_mask,
                block_mask=block_mask,
                T=T,
                H=H,
                W=W,
                action_tokens=action_tokens,
                token_metadata=token_metadata,
            )
        )
        x = x + self.drop_path(
            self._mlp_output(
                x,
                T=T,
                H=H,
                W=W,
                action_tokens=action_tokens,
                token_metadata=token_metadata,
            )
        )
        return x
