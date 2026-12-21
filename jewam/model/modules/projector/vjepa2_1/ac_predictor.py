# Copyright 2026 starVLA community.
# Licensed under the MIT License.
#
# This module adapts the V-JEPA 2 action-conditioned predictor to V-JEPA 2.1
# hierarchical encoder features.

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def _attention(q, k, v, *, dropout_p, is_causal=False, attn_mask=None, block_mask=None):
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=dropout_p,
            is_causal=is_causal,
            attn_mask=attn_mask,
        )


def _rotate_queries_or_keys(x, pos):
    D = x.size(-1)
    assert (
        D % 2 == 0
    ), "Embedding dimension must be a multiple of 2 for block matrix rotation"
    compute_dtype = (
        torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
    )
    pos = pos.to(device=x.device, dtype=compute_dtype)

    omega = torch.arange(D // 2, dtype=compute_dtype, device=x.device)
    omega /= D / 2.0
    omega = 1.0 / 10000**omega
    freq = torch.einsum("..., f -> ... f", pos, omega)

    emb_sin = freq.sin()
    emb_cos = freq.cos()
    # Keep V-JEPA2-AC RoPE behavior checkpoint-compatible with the upstream implementation.
    emb_sin = emb_sin.squeeze(-1).repeat(1, 1, 1, 2)
    emb_cos = emb_cos.squeeze(-1).repeat(1, 1, 1, 2)
    emb_sin = emb_sin.to(dtype=x.dtype)
    emb_cos = emb_cos.to(dtype=x.dtype)

    y = x.unflatten(-1, (-1, 2))
    y1, y2 = y.unbind(dim=-1)
    y = torch.stack((-y2, y1), dim=-1)
    y = y.flatten(-2)
    return (x * emb_cos) + (y * emb_sin)


def _hierarchical_layers_for_depth(depth):
    all_layers_by_depth = {
        4: [0, 1, 2, 3],
        8: [1, 3, 5, 7],
        12: [2, 5, 8, 11],
        20: [4, 9, 14, 19],
        24: [4, 11, 17, 23],
        40: [9, 19, 29, 39],
    }
    if depth not in all_layers_by_depth:
        raise ValueError(
            f"Unsupported predictor depth `{depth}` for V-JEPA2.1 hierarchical features."
        )
    return all_layers_by_depth[depth]
