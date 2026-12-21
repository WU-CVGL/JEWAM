"""Framework entry points shared by training, verification, and both agents."""
from pathlib import Path

import torch

from starVLA.model.tools import FRAMEWORK_REGISTRY
from .share_tools import apply_config_compat, read_mode_config


def get_framework_class(cfg):
    from .WM4A import vjepa_wam  # register the checkpoint-compatible class

    return FRAMEWORK_REGISTRY[apply_config_compat(cfg).framework.name]


def prepare_config_for_from_pretrained(cfg, pretrained_checkpoint):
    cfg = apply_config_compat(cfg)
    return get_framework_class(cfg)._prepare_config_for_from_pretrained(
        cfg, Path(pretrained_checkpoint)
    )


def build_framework(cfg):
    return get_framework_class(cfg)(cfg)


class baseframework(torch.nn.Module):
    @classmethod
    def from_pretrained(cls, pretrained_checkpoint, config=None):
        from .WM4A.VJEPA_AC import _load_torch_checkpoint

        stats = {}
        if config is None:
            config, stats = read_mode_config(pretrained_checkpoint)
        cfg = prepare_config_for_from_pretrained(config, pretrained_checkpoint)
        model = build_framework(cfg)
        model.load_state_dict(_load_torch_checkpoint(pretrained_checkpoint), strict=True)
        model.norm_stats = stats
        return model
