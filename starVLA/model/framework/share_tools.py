"""Configuration utilities for training and standalone checkpoint restores."""
import json
from dataclasses import asdict
from pathlib import Path

from omegaconf import OmegaConf


def apply_config_compat(cfg, *, strict=False):
    if isinstance(cfg, dict):
        cfg = OmegaConf.create(cfg)
    if cfg.framework.get("name") != "VJEPA_WAM":
        raise ValueError("Expected framework.name=VJEPA_WAM")
    return cfg


def merge_framework_config(default_config_cls, cfg):
    if cfg is None or isinstance(cfg, dict):
        cfg = OmegaConf.create(cfg or {})
    cfg.framework = OmegaConf.merge(asdict(default_config_cls()), cfg.get("framework", {}))
    return cfg


def read_mode_config(pretrained_checkpoint):
    path = Path(pretrained_checkpoint)
    if not path.is_file():
        raise FileNotFoundError(path)
    for folder in (path.parent, path.parent.parent):
        for name in ("config.full.yaml", "config.yaml"):
            if (folder / name).is_file():
                cfg = apply_config_compat(OmegaConf.load(folder / name))
                stats = folder / "dataset_statistics.json"
                return OmegaConf.to_container(cfg), json.loads(stats.read_text()) if stats.exists() else {}
    raise FileNotFoundError(f"Missing config.full.yaml or config.yaml near {path}")
