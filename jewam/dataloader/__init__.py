"""Dataset selection for JEWAM training and optional NAVSIM validation."""
from torch.utils.data import DataLoader

from .vjepa_datasets import collate_fn, get_vjepa_dataset


def build_dataloader(data_cfg, output_dir=None):
    if data_cfg.dataset_py == "vjepa_datasets":
        dataset = get_vjepa_dataset(data_cfg=data_cfg)
    elif data_cfg.dataset_py == "navsim_vjepa_eval_dataset":
        from .navsim_vjepa_eval_dataset import get_navsim_vjepa_eval_dataset

        dataset = get_navsim_vjepa_eval_dataset(data_cfg, output_dir)
    else:
        raise ValueError(f"Unknown dataset {data_cfg.dataset_py!r}")
    return DataLoader(
        dataset,
        batch_size=data_cfg.per_device_batch_size,
        collate_fn=collate_fn,
        num_workers=data_cfg.get("num_workers", 0),
        pin_memory=data_cfg.get("pin_memory", False),
    )
