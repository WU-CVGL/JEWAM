"""Optimizer groups and optional experiment logging."""
import importlib

import torch
from transformers import get_scheduler


def setup_optimizer_and_scheduler(model, cfg):
    trainer = cfg.trainer
    rates = trainer.learning_rate
    buckets = {"predictor": [], "encoder": [], "base": []}
    for name, param in model.named_parameters():
        if param.requires_grad:
            # Match the original substring rule, including encoder_embed.
            group = next((k for k in rates if k != "base" and k in name), "base")
            buckets[group].append(param)
    groups = [
        {"params": params, "lr": float(rates[name]), "name": name}
        for name, params in buckets.items() if params
    ]
    options = trainer.optimizer
    optimizer = torch.optim.AdamW(
        groups, lr=rates.base, betas=tuple(options.betas), eps=options.eps,
        weight_decay=options.weight_decay, fused=torch.cuda.is_available(),
    )
    scheduler = get_scheduler(
        name=trainer.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=trainer.num_warmup_steps,
        num_training_steps=trainer.max_train_steps,
        scheduler_specific_kwargs=dict(trainer.scheduler_specific_kwargs),
    )
    return optimizer, scheduler


def init_logging(cfg, is_main):
    name = cfg.get("logging_backend", "none")
    if name not in ("none", "wandb", "swanlab"):
        raise ValueError("logging_backend must be none, wandb or swanlab")
    if name == "none" or not is_main:
        return None
    backend = importlib.import_module(name)
    kwargs = {"name" if name == "wandb" else "experiment_name": cfg.run_id}
    backend.init(project=cfg.get(f"{name}_project", "JEWAM"), **kwargs)
    return backend
