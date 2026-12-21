"""Strictly load a JEWAM checkpoint and optionally exercise one-pass inference."""
import argparse
import json
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from starVLA.model.framework import build_framework, prepare_config_for_from_pretrained


def observation(model, image_dir=None):
    count = model.wam_context_frames
    if image_dir:
        files = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if len(files) < count:
            raise ValueError(f"Expected at least {count} context images")
        images = [Image.open(path).convert("RGB") for path in files[:count]]
    else:
        images = [torch.zeros(3, *model.img_size) for _ in range(count)]
    commands = torch.zeros(count, model.driving_command_num_classes)
    commands[:, 1] = 1
    return {
        "image": images,
        "ego_pose": torch.tensor([[0., 0., 0., 0., 0., 0., 1.]] * count),
        "ego_velocity": torch.zeros(count, 2),
        "ego_acceleration": torch.zeros(count, 2),
        "driving_command": commands,
    }


def verify(args):
    cfg = prepare_config_for_from_pretrained(OmegaConf.load(args.config), args.checkpoint)
    OmegaConf.update(cfg, "framework.wam.predict_future_latents_at_inference", args.predict_future)
    model = build_framework(cfg)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    expected = model.state_dict()
    common = expected.keys() & state.keys()
    mismatched = sorted(k for k in common if expected[k].shape != state[k].shape)
    report = {
        "matched": len(common) - len(mismatched),
        "missing": sorted(expected.keys() - state.keys()),
        "unexpected": sorted(state.keys() - expected.keys()),
        "shape_mismatch": mismatched,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "command_classes": model.driving_command_num_classes,
    }
    print(json.dumps(report), flush=True)
    # The training loader can expand command rows. A release check requires an exact fit.
    if mismatched:
        raise ValueError(f"Incompatible tensor shapes for {mismatched}")
    model.load_state_dict(state, strict=True)
    del state, expected
    if args.check_state_dict_only:
        return report
    model.eval().to(args.device)
    batch = [observation(model, args.image_dir)] * args.batch_size
    with torch.inference_mode(), torch.autocast(
        device_type=args.device, dtype=torch.bfloat16, enabled=args.dtype == "bfloat16"
    ):
        result = model.sample_action_direct(model.encode_context_once(batch))
    actions = result["actions"]
    if actions.shape != (args.batch_size, 8, 3) or not torch.isfinite(actions).all():
        raise RuntimeError(f"Invalid actions with shape {tuple(actions.shape)}")
    future = result["pred_future_latents"]
    if (future is not None) != args.predict_future or (future is not None and not torch.isfinite(future).all()):
        raise RuntimeError("Invalid future latent output")
    report.update(actions=list(actions.shape), finite=True, predict_future=args.predict_future)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="float32")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--predict-future", action="store_true")
    parser.add_argument("--check-state-dict-only", action="store_true")
    parser.add_argument("--image-dir", type=Path)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    report = verify(args)
    if not args.check_state_dict_only:
        print(json.dumps(report))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
