"""Loopback inference bridge for the official Bench2Drive CARLA client."""

import argparse
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
from PIL import Image


def load_model(checkpoint, device, config=None):
    import torch
    from omegaconf import OmegaConf
    from starVLA.model.framework import build_framework, prepare_config_for_from_pretrained
    from starVLA.model.framework.share_tools import read_mode_config

    ckpt = Path(checkpoint)
    cfg = OmegaConf.load(config) if config else read_mode_config(ckpt)[0]
    cfg = prepare_config_for_from_pretrained(cfg, ckpt)
    if cfg.framework.vjepa2_1.driving_command_num_classes != 7:
        raise ValueError("Bench2Drive requires seven command classes")
    if (cfg.framework.wam.context_frames, cfg.framework.wam.future_frames) != (4, 8):
        raise ValueError("Expected four history frames and eight future steps")
    cfg.framework.wam.predict_future_latents_at_inference = False
    device = torch.device(f"cuda:{device}" if str(device).isdigit() else device)
    if device.type == "cuda":
        torch.cuda.set_device(device.index or 0)
    model = build_framework(cfg)
    state = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def make_handler(model):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/health":
                self.send_error(404)
                return
            self._reply(200, {"ready": True, "command_classes": model.driving_command_num_classes})

        def do_POST(self):
            if self.path != "/infer":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 12_000_000:
                    raise ValueError("invalid request size")
                request = json.loads(self.rfile.read(size))
                if len(request["images"]) != 4:
                    raise ValueError("expected four images")
                images = [
                    Image.open(io.BytesIO(base64.b64decode(blob))).convert("RGB")
                    for blob in request["images"]
                ]
                example = {
                    "image": images,
                    "ego_pose": np.asarray(
                        request["ego_pose"], dtype=np.float32
                    ),
                    "ego_velocity": np.asarray(
                        request["ego_velocity"], dtype=np.float32
                    ),
                    "ego_acceleration": np.asarray(
                        request["ego_acceleration"], dtype=np.float32
                    ),
                    "driving_command": np.asarray(
                        request["driving_command"], dtype=np.float32
                    ),
                }
                shapes = [(4, 7), (4, 2), (4, 2), (4, model.driving_command_num_classes)]
                arrays = [
                    example[k]
                    for k in (
                        "ego_pose",
                        "ego_velocity",
                        "ego_acceleration",
                        "driving_command",
                    )
                ]
                if [tuple(a.shape) for a in arrays] != shapes or not all(
                    np.isfinite(np.asarray(a)).all() for a in arrays
                ):
                    raise ValueError("invalid observation")
                cache = model.encode_context_once([example])
                actions = model.sample_action_direct(cache)["actions"]
                if hasattr(actions, "detach"):
                    actions = actions.detach().float().cpu().numpy()
                trajectory = np.asarray(actions)
                if trajectory.shape != (1, 8, 3) or not np.isfinite(trajectory).all():
                    raise ValueError(f"invalid trajectory {trajectory.shape}")
                self._reply(200, {"trajectory": trajectory[0].tolist()})
            except (KeyError, ValueError, TypeError, OSError) as exc:
                self._reply(400, {"error": str(exc)})

        def _reply(self, code, obj):
            body = json.dumps(obj, separators=(",", ":")).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", help="Explicit checkpoint configuration YAML")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(4)
    model = load_model(args.checkpoint, args.device, args.config)
    # HTTPServer handles requests synchronously on this inference thread.
    with HTTPServer(("127.0.0.1", args.port), make_handler(model)) as server:
        print(f"READY 127.0.0.1:{args.port} device={args.device}", flush=True)
        with torch.inference_mode(), torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=next(model.parameters()).is_cuda
        ):
            server.serve_forever()


if __name__ == "__main__":
    main()
