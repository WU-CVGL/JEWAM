<div align="center">

# JEWAM: Learning to Drive from the Future, Planning Trajectories in One Forward Pass

<p>Chengrui Dong<sup>1,2,3,&#42;</sup>, Qi Xu<sup>2,&#42;</sup>, Peidong Liu<sup>2</sup></p>

<p><sup>1</sup>Zhejiang University, <sup>2</sup>Westlake University, <sup>3</sup>Afari Intelligent Drive<br>
<sub><sup>&#42;</sup>Equal contribution.</sub></p>

[![Project page](https://img.shields.io/badge/project%20page-JEWAM-blue)](https://forgetable233.github.io/JEWAM/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.45006-b31b1b)](https://arxiv.org/abs/2612.45006)
[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-red)](https://forgetable233.github.io/JEWAM/)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-yellow)](https://huggingface.co/RestartZero/JEWAM)
[![ModelScope Model](https://img.shields.io/badge/ModelScope-Model-624AFF)](https://modelscope.cn/models/ReZero0/JEWAM)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

</div>

![JEWAM Teaser](assets/teaser.png)

## Environment Setup (`uv`)

Requires Python 3.10+ and a matching PyTorch / torchvision build. Run all commands from the repository root.

```bash
uv venv --python 3.10
source .venv/bin/activate

# Core dependencies
uv pip install -r requirements.txt

# Or editable install with optional extras (NAVSIM requires Git for nuPlan devkit)
uv pip install -e '.[train,navsim,test]'
```

Verify the environment:

```bash
python -m pytest -v tests/
```

For Bench2Drive closed-loop evaluation, install the official [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive) leaderboard, scenario runner, CARLA 0.9.15, matching Python API, and OpenCV. Point `B2D_PYTHON_BIN` at the simulator client Python and `PYTHON_BIN` at the inference server Python.

## Data Preparation

### Pretrained backbone

Download the original V-JEPA 2.1 ViT-G/16 checkpoint `vjepa2_1_vitg_384.pt` and save it at `data/ckpts/vjepa2_1_vitg_384.pt`. [V-JEPA 2.1 pretrained models](https://github.com/facebookresearch/vjepa2#pretrained-models)

### NAVSIM

Download the official 2 Hz scene logs and sensor blobs (`navtrain` for training, `test` for PDMS/EPDMS, and `navhard_two_stage` for NavHard) together with the NuPlan maps. Point `OPENSCENE_DATA_ROOT` at `data/datasets/openscene` and `NUPLAN_MAPS_ROOT` at `data/maps` (defaults). [NAVSIM download guide](https://github.com/autonomousvision/navsim/blob/main/docs/install.md) · [NuPlan dataset setup](https://github.com/motional/nuplan-devkit/blob/master/docs/dataset_setup.md)

#### Downloaded layout

```text
data/
├── maps/                                 # NUPLAN_MAPS_ROOT
│   ├── nuplan-maps-v1.0.json
│   └── <map-location>/<version>/map.gpkg
└── datasets/openscene/                   # OPENSCENE_DATA_ROOT
    ├── meta_datas/
    │   ├── trainval/<log>.pkl
    │   └── test/<log>.pkl
    ├── sensor_blobs/
    │   ├── trainval/<log>/CAM_F0/<frame>.jpg
    │   └── test/<log>/CAM_F0/<frame>.jpg
    └── navhard_two_stage/
        ├── sensor_blobs/<log>/CAM_F0/<frame>.jpg
        └── synthetic_scene_pickles/<scene-token>.pkl
```

If your unpacked NAVSIM logs live under `navsim_logs/{trainval,test}/` instead of `meta_datas/{trainval,test}/`, pass `METADATA_ROOT=data/datasets/openscene/navsim_logs/trainval` to `scripts/prepare_navsim.sh` and `navsim_log_path=data/datasets/openscene/navsim_logs/test` to the NAVSIM evaluation scripts.

#### Preprocess 2 Hz `navtrain` windows

JEWAM exports each official 2 Hz `navtrain` window (4 history + 10 future `CAM_F0` frames, filtered by `navtrain.yaml`) into a standalone sample directory with hard-linked images (falling back to copy if linking fails) and per-frame pose JSON files. Training samples 12 frames from each 14-frame window.

```bash
scripts/prepare_navsim.sh
```

#### Processed layout

```text
data/datasets/vjepa_processed/
└── samples/navsim/
    └── <sample>/
        ├── metadata.json
        ├── view/
        │   └── frame_000000.jpg ...      # 14 CAM_F0 frames
        └── pose/
            └── frame_000000.json ...     # 14 per-frame ego pose & state records
```

Evaluation builds metric caches automatically under `outputs/navsim_exp/` when missing (`CACHE_ONLY=1` caches without scoring). [NAVSIM metric caching guide](https://github.com/autonomousvision/navsim/blob/main/docs/cache.md)

### Bench2Drive

Download the official 1,000 Base clips from [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive) and unpack them under `data/datasets/bench2drive/v1/`.

#### Downloaded layout

```text
data/datasets/bench2drive/v1/
└── <clip>/
    ├── anno/<frame>.json.gz
    └── camera/rgb_front/<frame>.jpg
```

#### Preprocess 12-frame 2 Hz windows

The exporter strides 10 Hz clips by 5 frames into 12-frame 2 Hz windows, converts CARLA left-handed ego poses to right-handed coordinates (`inverse(F @ ego_vehicle.world2ego @ F)`, `F = diag(1, -1, 1, 1)`), maps `command_near` to the 7-class driving command schema, holds out 50 validation clips using `tools/bench2drive/bench2drive_base_train_val_split.json`, and verifies the exported output.

```bash
scripts/prepare_b2d.sh
```

#### Processed layout

```text
data/datasets/bench2drive_vjepa_12f_command7/
└── samples/
    ├── bench2drive_train/
    │   └── <clip>__<frame>/
    │       ├── metadata.json
    │       ├── view/frame_000000.jpg ... # 12 rgb_front frames (linked to source)
    │       └── pose/frame_000000.json ...
    └── bench2drive_val/
        └── <clip>__<frame>/...
```

## Training

Distributed training presets default to 8 BF16-capable GPUs. Override `NUM_PROCESSES`, `ACCELERATE_BIN`, `CONFIG_YAML`, or `LOGGING_BACKEND` (`none` | `wandb` | `swanlab`) as needed.

```bash
# Optional: build navtest metric cache for periodic validation during NAVSIM training
CACHE_ONLY=1 scripts/eval_navsim_v2.sh

# Train NAVSIM (ZeRO-3, 20,000 steps; pass datasets.val_data=null to disable validation)
scripts/train_navsim.sh

# Fine-tune Bench2Drive from a NAVSIM checkpoint (ZeRO-2, 3,000 steps, 4->7 command expansion)
PRETRAINED_CKPT=outputs/jewam_navsim_1b/checkpoints/steps_20000_pytorch_model.pt \
  scripts/train_b2d.sh
```

Runs write `config.full.yaml`, periodic weights under `checkpoints/`, and `final_model/pytorch_model.pt` under `outputs/<run_id>/`.

## Evaluation

Download the released checkpoints from [Hugging Face (`RestartZero/JEWAM`)](https://huggingface.co/RestartZero/JEWAM) or [ModelScope (`ReZero0/JEWAM`)](https://modelscope.cn/models/ReZero0/JEWAM) into `ckpts/` (expected paths: `ckpts/navsim/steps_20000_pytorch_model.pt` and `ckpts/b2d/final_model/pytorch_model.pt`).

**Hugging Face**

```bash
hf download RestartZero/JEWAM \
  navsim/steps_20000_pytorch_model.pt \
  navsim/config.yaml \
  b2d/final_model/pytorch_model.pt \
  b2d/config.yaml \
  --local-dir ckpts
```

**ModelScope**

```bash
modelscope download --model ReZero0/JEWAM --local_dir ckpts \
  navsim/steps_20000_pytorch_model.pt \
  navsim/config.yaml \
  b2d/final_model/pytorch_model.pt \
  b2d/config.yaml
```

```bash
# Checkpoint load and single-pass inference check
python tools/verify_checkpoint.py \
  --config configs/eval/jewam_navsim_inference.yaml \
  --checkpoint ckpts/navsim/steps_20000_pytorch_model.pt \
  --device cuda --dtype bfloat16

python tools/verify_checkpoint.py \
  --config configs/eval/jewam_b2d_inference.yaml \
  --checkpoint ckpts/b2d/final_model/pytorch_model.pt \
  --device cuda --dtype bfloat16

# NAVSIM v1 (navtest PDMS)
scripts/eval_navsim_v1.sh

# NAVSIM v2 (navtest EPDMS)
scripts/eval_navsim_v2.sh

# NAVSIM v2 NavHard (navhard_two_stage EPDMS)
scripts/eval_navsim_navhard.sh

# Bench2Drive closed-loop (220 routes)
B2D_ROOT=Bench2Drive CARLA_ROOT=CARLA_0.9.15 scripts/eval_b2d_closed_loop.sh
```

## Acknowledgements

This codebase is built on [StarVLA](https://github.com/starVLA/starVLA). See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream notices.

```bibtex
@software{starvla2026,
  title   = {StarVLA: A Lego-like Codebase for Vision-Language-Action Model Developing},
  author  = {{starVLA Community}},
  year    = {2026},
  version = {1.2.0},
  doi     = {10.5281/zenodo.18264214},
  url     = {https://github.com/starVLA/starVLA}
}
```

## Citation

```bibtex
@inproceedings{dong2027jewam,
  title     = {Learning to Drive from the Future, Planning Trajectories in One Forward Pass},
  author    = {Dong, Chengrui and Xu, Qi and Liu, Peidong},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
