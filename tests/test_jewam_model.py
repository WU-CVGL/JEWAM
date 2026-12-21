from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from starVLA.model.framework import VJEPA_WAM, build_framework, prepare_config_for_from_pretrained
from starVLA.model.modules.world_model.vjepa2_1 import vision_transformer as vit
from tools.verify_checkpoint import verify

ROOT = Path(__file__).resolve().parents[1]


def tiny_config(classes=4):
    name = "navsim" if classes == 4 else "b2d"
    cfg = OmegaConf.load(ROOT / f"configs/eval/jewam_{name}_inference.yaml")
    cfg.framework.vjepa2_1.update(
        img_size=[32, 32], predictor_depth=4, predictor_embed_dim=32,
        latent_expert_dim=32, ego_expert_dim=32, predictor_num_heads=2,
    )
    return cfg


@pytest.fixture(autouse=True)
def small_encoder(monkeypatch):
    def tiny(**kwargs):
        return vit.VisionTransformer(embed_dim=32, depth=12, num_heads=2, mlp_ratio=2,
                                     qkv_bias=True, **kwargs)

    monkeypatch.setattr(vit, "vit_giant_xformers", tiny)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def example(classes):
    return {
        "image": list(torch.rand(12, 3, 32, 32)),
        "ego_pose": torch.tensor([[0., 0., 0., 0., 0., 0., 1.]] * 12),
        "ego_pose_matrix": torch.eye(4).repeat(12, 1, 1),
        "ego_velocity": torch.randn(12, 2),
        "ego_acceleration": torch.randn(12, 2),
        "driving_command": torch.eye(classes)[torch.arange(12) % classes],
    }


@pytest.mark.parametrize("classes", [4, 7])
def test_joint_loss_backward_and_inference(classes):
    model = build_framework(tiny_config(classes))
    batch = [example(classes), example(classes)]
    out = model(batch)
    for key in ("action_loss", "future_latent_loss", "action_l1_loss"):
        assert torch.isfinite(out[key])
    out["action_loss"].backward()
    for param in (model.predictor.future_action_queries, model.predictor.future_latent_slots,
                  model.encoder.patch_embed.proj.weight, model.predictor.driving_command_embedding.weight):
        assert param.grad is not None and torch.isfinite(param.grad).all()
    assert not any(p.requires_grad for p in model.teacher_encoder.parameters())
    with torch.no_grad():
        student = next(model.encoder.parameters())
        teacher = next(model.teacher_encoder.parameters())
        student.add_(1)
        expected = teacher.lerp(student, 1 - model.ema_momentum)
        model.update_ema_teacher()
        torch.testing.assert_close(teacher, expected)
    model.eval()
    with torch.inference_mode():
        cache = model.encode_context_once(batch)
        direct = model.sample_action_direct(cache)
        assert direct["pred_future_latents"] is None
        model.predict_future_latents_at_inference = True
        joint = model.sample_action_direct(cache)
        assert joint["pred_future_latents"].shape == (2, 4, 4, 128)
        for result in (direct, joint):
            assert result["actions"].shape == (2, 8, 3)
            assert torch.isfinite(result["actions"]).all()
        torch.testing.assert_close(direct["actions"], joint["actions"], atol=2e-5, rtol=1e-5)
        history = model.history_rollout_eval(batch)
        torch.testing.assert_close(history["predicted_navsim_poses"], joint["actions"])


def test_mask_polarity():
    model = build_framework(tiny_config())
    mask = model.predictor._build_predictor_attention_mask(5, [(2, 3), (4, 5)], [(3, 4)], "cpu")
    ids = torch.tensor([0, 0, 1, 2, 1])
    assert torch.equal(mask, ids[:, None] >= ids[None, :])
    block = model.encoder._get_chunk_block_mask(8, 4, "cpu")
    indices = torch.arange(8)
    actual = block.mask_mod(None, None, indices[:, None], indices[None, :])
    assert torch.equal(actual, indices[:, None] // 4 >= indices[None, :] // 4)


@pytest.mark.parametrize("section,key,value", [
    ("vjepa2_1", "encoder_causal_mask_type", "none"),
    ("vjepa2_1", "encoder_causal_mask_type", "prefix" + "-frame"),
    ("vjepa2_1", "predictor_type", "invalid"),
    ("vjepa2_1", "latent_chunk_size", 2),
    ("vjepa2_1", "rollout_loss_enabled", True),
    ("vjepa2_1", "driving_command_num_classes", 5),
    ("wam", "context_loss_weight", 0.1),
    ("wam", "predictor_mask", None),
    ("wam", "predictor_mask", "none"),
    ("wam", "predictor_mask", "iso" + "lated"),
    ("wam", "predictor_mask", "asymmetric" + "-frame-causal"),
    ("wam", "predictor_mask", "asymmetric" + "-latent-frame-causal"),
])
def test_reject_unsupported(section, key, value):
    cfg = tiny_config()
    cfg.framework[section][key] = value
    with pytest.raises(ValueError, match=key):
        build_framework(cfg)


def test_command_expansion():
    state = build_framework(tiny_config()).state_dict()
    model = build_framework(tiny_config(7))
    model.load_state_dict(state, strict=True)
    key = "predictor.driving_command_embedding.weight"
    assert state[key].shape == (4, 32)
    assert torch.equal(model.state_dict()[key], state[key][[0, 1, 2, 3, 0, 2, 1]])
    del state["predictor.future_action_queries"]
    with pytest.raises(RuntimeError):
        model.load_state_dict(state, strict=True)


@pytest.mark.parametrize("classes", [4, 7])
def test_strict_restore_and_checker(tmp_path, classes):
    cfg = tiny_config(classes)
    state = build_framework(cfg).state_dict()
    ckpt = tmp_path / "weights.pt"
    torch.save(state, ckpt)
    enc = cfg.framework.vjepa2_1
    enc.pretrained = True
    enc.checkpoint = enc.encoder_checkpoint = enc.predictor_checkpoint = "missing.pt"
    path = tmp_path / "config.full.yaml"
    OmegaConf.save(cfg, path)
    prepared = prepare_config_for_from_pretrained(OmegaConf.load(path), ckpt)
    enc = prepared.framework.vjepa2_1
    assert not enc.pretrained
    assert enc.checkpoint is enc.encoder_checkpoint is enc.predictor_checkpoint is None
    restored = VJEPA_WAM.from_pretrained(ckpt)
    assert all(torch.equal(state[k], v) for k, v in restored.state_dict().items())
    report = verify(SimpleNamespace(config=path, checkpoint=ckpt, device="cpu", dtype="float32",
                                    batch_size=1, predict_future=classes == 7, image_dir=None,
                                    check_state_dict_only=False))
    assert report["matched"] == len(state) and report["actions"] == [1, 8, 3]
