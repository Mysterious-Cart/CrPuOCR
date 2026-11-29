import torch

from crpuc.config import load_config
from crpuc.model.model import CrPuOCR


def test_config_loads_and_maps_model():
    cfg = load_config()
    assert cfg.model.d_model == 384
    assert cfg.model.nhead == 8
    assert cfg.model.num_encoder_layers == 6
    assert cfg.model.num_decoder_layers == 2
    assert cfg.model.vocab_size == 2101
    assert cfg.model.patch_size == 8
    # 2048 + factors to x16: measured on 300 real_test lines, 1024/x8 truncated
    # 35% of native-resolution crops (they are ~28 token rows tall, not 6).
    assert cfg.model.max_tokens_per_line == 2048
    # max_factor comes from the largest configured downsample factor
    assert cfg.model.max_factor == 16


def test_config_special_ids_match_netra():
    cfg = load_config()
    assert cfg.model.pad_id == 0
    assert cfg.model.unk_id == 1
    assert cfg.model.sos_id == 2
    assert cfg.model.eos_id == 3


def test_model_builds_from_config():
    cfg = load_config()
    model = CrPuOCR(cfg.model)
    total = sum(p.numel() for p in model.parameters())
    # ~17M weight class, same order as the old 19.2M model
    assert 5_000_000 < total < 40_000_000, f"unexpected param count {total:,}"


def test_config_drives_forward_pass():
    cfg = load_config()
    cfg.model.num_encoder_layers = 1  # keep the smoke test fast
    model = CrPuOCR(cfg.model)
    model.eval()
    with torch.no_grad():
        images = [torch.randn(1, 48, 200), torch.randn(1, 64, 320)]
        labels = torch.randint(4, cfg.model.vocab_size, (2, 8))
        logits = model(images, labels, torch.tensor([8, 8]))
    assert logits.shape[0] == 2
    assert logits.shape[2] == cfg.model.vocab_size
