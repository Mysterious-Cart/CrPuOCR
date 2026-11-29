import torch

from crpuc.model.model import CrPuOCR, CrPuOCRConfig


def _small_config() -> CrPuOCRConfig:
    return CrPuOCRConfig(
        vocab_size=50,
        d_model=32,
        nhead=4,
        num_encoder_layers=2,
        num_decoder_layers=1,
        dim_feedforward=64,
        decoder_dim_feedforward=64,
        dropout=0.0,
        patch_size=8,
        max_tokens_per_line=64,
        max_factor=4,
        max_decode_len=32,
        pos_max_h=16,
        pos_max_w=64,
    )


def test_forward_ragged_batch_shapes():
    torch.manual_seed(0)
    model = CrPuOCR(_small_config())
    model.eval()

    images = [
        torch.randn(1, 40, 200),
        torch.randn(1, 64, 320),
        torch.randn(1, 24, 96),
    ]
    labels = torch.randint(4, 50, (3, 12))
    lengths = torch.tensor([12, 9, 12])

    logits = model(images, labels, lengths)
    assert logits.shape == (3, 11, 50)
    assert torch.isfinite(logits).all()


def test_encode_batch_mask_is_correct():
    torch.manual_seed(0)
    model = CrPuOCR(_small_config())
    model.eval()
    # 40x200 and a genuinely shorter 24x64: the second line must be the one padded.
    # (It used to be 24x96, which only looked shorter because the width-merge stage
    # was padding height as well and inflating the first line's token count.)
    images = [torch.randn(1, 40, 200), torch.randn(1, 24, 64)]
    memory, mask = model.encode_batch(images)

    assert memory.shape[0] == 2
    assert memory.shape[1] == mask.shape[1]
    assert mask.dtype == torch.bool
    # second (shorter) line must have padding marked True
    assert mask[1].any()
    # no padding in the longest
    assert not mask[0].any()


def test_adaptive_factor_respected():
    torch.manual_seed(0)
    cfg = _small_config()
    cfg.max_tokens_per_line = 32
    model = CrPuOCR(cfg)
    model.eval()
    wide = torch.randn(1, 80, 800)  # grid (10,100)=1000 tokens -> must downsample
    tokens = model.encode_image(wide)
    assert tokens.shape[0] <= 32


def test_position_alignment_matches_token_count():
    """Regression: pos field must align with the patch-token count for every factor."""
    torch.manual_seed(0)
    cfg = _small_config()
    cfg.max_tokens_per_line = 10**6  # force factor 1
    model = CrPuOCR(cfg)
    model.eval()
    for (h, w) in [(40, 200), (24, 96), (48, 104), (33, 177), (17, 409)]:
        img = torch.randn(1, h, w)
        tokens = model.encode_image(img, factor=1)
        from crpuc.model.patchify import token_grid

        h_tok, w_tok = token_grid(h, w, cfg.patch_size)
        assert tokens.shape[0] == h_tok * w_tok, f"{h}x{w}"


def test_gradient_flows():
    torch.manual_seed(0)
    model = CrPuOCR(_small_config())
    model.train()
    images = [torch.randn(1, 40, 200), torch.randn(1, 24, 96)]
    labels = torch.randint(4, 50, (2, 10))
    lengths = torch.tensor([10, 10])
    logits = model(images, labels, lengths)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 50), labels[:, 1:].reshape(-1)
    )
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert any(g.abs().sum() > 0 for g in grads)


def test_greedy_decode_runs():
    torch.manual_seed(0)
    model = CrPuOCR(_small_config())
    model.eval()
    img = torch.randn(1, 40, 200)
    ids = model.greedy_decode(img, max_len=8)
    assert isinstance(ids, list)
    assert len(ids) <= 8


def test_default_config_is_the_single_width_model():
    """enc_d_model=0/enc_layers=0 must reproduce 16,849,333 params and no adapter."""
    model = CrPuOCR(CrPuOCRConfig())
    assert sum(p.numel() for p in model.parameters()) == 16_849_333
    assert model.mem_proj is None
    assert model.enc_dim == model.config.d_model == 384
    assert model.enc_layers == model.config.num_encoder_layers == 6
    assert not any(k.startswith("mem_proj") for k in model.state_dict())


def test_wide_encoder_feeds_decoder_through_adapter():
    """Wider encoder + Linear adapter: memory is decoder width, forward still works."""
    torch.manual_seed(0)
    base = _small_config()
    cfg = CrPuOCRConfig(
        **{
            **base.__dict__,
            "enc_d_model": 64,
            "enc_layers": 1,
        }
    )
    model = CrPuOCR(cfg)
    model.eval()

    assert model.enc_dim == 64 and model.enc_layers == 1
    assert isinstance(model.mem_proj, torch.nn.Linear)
    assert model.mem_proj.in_features == 64 and model.mem_proj.out_features == base.d_model
    # the pixel path (patchify + pos + encoder) is the wide one
    assert model.encoder.d_model == 64
    assert model.pos.d_model == 64

    images = [torch.randn(1, 40, 200), torch.randn(1, 24, 96)]
    tokens = model.encode_image(images[0])
    assert tokens.shape[-1] == 64  # encoder width, pre-adapter

    memory, mask = model.encode_batch(images)
    assert memory.shape[-1] == base.d_model  # decoder width, post-adapter
    assert memory.shape[1] == mask.shape[1]

    labels = torch.randint(4, 50, (2, 10))
    lengths = torch.tensor([10, 10])
    logits = model(images, labels, lengths)
    assert logits.shape == (2, 9, 50)
    assert torch.isfinite(logits).all()

    # the adapter actually trains (it is not frozen by construction)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 50), labels[:, 1:].reshape(-1))
    loss.backward()
    assert model.mem_proj.weight.grad is not None
    assert model.mem_proj.weight.grad.abs().sum() > 0
