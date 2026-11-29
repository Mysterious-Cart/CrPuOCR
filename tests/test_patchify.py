import torch

from crpuc.model.patchify import (
    PatchTokenizer,
    choose_downsample_factor,
    token_grid,
    tokens_per_sample,
)


def test_token_grid_rounds_up():
    assert token_grid(48, 100, 8) == (6, 13)
    assert token_grid(45, 96, 8) == (6, 12)  # 45/8 -> ceil 6


def test_width_only_merge_never_touches_height():
    """Khmer information axis (height) must keep every token row at every factor."""
    for factor in (1, 2, 4, 8):
        h, w = token_grid(48, 100, 8)  # (6, 13)
        n = tokens_per_sample(48, 100, 8, factor)
        assert n == h * -(-w // factor)


def test_downsample_factor_picks_one_when_small():
    # 6 rows * 13 cols = 78 tokens, well under 1024
    assert choose_downsample_factor(48, 100, 8, 1024) == 1.0


def test_downsample_factor_scales_with_length():
    h = 8 * 6  # 6 token rows -> 6*170 = 1020 fits at factor 1
    assert choose_downsample_factor(h, 8 * 170, 8, 1024) == 1.0
    # double the length -> needs factor 2
    assert choose_downsample_factor(h, 8 * 340, 8, 1024) == 2.0
    # 4x -> factor 4
    assert choose_downsample_factor(h, 8 * 680, 8, 1024) == 4.0


def test_downsample_factor_caps_at_eight():
    assert choose_downsample_factor(8 * 64, 8 * 100_000, 8, 1024) == 8.0


def test_patch_tokenizer_explicit_factor_shapes():
    tok = PatchTokenizer(in_channels=1, d_model=32, patch_size=8, max_tokens=10**6, max_factor=8)
    x = torch.randn(2, 1, 32, 64)  # grid (4, 8)
    assert tok(x, factor=1).shape == (2, 4 * 8, 32)
    assert tok(x, factor=2).shape == (2, 4 * 4, 32)
    assert tok(x, factor=4).shape == (2, 4 * 2, 32)
    assert tok(x, factor=8).shape == (2, 4 * 1, 32)


def test_patch_tokenizer_truncates_to_budget():
    tok = PatchTokenizer(in_channels=1, d_model=16, patch_size=8, max_tokens=32, max_factor=8)
    x = torch.randn(1, 1, 80, 400)  # huge
    toks = tok.adaptive_forward(x)
    assert toks[0].shape[0] <= 32


def test_merge_stage_init_is_box_filter():
    tok = PatchTokenizer(in_channels=1, d_model=4, patch_size=8, max_tokens=10**6, max_factor=2)
    conv = tok.merge_stages[0][0]
    # each channel is a 2-pixel average -> sum of weights per channel == 1
    sums = conv.weight.sum(dim=(2, 3)).diagonal()
    assert torch.allclose(sums, torch.ones_like(sums))


def test_no_batchnorm_in_merge_stages():
    """Ragged/variable batches must not use BatchNorm."""
    import torch.nn as nn

    tok = PatchTokenizer(in_channels=1, d_model=8, patch_size=8, max_tokens=10**6, max_factor=8)
    for stage in tok.merge_stages:
        for m in stage.modules():
            assert not isinstance(m, nn.BatchNorm2d)
