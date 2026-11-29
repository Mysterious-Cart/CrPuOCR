"""Patchification with adaptive *width-only* learned downsampling.

The line crop arrives at native resolution. We patchify with an 8x8 conv, then —
if the line is long — merge tokens along the **width axis only**.

Why width-only (informed by the resolution/OCR literature and Khmer typography):
    Khmer information is vertical. A line spans superscript vowel signs, the base
    consonant, and coeng subscripts stacked below it -- roughly 2.5-3x x-height.
    Horizontal subsampling costs far less than vertical subsampling, so we never
    touch height unless forced.

Why a learned strided conv instead of resizing:
    Bilinear resampling can only report values on its sampling grid. A thin
    handwriting stroke or a small coeng subscript that falls between grid points is
    simply lost. A strided convolution has learnable filters and can aggregate
    neighbouring evidence. We additionally initialise each stage as a box filter
    (0.5/0.5 average) so an untrained downsample preserves signal instead of
    scrambling it.

Token budget rule (deterministic at inference):
    h = ceil(H / patch), w = ceil(W / patch)
    pick smallest factor f in {1, 2, 4, 8} with h * ceil(w / f) <= max_tokens
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def token_grid(height: int, width: int, patch_size: int = 8) -> tuple[int, int]:
    """Token grid (h_tokens, w_tokens) after patching, before downsampling.

    The image is right/bottom padded to a multiple of ``patch_size`` before the
    patch convolution, so ceil() is the true count and no edge pixels are dropped.
    """
    return math.ceil(height / patch_size), math.ceil(width / patch_size)


def pad_to_multiple(x: torch.Tensor, multiple: int) -> torch.Tensor:
    """Right/bottom pad an (N, C, H, W) tensor so H and W are multiples of ``multiple``.

    Padding is zeros, i.e. the neutral midpoint after [-1, 1] normalization.
    """
    if multiple <= 1:
        return x
    h, w = x.shape[-2], x.shape[-1]
    pad_h = (-h) % multiple
    pad_w = (-w) % multiple
    if pad_h == 0 and pad_w == 0:
        return x
    return F.pad(x, (0, pad_w, 0, pad_h), value=0.0)


def tokens_per_sample(height: int, width: int, patch_size: int, factor: float) -> int:
    """Number of tokens a sample yields at a given width-merge factor."""
    h, w = token_grid(height, width, patch_size)
    return h * math.ceil(w / int(factor))


def choose_downsample_factor(
    height: int,
    width: int,
    patch_size: int = 8,
    max_tokens: int = 1024,
    max_factor: int = 8,
) -> float:
    """Smallest width factor in {1,2,4,8} that fits the token budget.

    Height is never reduced. Returns ``max_factor`` if even that does not fit; the
    caller then truncates.
    """
    factor = 1
    while factor <= max_factor:
        if tokens_per_sample(height, width, patch_size, factor) <= max_tokens:
            return float(factor)
        factor *= 2
    return float(max_factor)


class PatchTokenizer(nn.Module):
    """Pixel line -> token sequence, with optional learned width-axis merging.

    Args:
        in_channels: 1 for grayscale.
        d_model: token embedding width (384).
        patch_size: conv kernel/stride for initial patchification (8).
        max_tokens: token budget per line used by :meth:`adaptive_forward`.
        max_factor: largest width merge factor (8 -> three stages).
    """

    def __init__(
        self,
        in_channels: int = 1,
        d_model: int = 384,
        patch_size: int = 8,
        max_tokens: int = 1024,
        max_factor: int = 8,
        stem_layers: int = 1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.d_model = d_model
        self.patch_size = patch_size
        self.max_tokens = max_tokens
        self.max_factor = max_factor
        # Design spec §7: an over-budget line must never be dropped silently.
        self.truncated = 0

        self.proj = nn.Conv2d(
            in_channels, d_model, kernel_size=patch_size, stride=patch_size
        ) if stem_layers <= 1 else self._build_stem(in_channels, d_model, patch_size)

        # Width-only merge stages: kernel (1,2), stride (1,2). Stage i is used when
        # factor >= 2**(i+1), so factor=8 runs all three.
        n_stages = int(math.log2(max_factor))
        self.merge_stages = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(d_model, d_model, kernel_size=(1, 2), stride=(1, 2), bias=False),
                    nn.GroupNorm(1, d_model),
                    nn.GELU(),
                )
                for _ in range(n_stages)
            ]
        )

        self._init_box_filters()

    def _build_stem(self, in_channels: int, d_model: int, patch_size: int) -> nn.Module:
        """Three stride-2 convolutions: same 8x token grid, learned local features.

        A single strided patch conv gives each token one raw 8x8 window and no chance to
        build up stroke/diacritic features before attention. The stem composes three
        3x3 layers (96 -> 192 -> 384 channels) so thin Khmer strokes and the 1-2 px
        look-alike vowels are partly resolved *before* the transformer sees them.
        """
        if patch_size % 4:
            raise ValueError(f"conv stem needs a patch size divisible by 4, got {patch_size}")
        # Total downsampling must equal patch_size, else the token grid changes:
        #   8 -> 2,2,2   12 -> 3,2,2   16 -> 4,2,2
        s0 = patch_size // 4
        c1, c2 = d_model // 4, d_model // 2
        return nn.Sequential(
            nn.Conv2d(in_channels, c1, 3, stride=s0, padding=1),
            nn.GroupNorm(1, c1), nn.GELU(),
            nn.Conv2d(c1, c2, 3, stride=2, padding=1),
            nn.GroupNorm(1, c2), nn.GELU(),
            nn.Conv2d(c2, d_model, 3, stride=2, padding=1),
            nn.GroupNorm(1, d_model), nn.GELU(),
        )

    def _init_box_filters(self) -> None:
        """Initialise each merge conv as a per-channel 2-pixel average.

        An untrained random stride-2 conv would scramble adjacent glyph evidence.
        A box filter preserves signal until the layer learns something better.
        """
        for stage in self.merge_stages:
            conv = stage[0]
            with torch.no_grad():
                conv.weight.zero_()
                for c in range(self.d_model):
                    conv.weight[c, c, 0, :] = 0.5

    def forward(self, x: torch.Tensor, factor: float | None = None) -> torch.Tensor:
        """Patchify and merge.

        Args:
            x: (B, C, H, W) normalized grayscale.
            factor: 1, 2, 4 or 8. If None, computes per-sample adaptive factors.

        Returns:
            (B, T, d_model) tokens (T capped at ``max_tokens``).
        """
        tokens, _, _ = self.forward_with_grid(x, factor=factor)
        return tokens

    def forward_with_grid(
        self, x: torch.Tensor, factor: float | None = None
    ) -> tuple[torch.Tensor, int, int]:
        """Patchify and merge, also returning the *actual* (h_tok, w_tok) grid.

        The grid is reported rather than recomputed by the caller: padding inside
        each merge stage can shift the width slightly, so the true grid is the only
        safe source for aligning a positional field.
        """
        if x.dim() == 3:
            x = x.unsqueeze(0)
        if x.dim() != 4:
            raise ValueError(f"expected (C,H,W) or (B,C,H,W), got {tuple(x.shape)}")

        if factor is None:
            _, _, h_px, w_px = x.shape
            factor = choose_downsample_factor(
                h_px, w_px, self.patch_size, self.max_tokens, self.max_factor
            )

        x = pad_to_multiple(x, self.patch_size)
        feats = self.proj(x)  # (B, d, h, w) with h,w exact multiples
        feats = self._apply_merge(feats, factor)
        _, _, h_tok, w_tok = feats.shape
        tokens = feats.flatten(2).transpose(1, 2)  # (B, h*w, d)
        if tokens.shape[1] > self.max_tokens:
            # Even the largest factor can be insufficient for extreme lines.
            # Counted rather than silent: the tail of the line is being lost.
            self.truncated += 1
            tokens = tokens[:, : self.max_tokens]
        return tokens, h_tok, w_tok

    def _apply_merge(self, feats: torch.Tensor, factor: float) -> torch.Tensor:
        n_stages = 0
        f = factor
        while f >= 2 and n_stages < len(self.merge_stages):
            f /= 2
            n_stages += 1
        for i in range(n_stages):
            # Pad WIDTH only (the merge strides width only). Padding height here used
            # to add a phantom all-zero row whenever the row count was odd, e.g. the
            # 25-row median line arrived as 26 rows.
            if feats.shape[-1] % 2:
                feats = F.pad(feats, (0, 1, 0, 0), value=0.0)
            feats = self.merge_stages[i](feats)
        return feats

    def adaptive_forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Per-sample adaptive merge. Returns a list of (T_i, d) token tensors."""
        if x.shape[0] != 1:
            raise ValueError("adaptive_forward expects a single image (B=1)")
        _, _, h_px, w_px = x.shape
        factor = choose_downsample_factor(
            h_px, w_px, self.patch_size, self.max_tokens, self.max_factor
        )
        return [self.forward(x, factor=factor)[0]]
