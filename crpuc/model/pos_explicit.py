"""Explicit 2-D coordinate positional encoding (an alternative to the learned table).

Why this exists
---------------
`PositionalEmbed2D` resizes a learned H-table and W-table to the current token grid
and adds them. That works, but the column index means *fraction of the line*: table
column 10 is 80 px into a line merged x1 and 1,280 px into one merged x16. The model
therefore never learns absolute glyph scale, which is one of the two problems we
measured (a 9-16x spread in effective px/token across the corpus).

This module instead computes each token's centre in **pixels** and encodes it with
fixed sin/cos features at log-spaced frequencies, then projects to d_model:

    x_px = (col + 0.5) * patch * factor        # factor = that line's width merge
    y_px = (row + 0.5) * patch
    u    = x_px / image_width                  # relative position in [0, 1]
    feat = [sin(2*pi*f_k*u), cos(2*pi*f_k*u)] for k in 0..K-1   (per axis)
    pos  = Linear(concat(feat_x, feat_y, log_scale) -> d_model)

Properties:
  * no resolution limit -- coordinates are a formula, not a table that gets resized
  * absolute scale is available -- two extra log(scale) features tell the model how
    large the line is, which the separable table cannot express
  * ~26 k parameters instead of 811 k
  * x and y are concatenated then mixed by a linear layer, so they are not restricted
    to a rank-1 sum (more expressive than the additive form)

Caveat: it is a different parameterisation, so an existing checkpoint's position
tables cannot be reused -- switching modes means training the position path again.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class ExplicitCoords2D(nn.Module):
    """Sin/cos features of explicit (x, y) pixel coordinates, projected to d_model.

    Args:
        d_model: output width (384).
        patch_size: pixels per token before merging (8).
        n_freqs: sin/cos frequencies per axis (16 -> 32 features per axis).
        max_cycles: highest frequency, in cycles across the line (64 -> finest
            period is 1/64 of the line, ~3 tokens for a 188-token-wide line).
        use_scale: append log2(image size) features so absolute scale is visible.
    """

    def __init__(
        self,
        d_model: int = 384,
        patch_size: int = 8,
        n_freqs: int = 16,
        max_cycles: float = 64.0,
        use_scale: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.patch_size = patch_size
        self.n_freqs = n_freqs
        self.use_scale = use_scale

        # log-spaced frequencies: 1 cycle .. max_cycles across the line
        cycles = torch.logspace(0.0, math.log2(max_cycles), n_freqs, base=2.0)
        self.register_buffer("cycles", cycles * 2.0 * math.pi, persistent=False)

        feat_dim = 4 * n_freqs + (2 if use_scale else 0)
        self.proj = nn.Linear(feat_dim, d_model)

    def _axis_feats(self, centres_px: torch.Tensor, extent_px: float) -> torch.Tensor:
        """(N,) pixel centres -> (N, 2*n_freqs) sin/cos features."""
        u = (centres_px / max(float(extent_px), 1.0)).unsqueeze(1)      # (N, 1)
        ang = u * self.cycles.unsqueeze(0)                              # (N, K)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)       # (N, 2K)

    def forward(
        self,
        h_tokens: int,
        w_tokens: int,
        dtype: torch.dtype | None = None,
        img_h: int | None = None,
        img_w: int | None = None,
        factor: float | None = None,
    ) -> torch.Tensor:
        """Positional field (h_tokens, w_tokens, d_model)."""
        device = self.proj.weight.device
        f = float(factor) if factor else 1.0
        span_x = f * self.patch_size
        span_y = float(self.patch_size)

        cols = (torch.arange(w_tokens, device=device, dtype=torch.float32) + 0.5) * span_x
        rows = (torch.arange(h_tokens, device=device, dtype=torch.float32) + 0.5) * span_y
        extent_w = float(img_w) if img_w else w_tokens * span_x
        extent_h = float(img_h) if img_h else h_tokens * span_y

        fx = self._axis_feats(cols, extent_w)      # (W, 2K)
        fy = self._axis_feats(rows, extent_h)      # (H, 2K)

        field = torch.cat(
            [
                fy.unsqueeze(1).expand(h_tokens, w_tokens, 2 * self.n_freqs),
                fx.unsqueeze(0).expand(h_tokens, w_tokens, 2 * self.n_freqs),
            ],
            dim=-1,
        )                                          # (H, W, 4K)

        if self.use_scale:
            # absolute size, log-scaled and centred on typical line dimensions,
            # so the model can tell a 30 px document crop from a 1,400 px poster
            scale = torch.tensor(
                [math.log2(max(extent_h, 1.0) / 64.0), math.log2(max(extent_w, 1.0) / 1000.0)],
                device=device, dtype=torch.float32,
            )
            field = torch.cat(
                [field, scale.view(1, 1, 2).expand(h_tokens, w_tokens, 2)], dim=-1
            )

        out = self.proj(field)
        return out.to(dtype) if dtype is not None else out

    def forward_flat(self, h_tokens: int, w_tokens: int, **kwargs) -> torch.Tensor:
        """Same field flattened to (h*w, d_model), matching row-major token order."""
        return self.forward(h_tokens, w_tokens, **kwargs).reshape(-1, self.d_model)
