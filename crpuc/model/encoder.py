"""Native-resolution transformer encoder.

One sequence per line — the whole line at native resolution. There is no chunking,
so there are no seams, so there is no BiLSTM seam-smoother downstream.

Pre-LN by default (more stable without warmup on long variable-length sequences).
The key-padding mask makes ragged batches correct: padded tokens are ignored by
attention rather than treated as content.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class NativeResEncoder(nn.Module):
    """Stack of pre-LN transformer encoder layers.

    Args:
        d_model: width (384).
        nhead: attention heads (8 -> head_dim 48, matching the ported decoder).
        num_layers: depth (6).
        dim_feedforward: FFN width (1024).
        dropout: dropout probability.
        activation: "gelu" or "relu".
        max_tokens: positional table cap, kept for convenience.
    """

    def __init__(
        self,
        d_model: int = 384,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        activation: str = "gelu",
        norm_first: bool = True,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model {d_model} must be divisible by nhead {nhead}")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.num_layers = num_layers

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=norm_first,
        )
        self.layers = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        tokens: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode tokens.

        Args:
            tokens: (B, T, d_model).
            key_padding_mask: (B, T) bool, True marks padding to ignore.

        Returns:
            (B, T, d_model) context-aware tokens.
        """
        out = self.layers(tokens, src_key_padding_mask=key_padding_mask)
        return self.final_norm(out)
