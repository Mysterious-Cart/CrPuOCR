"""Autoregressive transformer decoder — faithful port of Netra's
``TransformerDecoderWrapper`` (training/netra_ocr_train/model/model.py:188-242).

Parity-critical details, all copied deliberately:

* ``pos_emb`` is a single ``nn.Parameter(max_len, emb_dim)`` (trunc-normal std 0.1),
  not an ``nn.Embedding``.
* Token embeddings are **not** scaled by ``sqrt(d_model)``.
* ``dim_feedforward = emb_dim * 4`` (1536 at 384), dropout 0.1, post-norm.
* Internally uses sequence-first tensors, exactly like the original.
* The causal mask is rebuilt every call, matching the original behaviour (no cache).

Keeping these identical means the decoder can be loaded from Netra weights and
compared for parity.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .attn import QKNormMHA


def _to_qk_norm(
    mha: nn.MultiheadAttention, emb_dim: int, nhead: int, dropout: float
) -> QKNormMHA:
    """Copy a ``MultiheadAttention``'s projections into a ``QKNormMHA``.

    The new module exposes the same parameter names (``in_proj_weight``,
    ``in_proj_bias``, ``out_proj.*``), so a checkpoint loads unchanged; only the two
    per-head norms are new and they initialise to identity.
    """
    new = QKNormMHA(emb_dim, nhead, dropout=dropout, normalize=True)
    with torch.no_grad():
        new.in_proj_weight.copy_(mha.in_proj_weight)
        if mha.in_proj_bias is not None and new.in_proj_bias is not None:
            new.in_proj_bias.copy_(mha.in_proj_bias)
        new.out_proj.weight.copy_(mha.out_proj.weight)
        if mha.out_proj.bias is not None and new.out_proj.bias is not None:
            new.out_proj.bias.copy_(mha.out_proj.bias)
    return new


def generate_square_subsequent_mask(size: int, device=None) -> torch.Tensor:
    """Upper-triangular additive mask: 0 on/below diagonal, -inf above.

    Matches Netra's implementation exactly:
        mask = (triu(ones(sz,sz)) == 1).transpose(0,1)
        mask.masked_fill(mask == 0, -inf).masked_fill(mask == 1, 0.0)
    """
    mask = (torch.triu(torch.ones(size, size)) == 1).transpose(0, 1)
    mask = mask.float().masked_fill(mask == 0, float("-inf")).masked_fill(mask == 1, float(0.0))
    return mask if device is None else mask.to(device)


def generate_padding_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """(B, T) bool mask, True = padding (nn.MultiheadAttention convention)."""
    arange = torch.arange(max_len, device=lengths.device)[None, :]
    return arange >= lengths[:, None]


class AutoregressiveDecoder(nn.Module):
    """Causal transformer decoder with cross-attention to encoder memory.

    Args:
        vocab_size: cluster vocabulary size (2101).
        emb_dim: width (384).
        nhead: heads (8 -> head_dim 48).
        num_layers: depth (2).
        pad_idx: padding token id (0).
        max_len: positional table size (512).
        dropout: dropout probability.
    """

    def __init__(
        self,
        vocab_size: int = 2101,
        emb_dim: int = 384,
        nhead: int = 8,
        num_layers: int = 2,
        pad_idx: int = 0,
        max_len: int = 512,
        dropout: float = 0.1,
        qk_norm: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.pad_idx = pad_idx
        self.max_len = max_len

        self.tok_emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=emb_dim,
            nhead=nhead,
            dim_feedforward=emb_dim * 4,
            dropout=dropout,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)

        if qk_norm:
            # Swap PyTorch's attention for the QK-normalised version. The projections
            # are copied across, so a checkpoint written before this change still
            # loads and behaviour only changes once q/k are actually normalised.
            for layer in self.decoder.layers:
                layer.self_attn = _to_qk_norm(layer.self_attn, emb_dim, nhead, dropout)
                layer.multihead_attn = _to_qk_norm(layer.multihead_attn, emb_dim, nhead, dropout)

        self.pos_emb = nn.Parameter(torch.zeros(max_len, emb_dim))
        nn.init.trunc_normal_(self.pos_emb, std=0.1)
        self.out_proj = nn.Linear(emb_dim, vocab_size)

    def forward_hidden(
        self,
        tgt_tokens: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decoder stack output before the vocab projection, (B, T, emb_dim)."""
        b, t = tgt_tokens.size()
        device = tgt_tokens.device

        tok = self.tok_emb(tgt_tokens)
        pos = self.pos_emb[:t, :].unsqueeze(0).expand(b, -1, -1)
        tgt = (tok + pos).transpose(0, 1)  # (T, B, D)

        tgt_key_padding_mask = tgt_tokens == self.pad_idx
        if memory_key_padding_mask is not None:
            memory_key_padding_mask = memory_key_padding_mask.bool()

        tgt_mask = generate_square_subsequent_mask(t, device).to(device)
        mem = memory.transpose(0, 1)  # (S, B, D)

        dec_out = self.decoder(
            tgt,
            mem,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        return dec_out.transpose(0, 1)  # (B, T, D)

    def forward(
        self,
        tgt_tokens: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Decode -> logits (B, T, vocab_size)."""
        hidden = self.forward_hidden(tgt_tokens, memory, memory_key_padding_mask)
        return self.out_proj(hidden)
