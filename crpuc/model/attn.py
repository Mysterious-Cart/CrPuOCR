"""Multi-head attention with QK-norm, plus a bypass so parity with PyTorch can be proven.

Why this exists
---------------
A diagnostic on the collapsed run showed the transferred decoder's **cross-attention
weights grew to 3.4x and 5.6x their original norm** while its token embedding moved
only 4.7%. That is a runaway feedback loop, not an LR setting: the encoder's memory is
wrong early, cross-attention amplifies it, the amplified garbage produces larger
gradients, and the weights grow further. Growth is multiplicative, so the loss rises
smoothly over many epochs and ends in a confident-but-wrong state -- exactly what was
observed (train loss 2.45, far below ln(2101)=7.65, with 100% CER).

QK-norm bounds this: normalising q and k per head keeps the attention logits
q.k/sqrt(d) bounded regardless of projection weight magnitude, so the loop cannot
run away. It is the standard fix for attention blow-up in large ViTs.

Compatibility
-------------
`QKNormMHA` exposes the same parameter names as `nn.MultiheadAttention`
(`in_proj_weight`, `in_proj_bias`, `out_proj.weight`, `out_proj.bias`) so a Netra
checkpoint loads unchanged. The two QK-norm gains are new and initialise to identity,
and `normalize=False` reproduces `nn.MultiheadAttention` exactly -- used by
tests/test_qk_norm.py to verify the plumbing against PyTorch itself.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class QKNormMHA(nn.Module):
    """Drop-in multi-head attention with per-head LayerNorm on q and k.

    Args:
        embed_dim: model width (384).
        num_heads: heads (8 -> head_dim 48).
        dropout: attention dropout.
        normalize: apply the q/k norms. False gives exact PyTorch parity.
        bias: keep the input projection bias (PyTorch default is True).

    Tensors are sequence-first (T, B, E), matching how `nn.TransformerDecoder` is
    used in `decoder.py`.
    """

    def __init__(
        self,
        embed_dim: int = 384,
        num_heads: int = 8,
        dropout: float = 0.0,
        normalize: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim {embed_dim} not divisible by num_heads {num_heads}")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout
        self.normalize = normalize
        # nn.TransformerDecoder reads this off the attention module to decide whether
        # the sequence dimension is first; we always use sequence-first, like the
        # PyTorch layers we replace.
        self.batch_first = False

        self.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dim, embed_dim))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * embed_dim)) if bias else None
        nn.init.xavier_uniform_(self.in_proj_weight)

        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        # identity init: LayerNorm(weight=1, bias=0) is scale-preserving per feature
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(T, B, E) -> (B, H, T, hd)."""
        t, b, _ = x.shape
        # reshape, not view: chunking the fused projection leaves the pieces
        # non-contiguous, and view() refuses to span two subspaces.
        return x.reshape(t, b * self.num_heads, self.head_dim).transpose(0, 1).reshape(
            b, self.num_heads, t, self.head_dim
        )

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, H, T, hd) -> (T, B, E), matching PyTorch's reshape chain.

        PyTorch goes (B*H, T, hd) -> transpose(0,1) -> (T, B*H, hd) -> view(T, B, E).
        Doing transpose(1,2) then view() here would reinterpret contiguous memory in
        the wrong order and silently permute the heads.
        """
        b, h, t, hd = x.shape
        x = x.reshape(b * h, t, hd).transpose(0, 1)      # (T, B*H, hd)
        return x.reshape(t, b, h * hd)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        need_weights: bool = False,
        attn_mask: torch.Tensor | None = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, None]:
        e = self.embed_dim
        w, b = self.in_proj_weight, self.in_proj_bias

        if query is key and key is value:                     # self-attention
            qkv = F.linear(query, w, b)
            q, k, v = qkv.chunk(3, dim=-1)
        else:                                                 # cross-attention
            q = F.linear(query, w[:e], None if b is None else b[:e])
            kv = F.linear(key, w[e:], None if b is None else b[e:])
            k, v = kv.chunk(2, dim=-1)

        q, k, v = self._split_heads(q), self._split_heads(k), self._split_heads(v)

        if self.normalize:
            # per-head normalisation: bounds q.k regardless of projection magnitude
            q = self.q_norm(q)
            k = self.k_norm(k)

        # Mask handling. SDPA reads bool masks as "True = keep"; nn.MultiheadAttention's
        # key_padding_mask means "True = ignore". The previous version expanded every
        # mask to (B, H, T, S) floats -- at 8 heads that is 8x the memory and a
        # measurable slice of step time, and it is what made 32k+ token batches
        # impossible. Three cases now:
        #   1. standard causal, no padding -> is_causal=True, no mask tensor at all
        #   2. padding present -> one bool mask broadcast over heads (1 byte/element)
        #   3. any other float mask -> additive passthrough at (B, 1, T, S), not per head
        bsz, heads, tgt_len, _ = q.shape
        src_len = k.shape[2]

        causal = bool(is_causal)
        float_mask = None
        if attn_mask is not None:
            if self._is_standard_causal(attn_mask):
                causal = True
            else:
                float_mask = attn_mask
                if float_mask.dim() == 2:
                    float_mask = float_mask.unsqueeze(0).unsqueeze(0)
                if not float_mask.is_floating_point():
                    float_mask = torch.zeros_like(
                        float_mask, dtype=q.dtype).masked_fill(float_mask, float("-inf"))

        keep = None
        if key_padding_mask is not None:
            keep = (~key_padding_mask.bool())[:, None, None, :]     # (B,1,1,S) True=keep

        bias = None
        use_causal = False
        if keep is None and float_mask is None:
            use_causal = causal
        elif keep is not None and float_mask is None:
            bias = keep.expand(bsz, 1, tgt_len, src_len)
            if causal:
                bias = bias & torch.ones(
                    tgt_len, src_len, dtype=torch.bool, device=q.device).tril()
        else:
            bias = float_mask if float_mask is not None else None
            if keep is not None:
                pad_term = torch.zeros((), dtype=q.dtype, device=q.device).masked_fill(
                    ~keep, torch.finfo(q.dtype).min)
                bias = pad_term if bias is None else bias + pad_term
            if causal:
                bias = bias + torch.zeros(1, 1, tgt_len, src_len, dtype=q.dtype,
                                          device=q.device).masked_fill(
                    torch.ones(tgt_len, src_len, dtype=torch.bool, device=q.device).triu(1),
                    float("-inf"))

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=bias,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=use_causal,
        )
        return self.out_proj(self._merge_heads(out)), None

    @staticmethod
    def _is_standard_causal(mask: torch.Tensor) -> bool:
        """True if `mask` is the usual lower-triangular keep / upper-triangular -inf mask.

        The decoder builds exactly this every step; recognising it lets us hand SDPA
        `is_causal=True` and skip constructing a mask at all. Both conventions are
        accepted: float (0 keep, -inf block) and bool (True block).
        """
        if mask.dim() != 2 or mask.shape[0] != mask.shape[1]:
            return False
        t = mask.shape[0]
        tri = torch.ones(t, t, dtype=torch.bool, device=mask.device).tril()
        if mask.dtype == torch.bool:
            return bool(torch.equal(mask, ~tri))
        if not mask.is_floating_point():
            return False
        low = mask.masked_select(tri)
        high = mask.masked_select(~tri)
        return bool((low == 0).all()) and bool((high < -1e30).all())
