"""CrPuOCR top-level model.

Forward pass:

    images (list of (1,H,W), native resolution)
      -> PatchTokenizer (adaptive factor so tokens <= max_tokens_per_line)
      -> PositionalEmbed2D (resized per sample)
      -> pad to ragged batch + key padding mask
      -> NativeResEncoder (whole line, one sequence)
      -> AutoregressiveDecoder (causal + cross-attention)
      -> logits (B, L, vocab)

There is no resize, no chunking and no BiLSTM. The encoder sees each line whole.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .decoder import AutoregressiveDecoder, generate_padding_mask, generate_square_subsequent_mask
from .encoder import NativeResEncoder
from .patchify import PatchTokenizer, choose_downsample_factor, token_grid
from .pos import PositionalEmbed2D
from .pos_explicit import ExplicitCoords2D


@dataclass
class CrPuOCRConfig:
    vocab_size: int = 2101
    d_model: int = 384
    nhead: int = 8
    num_encoder_layers: int = 6
    num_decoder_layers: int = 2
    dim_feedforward: int = 1024
    decoder_dim_feedforward: int = 1536
    dropout: float = 0.1
    patch_size: int = 8
    stem_layers: int = 1        # 1 = single 8x8 strided conv; 3 = 3-layer conv stem
    in_channels: int = 1
    max_tokens_per_line: int = 2048
    max_factor: int = 16
    max_decode_len: int = 512
    # Encoder width/depth override. 0 means "same as d_model / num_encoder_layers",
    # which is the historical single-width model. When the resolved encoder width
    # differs from d_model, a Linear adapter (mem_proj) maps encoder memory onto the
    # decoder's width so the warm-started decoder's shapes are untouched.
    enc_d_model: int = 0
    enc_layers: int = 0
    mem_proj: bool = True       # only used when enc width != d_model; False = no adapter
    pos_max_h: int = 64
    pos_max_w: int = 2048
    # 'table' = learned separable H/W tables (default); 'xy' = explicit
    # sin/cos features of token-centre pixel coordinates.
    pos_mode: str = "table"
    pos_freqs: int = 16
    # Per-head q/k LayerNorm on decoder attention. Bounds the cross-attention weight
    # runaway measured on the transferred-decoder run (weights grew 3.4-5.6x while the
    # token embedding moved only 4.7%).
    qk_norm: bool = False
    # Special ids match Netra's shipped vocab exactly: pad=0, unk=1, sos=2, eos=3.
    pad_id: int = 0
    sos_id: int = 2
    eos_id: int = 3
    unk_id: int = 1


class CrPuOCR(nn.Module):
    def __init__(self, config: CrPuOCRConfig | None = None) -> None:
        super().__init__()
        self.config = config or CrPuOCRConfig()

        c = self.config
        # Resolve the encoder width/depth once. 0 = inherit the shared value, so the
        # default config builds exactly the historical single-width model.
        enc_dim = int(c.enc_d_model) or c.d_model
        enc_layers = int(c.enc_layers) or c.num_encoder_layers
        self.enc_dim = enc_dim
        self.enc_layers = enc_layers

        self.patchify = PatchTokenizer(
            in_channels=c.in_channels,
            d_model=enc_dim,
            patch_size=c.patch_size,
            max_tokens=c.max_tokens_per_line,
            max_factor=c.max_factor,
            stem_layers=getattr(c, "stem_layers", 1),
        )
        if c.pos_mode == "xy":
            self.pos = ExplicitCoords2D(
                d_model=enc_dim,
                patch_size=c.patch_size,
                n_freqs=c.pos_freqs,
            )
        else:
            self.pos = PositionalEmbed2D(
                d_model=enc_dim, max_h=c.pos_max_h, max_w=c.pos_max_w
            )
        self.encoder = NativeResEncoder(
            d_model=enc_dim,
            nhead=c.nhead,
            num_layers=enc_layers,
            dim_feedforward=c.dim_feedforward,
            dropout=c.dropout,
        )
        # Width adapter: only exists when the encoder is wider/narrower than the
        # decoder. Registered as a module so it is optimised and checkpointed like
        # any other parameter; the decoder never sees encoder-width tensors.
        self.mem_proj = (
            nn.Linear(enc_dim, c.d_model)
            if (enc_dim != c.d_model and c.mem_proj)
            else None
        )
        self.decoder = AutoregressiveDecoder(
            vocab_size=c.vocab_size,
            emb_dim=c.d_model,
            nhead=c.nhead,
            num_layers=c.num_decoder_layers,
            pad_idx=c.pad_id,
            max_len=c.max_decode_len,
            dropout=c.dropout,
            qk_norm=c.qk_norm,
        )

    # ------------------------------------------------------------------ encode

    def encode_image(
        self, image: torch.Tensor, factor: float | None = None
    ) -> torch.Tensor:
        """Encode one native-resolution line image (C,H,W) or (1,C,H,W) -> (T, enc_dim)."""
        if image.dim() == 3:
            image = image.unsqueeze(0)
        if image.dim() != 4:
            raise ValueError(f"expected (C,H,W) or (1,C,H,W), got {tuple(image.shape)}")

        tokens, h_tok, w_tok = self.patchify.forward_with_grid(image, factor=factor)
        pos = self.pos.forward_flat(
            h_tok, w_tok, dtype=tokens.dtype,
            img_h=image.shape[-2], img_w=image.shape[-1], factor=factor,
        )
        n = min(pos.shape[0], tokens.shape[1])
        return tokens[0, :n] + pos[:n]

    def encode_batch(
        self, images: list[torch.Tensor], factors: list[float] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ragged images into padded memory.

        Returns:
            memory: (B, S, d_model) — decoder width. When the encoder is wider, the
                memory has already passed through ``mem_proj``, so every consumer
                (forward, greedy_decode, Predictor, app) sees decoder-width tensors.
            memory_key_padding_mask: (B, S) bool, True = padding
        """
        sequences = []
        for i, image in enumerate(images):
            factor = factors[i] if factors is not None else None
            sequences.append(self.encode_image(image, factor=factor))

        # Lengths drive the padding mask, so they must live on the same device as
        # the memory. Built on CPU they produced a CPU attn_bias and SDPA raised
        # "attn_bias is on cpu" for CUDA images.
        lengths = torch.tensor(
            [s.shape[0] for s in sequences],
            dtype=torch.long,
            device=sequences[0].device,
        )
        max_len = int(lengths.max())
        # Encoder width here, not d_model: the tokens coming out of encode_image are
        # (T, enc_dim) and only mem_proj narrows them.
        memory = sequences[0].new_zeros((len(sequences), max_len, self.enc_dim))
        for i, seq in enumerate(sequences):
            memory[i, : seq.shape[0]] = seq

        mask = generate_padding_mask(lengths, max_len)
        memory = self.encoder(memory, key_padding_mask=mask)
        if self.mem_proj is not None:
            memory = self.mem_proj(memory)
        return memory, mask

    # ------------------------------------------------------------------ decode

    def forward(
        self,
        images: list[torch.Tensor],
        labels: torch.Tensor,
        label_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Teacher-forced forward.

        Args:
            images: list of (1,H,W) native-resolution tensors.
            labels: (B, L) token ids INCLUDING <sos> ... <eos>.
            label_lengths: (B,) true lengths, for the target padding mask.

        Returns:
            logits (B, L-1, vocab) aligned to labels[:, 1:].
        """
        memory, mem_mask = self.encode_batch(images)

        # Encoder-token dropout: during training, hide a random fraction of the memory
        # tokens from the decoder by folding them into the key-padding mask. This forces
        # the decoder to read from partial evidence instead of memorising exact patterns,
        # which is what breaks first when the encoder is still moving fast.
        drop_p = float(getattr(self, "token_dropout", 0.0) or 0.0)
        if self.training and drop_p > 0.0:
            real = ~mem_mask                                  # True where a token exists
            rand = torch.rand(mem_mask.shape, device=mem_mask.device)
            drop = (rand < drop_p) & real
            mem_mask = mem_mask | drop

        tgt_in = labels[:, :-1]
        tgt_out = labels[:, 1:]

        # Decoder-input token dropout: corrupt a fraction of the *teacher-forced input*
        # tokens (not the memory) so the decoder cannot just copy the previous token and
        # must read the encoder memory through cross-attention. The targets stay clean,
        # so the loss still asks for the true next token.
        drop_in = float(getattr(self, "input_token_dropout", 0.0) or 0.0)
        if self.training and drop_in > 0.0:
            keep = (tgt_in != self.config.pad_id) & (tgt_in != self.config.sos_id) & (tgt_in != self.config.eos_id)
            hit = (torch.rand(tgt_in.shape, device=tgt_in.device) < drop_in) & keep
            tgt_in = tgt_in.masked_fill(hit, self.config.unk_id)

        tgt_mask = None
        if label_lengths is not None:
            tgt_mask = generate_padding_mask(label_lengths - 1, tgt_in.shape[1])

        logits = self.decoder(
            tgt_in,
            memory,
            memory_key_padding_mask=mem_mask,
            tgt_key_padding_mask=tgt_mask,
        )
        return logits

    # -------------------------------------------------------------- generation

    @torch.no_grad()
    def greedy_decode(
        self,
        image: torch.Tensor,
        bos_id: int | None = None,
        eos_id: int | None = None,
        max_len: int | None = None,
        rep_penalty: float = 1.0,
    ) -> list[int]:
        """Greedy decode one image. Returns token ids excluding <sos>/<eos>."""
        self.eval()
        bos_id = self.config.sos_id if bos_id is None else bos_id
        eos_id = self.config.eos_id if eos_id is None else eos_id
        max_len = self.config.max_decode_len if max_len is None else max_len

        memory, mem_mask = self.encode_batch([image])
        ids = [bos_id]

        for _ in range(max_len):
            tgt = torch.tensor([ids], dtype=torch.long, device=memory.device)
            causal = generate_square_subsequent_mask(tgt.shape[1], device=memory.device)
            logits = self.decoder(tgt, memory, memory_key_padding_mask=mem_mask, causal_mask=causal)
            step = logits[0, -1].float().clone()
            if rep_penalty and rep_penalty != 1.0:
                for t in set(ids):
                    if t in (self.config.pad_id, self.config.eos_id, bos_id):
                        continue
                    step[t] = step[t] / rep_penalty if step[t] > 0 else step[t] * rep_penalty
            nxt = int(step.argmax().item())
            if nxt == eos_id:
                break
            ids.append(nxt)

        return ids[1:]
