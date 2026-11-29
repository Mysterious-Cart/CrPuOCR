"""Decoding strategies: greedy and beam search.

Ported in spirit from Netra's ``OCRPredictor`` but without the chunk-merge loop
(there are no chunks) and without the manual encoder replay (we call
``CrPuOCR.encode_batch`` directly).

Beam search keeps the top-k partial sequences each step, scoring by accumulated
log-probability, and normalises completed hypotheses by length. This matches the
original scoring so results stay comparable.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .model.decoder import generate_square_subsequent_mask
from .model.model import CrPuOCR
from .tokenizer import ClusterTokenizer


class Predictor:
    def __init__(
        self,
        model: CrPuOCR,
        tokenizer: ClusterTokenizer,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = torch.device(device)

    # ---------------------------------------------------------------- internal

    @torch.no_grad()
    def _encode(self, image: torch.Tensor):
        image = image.to(self.device)
        if image.dim() == 3:
            image = image.unsqueeze(0)
        return self.model.encode_batch([image[0]])

    # ---------------------------------------------------------------- decoding

    @torch.no_grad()
    def greedy(self, image: torch.Tensor, max_len: int | None = None) -> list[int]:
        """Greedy decode. Returns token ids excluding <sos>/<eos>."""
        memory, mem_mask = self._encode(image)
        ids = [self.tokenizer.sos_idx]
        max_len = max_len or self.model.config.max_decode_len

        for _ in range(max_len):
            tgt = torch.tensor([ids], dtype=torch.long, device=self.device)
            causal = generate_square_subsequent_mask(tgt.shape[1], device=self.device)
            logits = self.model.decoder(
                tgt, memory, memory_key_padding_mask=mem_mask, causal_mask=causal
            )
            nxt = int(logits[0, -1].argmax().item())
            if nxt == self.tokenizer.eos_idx:
                break
            ids.append(nxt)

        return ids[1:]

    @torch.no_grad()
    def beam_search(
        self,
        image: torch.Tensor,
        beam_width: int = 3,
        max_len: int | None = None,
    ) -> list[int]:
        """Beam search with length-normalised hypothesis scoring."""
        memory, mem_mask = self._encode(image)
        max_len = max_len or self.model.config.max_decode_len
        sos, eos, pad = (
            self.tokenizer.sos_idx,
            self.tokenizer.eos_idx,
            self.tokenizer.pad_idx,
        )

        memory = memory.expand(beam_width, -1, -1)
        mem_mask = mem_mask.expand(beam_width, -1)

        beams: list[tuple[float, list[int]]] = [(0.0, [sos])]
        finished: list[tuple[float, list[int]]] = []

        for _ in range(max_len):
            if not beams:
                break
            seqs = [b[1] for b in beams]
            tgt = torch.tensor(seqs, dtype=torch.long, device=self.device)
            causal = generate_square_subsequent_mask(tgt.shape[1], device=self.device)
            logits = self.model.decoder(
                tgt, memory[: len(beams)], memory_key_padding_mask=mem_mask[: len(beams)],
                causal_mask=causal,
            )
            log_probs = F.log_softmax(logits[:, -1], dim=-1)
            topk = torch.topk(log_probs, beam_width, dim=-1)

            candidates: list[tuple[float, list[int]]] = []
            for i, (score, seq) in enumerate(beams):
                for j in range(beam_width):
                    tok = int(topk.indices[i, j].item())
                    new_score = score + float(topk.values[i, j].item())
                    new_seq = seq + [tok]
                    if tok == eos:
                        # length-normalised score, matching Netra's predictor
                        finished.append((new_score / max(1, len(new_seq) - 1), new_seq))
                    else:
                        candidates.append((new_score, new_seq))

            candidates.sort(key=lambda x: x[0], reverse=True)
            beams = candidates[:beam_width]

        if finished:
            finished.sort(key=lambda x: x[0], reverse=True)
            best = finished[0][1]
        elif beams:
            best = beams[0][1]
        else:
            best = [sos, eos]

        return [t for t in best if t not in (sos, eos, pad)]

    # ------------------------------------------------------------------- public

    def predict(self, image: torch.Tensor, beam_width: int = 1, max_len: int | None = None) -> str:
        """Decode one line image to text."""
        ids = (
            self.greedy(image, max_len=max_len)
            if beam_width <= 1
            else self.beam_search(image, beam_width=beam_width, max_len=max_len)
        )
        return self.tokenizer.decode(ids)
