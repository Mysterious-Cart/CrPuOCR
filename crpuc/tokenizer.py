"""Cluster tokenizer — faithful port of Netra's ``ClusterTokenizer``.

Vocab is the 2,101-entry Khmer Character Cluster vocabulary
(``char2idx_cluster.json``). Coeng + subscript pairs are atomic tokens, which is
what makes "coeng without its subscript" unspeakable in the output language.

Special token ids in the shipped vocab (do NOT trust the fallback defaults, they
differ)::

    <pad> = 0
    <unk> = 1
    <sos> = 2
    <eos> = 3
    <mask> = 2100
"""

from __future__ import annotations

import json
from pathlib import Path

from .postprocess import clean_text
from .tokenization.dispatch import MultiScriptSegmenter

DEFAULT_VOCAB = Path(__file__).parent / "assets" / "char2idx_cluster.json"


class ClusterTokenizer:
    """Grapheme-cluster tokenizer (Khmer KCC; per-character elsewhere)."""

    def __init__(
        self,
        char2idx_path: str | Path | None = None,
        segmenter: MultiScriptSegmenter | None = None,
    ):
        self.char2idx_path = Path(char2idx_path) if char2idx_path else DEFAULT_VOCAB
        self.char2idx, self.idx2char = self._load_vocab()
        self.segmenter = segmenter if segmenter is not None else MultiScriptSegmenter()

        self.sos_idx = self.char2idx.get("<sos>", 2)
        self.eos_idx = self.char2idx.get("<eos>", 3)
        self.pad_idx = self.char2idx.get("<pad>", 0)
        self.unk_idx = self.char2idx.get("<unk>", 1)

    def _load_vocab(self) -> tuple[dict, dict]:
        if not self.char2idx_path.exists():
            raise FileNotFoundError(f"Vocab file not found: {self.char2idx_path}")
        with open(self.char2idx_path, "r", encoding="utf-8") as f:
            char2idx = json.load(f)
        idx2char = {v: k for k, v in char2idx.items()}
        return char2idx, idx2char

    def encode(self, text: str) -> list[int]:
        """Text -> [sos, ...cluster ids..., eos]."""
        ids = [self.sos_idx]
        for piece in self.segmenter.segment(text):
            ids.extend(self._encode_piece(piece))
        ids.append(self.eos_idx)
        return ids

    def _encode_piece(self, piece: str) -> list[int]:
        if piece in self.char2idx:
            return [self.char2idx[piece]]
        # OOV cluster: decompose to codepoints. <unk> only for codepoints absent
        # from the base vocab entirely (genuinely foreign/unregistered scripts).
        return [self.char2idx.get(ch, self.unk_idx) for ch in piece]

    def decode(self, token_ids: list[int]) -> str:
        """Token ids -> cleaned string."""
        result = []
        for idx in token_ids:
            if idx == self.sos_idx or idx == self.pad_idx:
                continue
            if idx == self.eos_idx:
                break
            if idx == self.unk_idx:
                result.append(" ")
                continue
            char = self.idx2char.get(idx, "")
            if len(char) > 1 and char.startswith("<") and char.endswith(">"):
                result.append(" ")
                continue
            result.append(char)
        return clean_text("".join(result))

    def __len__(self) -> int:
        return len(self.char2idx)
