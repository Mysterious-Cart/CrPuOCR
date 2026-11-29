"""Variable-length collation and batching.

Two problems arise the moment lines are native-resolution:

1. **Ragged shapes.** Every (H, W) differs, so `torch.stack` fails. We pad token
   sequences (not images) and carry a boolean key-padding mask.
2. **Ragged cost.** A batch of 64 short lines and a batch of 64 long lines differ by
   an order of magnitude in attention cost. Grouping by length keeps GPU utilisation
   even and wastes less padding.

`LengthBucketedBatchSampler` groups by token count; `TokenBudgetBatchSampler` fills
batches until a token budget is reached (the recommended default — it directly
controls memory).
"""

from __future__ import annotations

import math
from typing import Iterator, Sequence

import torch

from ..model.patchify import choose_downsample_factor, tokens_per_sample


def pad_tokens(
    sequences: Sequence[torch.Tensor], pad_value: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a list of (T_i, D) tensors to (B, T_max, D).

    Returns:
        padded: (B, T_max, D)
        lengths: (B,) long tensor of true lengths.
    """
    if not sequences:
        raise ValueError("pad_tokens got an empty sequence list")
    lengths = torch.tensor([s.shape[0] for s in sequences], dtype=torch.long)
    max_len = int(lengths.max())

    # 1-D inputs are token-id sequences (labels); 2-D are (T_i, D) features.
    # Reading shape[-1] as the feature width on a 1-D tensor treated the *length*
    # as a dimension, so label padding produced a (B, max_len, len) tensor and
    # raised on assignment.
    if sequences[0].dim() == 1:
        padded = sequences[0].new_full((len(sequences), max_len), pad_value)
        for i, seq in enumerate(sequences):
            padded[i, : seq.shape[0]] = seq
        return padded, lengths

    dim = sequences[0].shape[-1]
    padded = sequences[0].new_full((len(sequences), max_len, dim), pad_value)
    for i, seq in enumerate(sequences):
        padded[i, : seq.shape[0]] = seq
    return padded, lengths


def make_padding_mask(lengths: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    """Build (B, T) bool mask where True marks PADDING (the nn.Transformer convention)."""
    if max_len is None:
        max_len = int(lengths.max())
    arange = torch.arange(max_len)[None, :]
    return arange >= lengths[:, None]


def collate_lines(batch, tokenizer=None, img_mean: float = 0.5, img_std: float = 0.5):
    """Collate a batch of native-resolution line samples.

    Accepts batches of either
        (tensor(1,H,W), text, path)   -> from ManifestDataset without tokenizer
        (tensor(1,H,W), ids,  path)   -> with tokenizer already applied

    Returns a dict with:
        images:             list of (1,H,W) tensors (ragged; patchified in the model)
        tokens:             (B, T, D) after patchification? No — done in model.
        labels:             (B, L) padded ids, or None
        label_lengths:      (B,)
        paths:              list[str]
    """
    images = [b[0] for b in batch]
    paths = [b[2] for b in batch]

    labels = None
    label_lengths = None
    second = batch[0][1]
    if isinstance(second, torch.Tensor):
        labels, label_lengths = pad_tokens([b[1] for b in batch], pad_value=0)
    elif isinstance(second, str) and tokenizer is not None:
        ids = [torch.tensor(tokenizer.encode(b[1]), dtype=torch.long) for b in batch]
        labels, label_lengths = pad_tokens(ids, pad_value=0)

    return {
        "images": images,
        "labels": labels,
        "label_lengths": label_lengths,
        "paths": paths,
    }


class LengthBucketedBatchSampler:
    """Group indices into batches of similar cost, then shuffle batch order.

    Cost is estimated in *tokens* after patchification + adaptive merge, so a long
    line and a short line are compared on the quantity that actually drives compute.

    Args:
        sizes: list of (H, W) per sample, in dataset index order.
        batch_size: target images per batch.
        patch_size: model patch size.
        max_tokens: per-line token budget (drives merge factor).
        shuffle: shuffle batch order each epoch.
        seed: RNG seed.
    """

    def __init__(
        self,
        sizes: Sequence[tuple[int, int]],
        batch_size: int = 32,
        patch_size: int = 8,
        max_tokens: int = 1024,
        shuffle: bool = True,
        seed: int = 1234,
    ) -> None:
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

        self.costs = []
        for h, w in sizes:
            factor = choose_downsample_factor(h, w, patch_size, max_tokens)
            self.costs.append(tokens_per_sample(h, w, patch_size, factor))

    def _batches(self) -> list[list[int]]:
        order = sorted(range(len(self.costs)), key=lambda i: self.costs[i])
        batches = [order[i : i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        if self.shuffle:
            g = torch.Generator().manual_seed(self.seed + self.epoch)
            perm = torch.randperm(len(batches), generator=g).tolist()
            batches = [batches[i] for i in perm]
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        yield from self._batches()

    def __len__(self) -> int:
        return math.ceil(len(self.costs) / self.batch_size)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch


class TokenBudgetBatchSampler:
    """Fill each batch until a token budget is consumed (memory-controlled batching).

    Sorts by cost so batches are homogeneous, then greedily fills up to
    `batch_tokens` while respecting `max_images`. This is the recommended sampler:
    it bounds the quantity that determines activation memory (attention over tokens),
    rather than the image count.

    Args:
        sizes: (H, W) per sample.
        batch_tokens: total tokens allowed per batch (e.g. 4096).
        patch_size / max_tokens: as in LengthBucketedBatchSampler.
        max_images: cap on images per batch.
        shuffle/seed: as above.
    """

    def __init__(
        self,
        sizes: Sequence[tuple[int, int]],
        batch_tokens: int = 4096,
        patch_size: int = 8,
        max_tokens: int = 1024,
        max_images: int = 64,
        shuffle: bool = True,
        seed: int = 1234,
    ) -> None:
        self.batch_tokens = batch_tokens
        self.max_images = max_images
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

        self.costs = []
        for h, w in sizes:
            factor = choose_downsample_factor(h, w, patch_size, max_tokens)
            self.costs.append(tokens_per_sample(h, w, patch_size, factor))

    def _batches(self) -> list[list[int]]:
        order = sorted(range(len(self.costs)), key=lambda i: self.costs[i])
        batches: list[list[int]] = []
        cur: list[int] = []
        cur_tokens = 0
        for i in order:
            c = self.costs[i]
            over_budget = cur_tokens + c > self.batch_tokens
            over_count = len(cur) >= self.max_images
            if cur and (over_budget or over_count):
                batches.append(cur)
                cur, cur_tokens = [], 0
            cur.append(i)
            cur_tokens += c
        if cur:
            batches.append(cur)

        if self.shuffle:
            g = torch.Generator().manual_seed(self.seed + self.epoch)
            perm = torch.randperm(len(batches), generator=g).tolist()
            batches = [batches[i] for i in perm]
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        yield from self._batches()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
