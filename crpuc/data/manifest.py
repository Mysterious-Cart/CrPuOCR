"""Manifest-backed line dataset.

A manifest is a TSV with a header row containing at least `image` (a path) and
`text` (the Khmer ground-truth line). This mirrors the format already used by
netra-runs (`real_train.tsv` etc.) so existing manifests are reusable unchanged.

Samples are returned at NATIVE resolution — no resizing happens anywhere in this
dataset. The model's PatchTokenizer decides how to fit them into the token budget.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from ..preprocess import preprocess_image


@dataclass(frozen=True)
class LineSample:
    image_path: str
    text: str
    source: str = ""


def read_manifest(path: str | Path) -> list[LineSample]:
    """Read a TSV manifest into samples. Missing optional columns default to ''."""
    path = Path(path)
    samples: list[LineSample] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError(f"{path}: empty manifest")
        if "image" not in reader.fieldnames or "text" not in reader.fieldnames:
            raise ValueError(
                f"{path}: manifest must have 'image' and 'text' columns, got {reader.fieldnames}"
            )
        for row in reader:
            samples.append(
                LineSample(
                    image_path=row["image"],
                    text=row["text"],
                    source=row.get("source", "") or "",
                )
            )
    return samples


def write_manifest(path: str | Path, samples: list[LineSample]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["image", "text", "source"])
        for s in samples:
            writer.writerow([s.image_path, s.text, s.source])


class ManifestDataset(Dataset):
    """Returns (tensor(1,H,W), text, image_path) per line, at native resolution.

    Args:
        manifest: path or pre-loaded samples.
        tokenizer: CrPuOCRTtokenizer; if given, also returns encoded label ids.
        mean/std: input normalization.
    """

    def __init__(
        self,
        manifest: str | Path | list[LineSample],
        tokenizer=None,
        mean: float = 0.5,
        std: float = 0.5,
        verify_exists: bool = True,
    ) -> None:
        self.samples = read_manifest(manifest) if not isinstance(manifest, list) else manifest
        self.tokenizer = tokenizer
        self.mean = mean
        self.std = std
        if verify_exists:
            missing = [s.image_path for s in self.samples if not Path(s.image_path).exists()]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} images missing, first: {missing[0]}"
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        with Image.open(sample.image_path) as im:
            image = preprocess_image(im, mean=self.mean, std=self.std)
        if self.tokenizer is not None:
            ids = self.tokenizer.encode(sample.text)
            return image, torch.tensor(ids, dtype=torch.long), sample.image_path
        return image, sample.text, sample.image_path
