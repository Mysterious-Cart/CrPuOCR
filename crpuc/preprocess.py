"""Preprocessing for CrPuOCR.

Deliberately minimal. The old Netra pipeline did three things to a line crop:
grayscale, resize-to-height-48, and chunk into 100 px windows. The last two are
exactly what CrPuOCR removes:

* resizing destroys thin strokes (blur for small text, data loss for large text)
* chunking cuts glyphs at seams (the coeng survival failure)

So all we do is: grayscale -> float tensor -> normalize to [-1, 1].
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def to_grayscale(image: Image.Image) -> Image.Image:
    """Convert to single-channel luminance (L)."""
    if image.mode == "L":
        return image
    return image.convert("L")


def normalize(array: np.ndarray, mean: float = 0.5, std: float = 0.5) -> np.ndarray:
    """Map [0, 1] float array to [(0-mean)/std, (1-mean)/std].

    With the defaults this is the familiar [0,1] -> [-1,1] mapping.
    """
    return (array.astype(np.float32) - mean) / std


def preprocess_image(image: Image.Image, mean: float = 0.5, std: float = 0.5) -> torch.Tensor:
    """PIL image -> float tensor of shape (1, H, W) at native resolution.

    No resizing. No chunking. Height and width are whatever the crop is.
    """
    gray = to_grayscale(image)
    array = np.asarray(gray, dtype=np.float32) / 255.0
    array = normalize(array, mean=mean, std=std)
    return torch.from_numpy(array).unsqueeze(0)  # (1, H, W)


def preprocess_batch(
    images: list[Image.Image], mean: float = 0.5, std: float = 0.5
) -> torch.Tensor:
    """Stack images of identical size into (B, 1, H, W).

    Ragged batches must go through the bucketing collator instead; this helper is
    for the common case (evaluation of same-size crops, unit tests).
    """
    tensors = [preprocess_image(im, mean=mean, std=std) for im in images]
    return torch.stack(tensors, dim=0)
