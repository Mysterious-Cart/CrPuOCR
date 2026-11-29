"""Sanity-check a different patch size end to end (CPU, no GPU needed).

Confirms that changing model.patch_size still builds, still accepts the
transferred Netra decoder, and produces the token grid the survey predicted.
Run: python scripts/check_patch_size.py 8 16
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import importlib.util  # noqa: E402

import train as base  # noqa: E402

from crpuc.config import load_config  # noqa: E402
from crpuc.model.model import CrPuOCR  # noqa: E402

spec = importlib.util.spec_from_file_location("crtrain", ROOT / "scripts" / "train.py")
crtrain = importlib.util.module_from_spec(spec)
spec.loader.exec_module(crtrain)

CKPT = Path("D:/khmer-datasets/netra-runs/models/L10_5e5/best.pth")


def main() -> int:
    sizes = [int(a) for a in sys.argv[1:]] or [8, 16]
    for patch in sizes:
        cfg = load_config()
        cfg.model.patch_size = patch
        cfg.model.qk_norm = True
        model = CrPuOCR(cfg.model)
        n = crtrain.load_decoder_weights(model, CKPT, lambda s: None)
        x = torch.randn(1, 1, 200, 666)
        ids = torch.tensor([[2, 10, 11, 12, 3]])
        with torch.no_grad():
            mem = model.encode_image(x)
            logits = model([x], ids, torch.tensor([5]))
        print(f"patch {patch:2d}: params {sum(p.numel() for p in model.parameters()):,} "
              f"decoder tensors {n} memory {tuple(mem.shape)} "
              f"logits {tuple(logits.shape)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
