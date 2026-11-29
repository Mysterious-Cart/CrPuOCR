"""Smoke verification: real param counts and an end-to-end pass on a real image."""

from __future__ import annotations

import glob
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Windows consoles default to cp1252 and cannot encode Khmer output.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
except Exception:  # noqa: BLE001
    pass

# Netra suppresses this too: float additive causal mask + bool padding mask is the
# documented, expected combination for this decoder.
warnings.filterwarnings("ignore", message=".*mismatched key_padding_mask and attn_mask.*")

import torch
from PIL import Image

from crpuc.config import load_config
from crpuc.model.model import CrPuOCR
from crpuc.predictor import Predictor
from crpuc.preprocess import preprocess_image
from crpuc.tokenizer import ClusterTokenizer


def main() -> int:
    cfg = load_config()
    model = CrPuOCR(cfg.model)
    total = sum(p.numel() for p in model.parameters())
    enc = sum(p.numel() for p in model.encoder.parameters())
    dec = sum(p.numel() for p in model.decoder.parameters())
    pat = sum(p.numel() for p in model.patchify.parameters())
    pos = sum(p.numel() for p in model.pos.parameters())
    print(f"params total={total:,} encoder={enc:,} decoder={dec:,} patchify={pat:,} pos={pos:,}")

    tok = ClusterTokenizer()
    print(
        f"vocab={len(tok)} specials pad={tok.pad_idx} unk={tok.unk_idx} "
        f"sos={tok.sos_idx} eos={tok.eos_idx}"
    )

    candidates = (
        glob.glob(r"D:\khmer-datasets\**\*.png", recursive=True)[:3]
        + glob.glob(r"D:\khmer-datasets\**\*.jpg", recursive=True)[:3]
    )
    print(f"found {len(candidates)} candidate images")
    for path in candidates[:3]:
        try:
            im = Image.open(path)
        except Exception as exc:  # noqa: BLE001
            print(f"  skip {path}: {exc}")
            continue
        t = preprocess_image(im)
        print(f"  {Path(path).name}: native {im.size} -> tensor {tuple(t.shape)}")
        with torch.no_grad():
            toks, h, w = model.patchify.forward_with_grid(t.unsqueeze(0))
        print(f"    tokens={tuple(toks.shape)} grid=({h},{w}) budget={cfg.model.max_tokens_per_line}")
        pred = Predictor(model, tok, device="cpu")
        out = pred.predict(t, max_len=12)
        print(f"    untrained decode ok -> {out!r}")
        break

    long_img = torch.randn(1, 48, 10000)
    with torch.no_grad():
        toks, h, w = model.patchify.forward_with_grid(long_img)
    print(f"10000px line -> tokens={tuple(toks.shape)} grid=({h},{w})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
