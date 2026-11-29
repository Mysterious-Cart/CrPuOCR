"""Evaluate a checkpoint on a manifest, including the two failure-mode strata.

Reports CER / WER / exact / coeng-survival overall, then CER grouped by source
line-height bucket. The height stratification is the measurement that matters for
this project: it is where the old 48px fixed-resize architecture failed, and it is
the number that must improve for CrPuOCR to replace it.

Usage:
    python scripts/eval.py --checkpoint runs/best.pth --manifest data/eval_khob.tsv
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from crpuc.config import load_config  # noqa: E402
from crpuc.data.manifest import read_manifest  # noqa: E402
from crpuc.metrics import aggregate, char_error_rate, coeng_survival  # noqa: E402
from crpuc.model.model import CrPuOCR  # noqa: E402
from crpuc.predictor import Predictor  # noqa: E402
from crpuc.preprocess import preprocess_image  # noqa: E402
from crpuc.tokenizer import ClusterTokenizer  # noqa: E402


def height_bucket(h: int) -> str:
    if h < 32:
        return "<32"
    if h < 48:
        return "32-47"
    if h < 64:
        return "48-63"
    if h < 96:
        return "64-95"
    return "96+"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--beam", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tok = ClusterTokenizer(ROOT / cfg.tokenizer["char2idx_json"])
    model = CrPuOCR(cfg.model)
    state = torch.load(args.checkpoint, map_location=args.device)
    model.load_state_dict(state.get("model_state_dict", state))
    predictor = Predictor(model, tok, device=args.device)

    samples = read_manifest(args.manifest)
    if args.limit:
        samples = samples[: args.limit]

    refs, hyps = [], []
    by_bucket: dict[str, list[tuple[str, str]]] = defaultdict(list)
    per_line = []

    for i, s in enumerate(samples, 1):
        with Image.open(s.image_path) as im:
            h = im.height
            image = preprocess_image(im)
        pred = predictor.predict(image, beam_width=args.beam)
        refs.append(s.text)
        hyps.append(pred)
        by_bucket[height_bucket(h)].append((s.text, pred))
        per_line.append(
            {
                "image": s.image_path,
                "ref": s.text,
                "pred": pred,
                "cer": char_error_rate(s.text, pred),
                "coeng": coeng_survival(s.text, pred),
                "height": h,
            }
        )
        if i % 100 == 0:
            print(f"  {i}/{len(samples)}")

    overall = aggregate(refs, hyps)
    print("\n=== overall ===")
    print(f"  CER   {overall.cer:.4f}")
    print(f"  WER   {overall.wer:.4f}")
    print(f"  exact {overall.exact:.4f}")
    print(f"  coeng {overall.coeng:.4f}")

    print("\n=== CER by source line height (the resolution failure-mode metric) ===")
    for bucket in sorted(by_bucket):
        pairs = by_bucket[bucket]
        m = aggregate([p[0] for p in pairs], [p[1] for p in pairs])
        print(f"  {bucket:>8}: n={m.n:>5}  CER={m.cer:.4f}  coeng={m.coeng:.4f}")

    out = ROOT / "runs" / "eval_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_line[0].keys()))
        w.writeheader()
        w.writerows(per_line)
    print(f"\nper-line results -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
