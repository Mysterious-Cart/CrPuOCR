"""What changing the patch size does to our corpus, measured rather than guessed.

For each patch size, report the token count per line (before and after the width
merge the budget picks), how often each merge factor is chosen, and the relative
encoder cost. Attention is O(T^2), feed-forward is O(T), so the cost model is
   cost(T) ≈ alpha * T^2 + beta * T
with beta/alpha taken from the current model (d=384, 6 layers, FF 1024).

Run: python scripts/patch_size_survey.py
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from crpuc.model.patchify import (  # noqa: E402
    choose_downsample_factor,
    token_grid,
    tokens_per_sample,
)

MAX_TOKENS, MAX_FACTOR = 2048, 16
D_MODEL, N_LAYER, FF = 384, 6, 1024


def encoder_cost(tokens: float, patch: int) -> float:
    """Rough FLOP proxy: attention T^2*d + FFN T*d*FF, summed over layers.

    The patch embedding conv is O(H*W*d) and is negligible for both sizes, so it
    is ignored.
    """
    attn = tokens * tokens * D_MODEL * 4
    ffn = tokens * D_MODEL * FF * 2
    return N_LAYER * (attn + ffn)


def main() -> int:
    rows = list(csv.DictReader(
        open(ROOT / "data" / "train_mix.tsv", encoding="utf-8", newline=""),
        delimiter="\t"))
    sizes = [(int(r["height"]), int(r["width"])) for r in rows]
    real = [s for s, r in zip(sizes, rows) if not r.get("source", "").strip()]

    print(f"{len(sizes):,} lines ({len(real):,} real)\n")
    baseline_cost = None
    for patch in (8, 12, 16):
        toks, factors = [], []
        for h, w in sizes:
            f = choose_downsample_factor(h, w, patch, MAX_TOKENS, MAX_FACTOR)
            toks.append(tokens_per_sample(h, w, patch, f))
            factors.append(int(f))
        toks_sorted = sorted(toks)
        med = toks_sorted[len(toks_sorted) // 2]
        p90 = toks_sorted[int(len(toks_sorted) * 0.9)]
        total = sum(toks)
        cost = sum(encoder_cost(t, patch) for t in toks)
        if baseline_cost is None:
            baseline_cost = cost
        fdist = {f: factors.count(f) for f in sorted(set(factors))}
        print(f"patch {patch:2d}: tokens/line median {med:5d}  p90 {p90:5d}  "
              f"total {total / 1e6:5.2f}M")
        print(f"           merge factors {fdist}")
        print(f"           encoder cost {cost / 1e12:7.2f} TFLOP-proxy  "
              f"({cost / baseline_cost:5.2f}x of patch 8)\n")

    print("token grid examples (rows x cols before -> after the chosen merge):")
    for name, (h, w) in (("short", (52, 126)), ("median", (200, 666)), ("long", (392, 1218))):
        line = f"  {name:7s} {w}x{h}: "
        for patch in (8, 16):
            r, c = token_grid(h, w, patch)
            f = int(choose_downsample_factor(h, w, patch, MAX_TOKENS, MAX_FACTOR))
            line += f"p{patch} {r}x{c}->{r}x{math.ceil(c / f)} (f{f})   "
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
