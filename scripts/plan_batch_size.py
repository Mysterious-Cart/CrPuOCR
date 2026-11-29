"""How large a batch can we actually run? Two limits interact.

1. `batch_tokens` — the token budget the sampler fills.
2. `attn_cap_elems` — AttentionCappedBatches splits any batch whose attention
   tensor would exceed this many elements (B x heads x T^2). With 8 heads and
   ~1,054-token lines that is 8 x 1,054^2 = 8.9M elements PER SAMPLE, so the cap
   binds long before the token budget does at large sizes.

This prints, for each (batch_tokens, attn_cap) combination, how many batches an
epoch becomes and how many lines land in a batch -- the ceiling in practice.

Run: python scripts/plan_batch_size.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(ROOT / "scripts"))
import train as base  # noqa: E402

from crpuc.data.collate import TokenBudgetBatchSampler  # noqa: E402
from crpuc.model.patchify import choose_downsample_factor, tokens_per_sample  # noqa: E402


def main() -> int:
    rows = list(csv.DictReader(
        open(ROOT / "data" / "train_mix_local.tsv", encoding="utf-8", newline=""),
        delimiter="\t"))
    sizes = [(int(r["height"]), int(r["width"])) for r in rows]
    toks = [tokens_per_sample(h, w, 8, choose_downsample_factor(h, w, 8, 2048, 16))
            for h, w in sizes]
    print(f"{len(sizes):,} lines, median {sorted(toks)[len(toks) // 2]} tokens/line")
    print()
    print(f"{'batch_tokens':>13}{'attn_cap':>12}{'batches':>9}{'lines/batch':>13}"
          f"{'max B':>7}{'tokens/batch':>14}")

    for bt in (16384, 32768, 65536, 98304):
        for cap_exp in (27, 29, 30):
            cap = 2 ** cap_exp
            inner = TokenBudgetBatchSampler(
                sizes, batch_tokens=bt, patch_size=8, max_tokens=2048,
                max_images=256, shuffle=False, seed=1)
            wrapped = base.AttentionCappedBatches(inner, toks, cap, 8)
            batches = list(wrapped)
            lens = [len(b) for b in batches]
            tok_per_batch = sum(sum(toks[i] for i in b) for b in batches) / max(1, len(batches))
            print(f"{bt:>13}{2 ** cap_exp:>12}{len(batches):>9}{sum(lens) / len(lens):>13.1f}"
                  f"{max(lens):>7}{tok_per_batch:>14.0f}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
