"""Measure what a whole A4 page costs at 300 DPI, for several token budgets.

The question this answers: can CrPuOCR take an entire page as one input? The token
budget (max_tokens_per_line) decides which merge factor gets picked, and the merge
factor decides how much detail survives. Trade-off we need numbers for:

    merge 1   -> 135,780 tokens  full detail, absurd cost
    merge 4   ->   8,393 tokens  ~2 px kept per token
    merge 8   ->   2,052 tokens  roughly our current line budget
    merge 16  ->     513 tokens  layout only, unreadable glyphs

Run on one GPU:
    python scripts/bench_page_tokens.py --device cuda:0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crpuc.config import load_config                    # noqa: E402
from crpuc.model.model import CrPuOCR                   # noqa: E402

PAGE_H, PAGE_W = 3508, 2480        # A4 at 300 DPI


def run_once(budget: int, device: str, train: bool) -> dict:
    cfg = load_config()
    cfg.model.max_tokens_per_line = budget
    cfg.model.patch_size = 8
    model = CrPuOCR(cfg.model).to(device)
    model.train(train)

    img = torch.randn(1, 1, PAGE_H, PAGE_W, device=device)
    if train:
        torch.cuda.reset_peak_memory_stats(device) if device.startswith("cuda") else None
        t0 = time.perf_counter()
        memory, mask = model.encode_batch(img)
        enc = time.perf_counter() - t0
        seq = memory.shape[-2] if memory.dim() == 3 else memory.shape[0]
        labels = torch.randint(4, 2000, (1, 40), device=device)
        out = model(images=img, labels=labels)
        total = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated(device) / 1e9 if device.startswith("cuda") else 0.0
        return {"budget": budget, "tokens": seq, "encode_s": enc, "step_s": total, "peak_gb": peak}
    else:
        with torch.no_grad():
            t0 = time.perf_counter()
            memory, _ = model.encode_batch(img)
            enc = time.perf_counter() - t0
        return {"budget": budget, "tokens": int(memory.shape[-2] if memory.dim() == 3 else memory.shape[0]), "encode_s": enc,
                "step_s": enc, "peak_gb": 0.0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--budgets", default="2048,4096,16384,200000")
    args = ap.parse_args()

    print(f"{'budget':>8} {'tokens':>9} {'enc_s':>8} {'step_s':>8} {'peak_GB':>8}  note")
    for b in [int(x) for x in args.budgets.split(",")]:
        try:
            r = run_once(b, args.device, train=True)
            print(f"{r['budget']:>8} {r['tokens']:>9} {r['encode_s']:>8.2f} "
                  f"{r['step_s']:>8.2f} {r['peak_gb']:>8.2f}  ok")
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"{b:>8} {'-':>9} {'-':>8} {'-':>8} {'OOM':>8}  out of memory")
        except Exception as e:                       # noqa: BLE001
            print(f"{b:>8} {'-':>9} {'-':>8} {'-':>8} {'-':>8}  {type(e).__name__}: {str(e)[:40]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
