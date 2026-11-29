"""Find the largest batch a GPU actually holds, instead of guessing.

The trainer bounds memory two ways: a token budget (`--batch-tokens`, plus
`--max-images`) and an attention cap (`--attn-cap-elems`, which SPLITS any batch whose
B x heads x T^2 area overflows). The cap silently defeats the other two: at 8 heads a
128M cap splits a 512-token batch at ~64 images no matter what --max-images says.

This sweeps (tokens, images) with the cap disabled, so each row is the memory of one
whole batch. Pick the largest row that fits with ~10-15% headroom, then set the cap so
it does not split that batch:

    attn_cap ~= images * heads * T^2        (T = average line length in tokens)

    python scripts/fit_batch.py --patch-size 16 --device cuda:0
    python scripts/fit_batch.py --tokens 24576 49152 65536 --images 96 160 256 384
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from crpuc.config import load_config  # noqa: E402
from crpuc.model.model import CrPuOCR  # noqa: E402


def one_step(model, opt, device, channels: int, n_images: int, tokens_per_image: int,
             patch_size: int, use_bf16: bool) -> float:
    """Forward+backward at this geometry; returns seconds for the step.

    Image size is derived from the token budget: a line covering `tokens_per_image`
    patch tokens at patch `p` needs (tokens * p * p) pixels. Without this the sweep
    reports the same memory for every --batch-tokens, which is useless.
    """
    rows = 2                                   # 2 patch rows tall, like a text line
    width_px = max(patch_size * 2, (tokens_per_image // rows) * patch_size)
    images = [torch.randn(channels, rows * patch_size, width_px, device=device)
              for _ in range(n_images)]
    seq = 80                                   # real labels average ~50-60 characters
    labels = torch.randint(0, 1200, (n_images, seq), device=device)
    lengths = torch.full((n_images,), seq, device=device)
    t0 = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        logits = model(images, labels, lengths)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1),
            ignore_index=-100)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    return time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, nargs="+",
                    default=[12288, 24576, 49152, 65536, 98304])
    ap.add_argument("--images", type=int, nargs="+", default=[64, 160, 320, 512])
    ap.add_argument("--tokens-per-line", type=int, default=512,
                    help="average patch tokens per line (T); sets the attention shape")
    ap.add_argument("--patch-size", type=int, default=16)
    ap.add_argument("--enc-d-model", type=int, default=0)
    ap.add_argument("--enc-layers", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--headroom", type=float, default=0.85)
    ap.add_argument("--bf16", action="store_true", default=True)
    args = ap.parse_args()

    device = torch.device(args.device)
    name = torch.cuda.get_device_name(device)
    total = torch.cuda.get_device_properties(device).total_memory / 2**30
    print(f"{name}: {total:.1f} GiB | patch {args.patch_size} | "
          f"| bf16={args.bf16}")

    cfg = load_config(REPO / "configs" / "config.yaml")
    if args.patch_size:
        cfg.model.patch_size = args.patch_size
    if args.enc_d_model:
        cfg.model.enc_d_model = args.enc_d_model
    if args.enc_layers:
        cfg.model.enc_layers = args.enc_layers

    print(f"\n{'tokens':>8} {'images':>7} {'peak GiB':>9} {'s/step':>7} {'s/1000 img':>11}  verdict")
    best = None
    for nt in args.tokens:
        for ni in args.images:
            torch.cuda.empty_cache(); gc.collect()
            torch.cuda.reset_peak_memory_stats(device)
            model = CrPuOCR(cfg.model).to(device).train()
            inner = getattr(model, "patchify", None)
            ch = int(inner.proj.weight.shape[1]) if inner is not None else 1
            opt = torch.optim.AdamW(model.parameters(), lr=7e-5, fused=True)
            try:
                secs = 0.0
                for _ in range(args.steps):
                    tpi = max(32, nt // max(1, ni))   # tokens per image in this config
                    secs = one_step(model, opt, device, ch, ni, tpi,
                                    args.patch_size, args.bf16)
                peak = torch.cuda.max_memory_allocated(device) / 2**30
                verdict = "fits" if peak <= total * args.headroom else "tight"
                if peak <= total * args.headroom:
                    best = (nt, ni, peak, secs)
                print(f"{nt:>8} {ni:>7} {peak:>9.2f} {secs:>7.3f} "
                      f"{secs / ni * 1000:>11.1f}  {verdict}")
            except torch.OutOfMemoryError:
                print(f"{nt:>8} {ni:>7} {'OOM':>9} {'-':>7} {'-':>11}  too big")
            finally:
                del model, opt
                torch.cuda.empty_cache(); gc.collect()

    if best:
        nt, ni, peak, secs = best
        tpi = max(32, nt // max(1, ni))
        t2 = tpi ** 2
        print(f"\nlargest that fits ({args.headroom:.0%} of {total:.1f} GiB): "
              f"--batch-tokens {nt} --max-images {ni}  (peak {peak:.2f} GiB)")
        print(f"attn cap so it is NOT split: >= {ni} * {cfg.model.nhead} * {t2} = "
              f"{ni * cfg.model.nhead * t2}")
    else:
        print("\nnothing fit — lower --images or --tokens-per-line")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
