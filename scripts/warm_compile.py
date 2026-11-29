"""Pre-populate the torch.compile / Triton kernel cache.

Inductor compiles lazily on first use, so the first epoch of a fresh container spends
minutes compiling instead of training (and reports a nonsense epoch time). This runs
one real forward+backward at training shapes so the cache is already warm.

    python scripts/warm_compile.py --out /opt/torch-cache/.warm-stamp

Exit codes: 0 cache warm · 1 compilation unavailable (the trainer will fall back to
eager, so this is not fatal for the container, only for --compile).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from crpuc.config import load_config  # noqa: E402
from crpuc.model.model import CrPuOCR  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="stamp file written when the cache is warm")
    ap.add_argument("--patch-size", type=int, default=16)
    ap.add_argument("--enc-d-model", type=int, default=0)
    ap.add_argument("--enc-layers", type=int, default=0)
    ap.add_argument("--mode", default="default",
                    choices=["default", "reduce-overhead", "max-autotune"])
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("warm_compile: no CUDA device — nothing to warm")
        return 1

    cfg = load_config(REPO / "configs" / "config.yaml")
    if args.patch_size:
        cfg.model.patch_size = args.patch_size
    if args.enc_d_model:
        cfg.model.enc_d_model = args.enc_d_model
    if args.enc_layers:
        cfg.model.enc_layers = args.enc_layers

    device = torch.device(args.device)
    model = CrPuOCR(cfg.model).to(device).train()

    print(f"warm_compile: torch {torch.__version__}, patch {cfg.model.patch_size}, "
          f"mode {args.mode}", flush=True)
    try:
        compiled = torch.compile(model, mode=args.mode)
    except Exception as e:  # noqa: BLE001
        print(f"warm_compile: torch.compile unavailable: {type(e).__name__}: {e}")
        return 1

    # Representative shapes: 96 lines up to 32k label tokens is the real batch geometry.
    opt = torch.optim.AdamW(compiled.parameters(), lr=7e-5)
    t0 = time.time()
    # Grayscale input: patchify.proj is a [d, 1, p, p] conv, so 3-channel probes fail
    # inside F.conv2d and look like "torch.compile unavailable".
    ch = int(model.patchify.proj.weight.shape[1]) if hasattr(model, "patchify") else 1
    for step in range(args.steps):
        images = [torch.randn(ch, 64, 512, device=device) for _ in range(4)]
        labels = torch.randint(0, 1200, (4, 48), device=device)
        lengths = torch.full((4,), 48, device=device)
        logits = compiled(images, labels, lengths)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1),
            ignore_index=-100)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        print(f"  warm step {step + 1}/{args.steps}: loss={loss.item():.4f} "
              f"({time.time() - t0:.1f}s elapsed)", flush=True)

    # A second pass should hit the cache — that is the number that matters for training.
    t1 = time.time()
    images = [torch.randn(ch, 64, 512, device=device) for _ in range(4)]
    labels = torch.randint(0, 1200, (4, 48), device=device)
    lengths = torch.full((4,), 48, device=device)
    logits = compiled(images, labels, lengths)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100)
    loss.backward()
    print(f"warm_compile: cached step took {time.time() - t1:.3f}s", flush=True)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(f"warm: torch {torch.__version__} patch {cfg.model.patch_size} "
                                  f"mode {args.mode}\n", encoding="utf-8")
        print(f"warm_compile: stamp written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
