"""Time training steps at different (batch_tokens, attn_cap) pairs.

Reuses the real dataloader so the numbers include padding and bucketing. Each
combination gets its own loaders; the first `--skip` batches are discarded because
the sampler emits cost-sorted batches and we want representative ones.

Run (WSL):
  python scripts/bench_steps.py --init-decoder /mnt/d/.../L10_5e5/best.pth \
      --combos 16384:134217728,32768:536870912,65536:1073741824
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import train as base  # noqa: E402

from crpuc.config import load_config  # noqa: E402
from crpuc.data.manifest import read_manifest  # noqa: E402
from crpuc.model.model import CrPuOCR  # noqa: E402
from crpuc.tokenizer import ClusterTokenizer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/train_mix_local.tsv")
    ap.add_argument("--init-decoder", default="")
    ap.add_argument("--qk-norm", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--skip", type=int, default=15)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--combos", default="16384:134217728,32768:536870912,65536:1073741824")
    args = ap.parse_args()

    torch.manual_seed(0)
    dev = torch.device(args.device)
    cfg = load_config()
    cfg.model.qk_norm = args.qk_norm
    tok = ClusterTokenizer(ROOT / cfg.tokenizer["char2idx_json"])
    samples = read_manifest(ROOT / args.manifest)
    cache = ROOT / "runs" / "image_sizes_cache.json"
    log = lambda s: print(s, flush=True)  # noqa: E731

    model = CrPuOCR(cfg.model).to(dev)
    if args.init_decoder:
        base.load_decoder_weights(model, Path(args.init_decoder), log)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5)

    print(f"\nmodel {sum(p.numel() for p in model.parameters()):,} params  "
          f"qk_norm={args.qk_norm}  device={dev}")
    print(f"{'batch_tokens':>13}{'attn_cap':>12}{'lines/batch':>12}"
          f"{'tok/batch':>11}{'s/step':>9}{'lines/s':>10}{'tokens/s':>11}{'peak GB':>9}")

    for combo in args.combos.split(","):
        bt_s, cap_s = combo.split(":")
        bt, cap = int(bt_s), int(cap_s)
        ns = SimpleNamespace(batch_tokens=bt, attn_cap_elems=cap,
                             num_workers=args.workers, seed=1)
        loader, _, n_train, _ = base.build_dataloaders(
            cfg, ns, tok, samples, [], cache, lambda s: None)
        it = iter(loader)
        for _ in range(args.skip):
            next(it, None)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        n_lines = n_tokens = 0
        try:
            for i in range(args.warmup + args.steps):
                batch = next(it)
                if i == args.warmup:
                    torch.cuda.synchronize(dev)
                    t0 = time.time()
                opt.zero_grad(set_to_none=True)
                images = [x.to(dev, non_blocking=True) for x in batch["images"]]
                labels = batch["labels"].to(dev, non_blocking=True)
                lens = batch["label_lengths"].to(dev, non_blocking=True)
                logits = model(images, labels, lens)
                n_lines += labels.shape[0]
                n_tokens += int(labels.numel())
                # forward() aligns logits to labels[:, 1:] (teacher forcing)
                targets = labels[:, 1:]
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    targets.reshape(-1), ignore_index=0)
                loss.backward()
                opt.step()
            torch.cuda.synchronize(dev)
            dt = time.time() - t0
            peak = torch.cuda.max_memory_allocated(dev) / 1e9
            print(f"{bt:>13}{cap:>12}{n_lines / (args.warmup + args.steps):>12.1f}"
                  f"{n_tokens / (args.warmup + args.steps):>11.0f}{dt / args.steps:>9.2f}"
                  f"{n_lines / dt:>10.1f}{n_tokens / dt:>11.0f}{peak:>9.2f}", flush=True)
        except torch.cuda.OutOfMemoryError:
            peak = torch.cuda.max_memory_allocated(dev) / 1e9
            print(f"{bt:>13}{cap:>12}{'OOM':>12}{'':>11}{'':>9}{'':>10}{'':>11}{peak:>9.2f}",
                  flush=True)
            torch.cuda.empty_cache()
        del it, loader
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
