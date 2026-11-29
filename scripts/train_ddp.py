"""Distributed training (DDP + NCCL) — the WSL/Linux path for CrPuOCR.

Why this file exists
--------------------
On Windows the single-GPU trainer runs one card because PyTorch ships **no NCCL**
there (`is_nccl_available() == False`) and the gloo fallback segfaults when it has
to reduce CUDA tensors. `nn.DataParallel` works on Windows but it is one process
with a GIL and gather/scatter overhead: measured 1.6-1.9x on this model.

Under WSL2 the GPUs are visible to a Linux build of PyTorch, which *does* ship
NCCL, so real DDP is available: one process per GPU, gradients all-reduced
device-to-device. This script is a thin wrapper around the single-GPU trainer —
data loading, loss, LR schedule, validation and checkpointing are imported from
`train.py` so the two paths cannot drift.

Batching under DDP
------------------
Batches are produced by `TokenBudgetBatchSampler` (cost-sorted, then shuffled per
epoch) and sharded round-robin: rank r takes every world_size-th batch. Sharding
after sorting keeps each rank's batches comparable in cost, and the remainder is
dropped so every rank runs the same number of collective calls — otherwise the
job hangs in the final all-reduce.

Usage
-----
    torchrun --nproc_per_node=2 scripts/train_ddp.py [same flags as train.py]

Resume from a checkpoint (e.g. continue the 21k run onto the mixed corpus):
    CRPUOCR_RESUME=runs/FULL_21K/best.pth torchrun --nproc_per_node=2 ...

Only rank 0 writes logs, checkpoints and runs validation; other ranks wait at a
barrier. The teacher-forced dev CER is the checkpoint criterion (same as train.py).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from torch.nn.parallel import DistributedDataParallel as DDP  # noqa: E402

import train as base  # noqa: E402  (single-GPU trainer: helpers reused verbatim)
from crpuc.config import load_config  # noqa: E402
from crpuc.data.manifest import read_manifest  # noqa: E402
from crpuc.model.model import CrPuOCR  # noqa: E402
from crpuc.tokenizer import ClusterTokenizer  # noqa: E402


def _xattn_weights(model) -> list[torch.Tensor]:
    """Fused in_proj weight of each decoder layer's cross-attention, detached."""
    return [
        layer.multihead_attn.in_proj_weight.detach().clone()
        for layer in model.decoder.decoder.layers
    ]


def _xattn_drift(model, reference: list[torch.Tensor]) -> list[float]:
    """Per-layer relative drift ||w - w_ref|| / ||w_ref||, in percent.

    Cross-attention is the only decoder component that must map *our* memory into
    something usable, and it is where the measured runaway happened: 344% and 564%
    drift by the epoch the run collapsed, against 4.7% for the token embedding.
    Watching it per epoch turns an 8-epoch mystery into a monotone number.
    """
    out = []
    for layer, ref in zip(model.decoder.decoder.layers, reference):
        w = layer.multihead_attn.in_proj_weight
        out.append(100.0 * (w - ref).norm().item() / ref.norm().item())
    return out


def _dist_env() -> tuple[int, int, int]:
    if "RANK" not in os.environ:
        raise SystemExit(
            "launch me with torchrun, e.g. torchrun --nproc_per_node=2 scripts/train_ddp.py"
        )
    return (
        int(os.environ["RANK"]),
        int(os.environ["WORLD_SIZE"]),
        int(os.environ.get("LOCAL_RANK", os.environ["RANK"])),
    )


class TrainProxy:
    """Let the shared trainer treat a DDP model like a plain one.

    ``train_one_epoch`` calls the model, calls ``.train()`` and reads
    ``.patchify.truncated``. ``DistributedDataParallel`` does not forward attribute
    access to the wrapped module, so a bare DDP object raises AttributeError on
    ``.patchify``. This proxy routes calls through DDP (so gradients are
    all-reduced) and everything else to the underlying module.
    """

    def __init__(self, ddp: DDP, inner: torch.nn.Module) -> None:
        object.__setattr__(self, "_ddp", ddp)
        object.__setattr__(self, "_inner", inner)

    def __call__(self, *args, **kwargs):
        return self._ddp(*args, **kwargs)

    def train(self):
        self._ddp.train()
        self._inner.train()
        return self

    def eval(self):
        self._inner.eval()
        return self

    def parameters(self):
        return self._ddp.parameters()

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_inner"), name)


def main() -> int:
    rank, world, local_rank = _dist_env()
    args = base.parse_args()
    cfg = load_config(args.config)
    # These flag overrides live here because train.py:main applies them in its own
    # body, which the DDP entry point never executes -- that omission meant every DDP
    # run silently ignored --qk-norm while logging it as enabled.
    if getattr(args, "qk_norm", False):
        cfg.model.qk_norm = True
    if getattr(args, "patch_size", 0):
        cfg.model.patch_size = int(args.patch_size)
    if getattr(args, "max_images", 0):
        cfg.train.max_batch_images = int(args.max_images)

    # ---- config defaults (same resolution order as train.py:main) ----
    epochs = args.epochs if args.epochs is not None else cfg.train.epochs
    args.batch_tokens = args.batch_tokens or cfg.train.batch_tokens
    args.seed = args.seed if args.seed is not None else cfg.train.seed
    args.num_workers = (
        args.num_workers if args.num_workers is not None else cfg.data.num_workers
    )
    base_lr = args.lr if args.lr is not None else cfg.train.base_lr
    min_lr, warmup = cfg.train.min_lr, cfg.train.warmup_epochs
    if getattr(args, "warmup_epochs", None) is not None:
        warmup = args.warmup_epochs

    resume = os.environ.get("CRPUOCR_RESUME", "").strip()

    dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    use_bf16 = cfg.train.precision == "bf16"

    train_manifest = Path(args.train_manifest or cfg.data.train_manifest)
    if not train_manifest.is_absolute():
        train_manifest = base.ROOT / train_manifest
    dev_manifest = Path(args.dev_manifest or cfg.data.dev_manifest)
    if not dev_manifest.is_absolute():
        dev_manifest = base.ROOT / dev_manifest

    out_dir = Path(args.out_dir) if args.out_dir else base.ROOT / "runs" / (
        "ddp_" + time.strftime("%Y%m%d_%H%M%S")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    # Single-flight guard: a second concurrent launch silently doubles GPU use and
    # leaks CUDA contexts when one is killed, which is how two DDP jobs ended up
    # fighting over the same two cards. Rank 0 owns the lock.
    lock = out_dir / ".running"
    if rank == 0:
        if lock.exists():
            other = lock.read_text().strip()
            # A bare os.kill(pid, 0) check is not enough: PIDs are recycled, so a
            # stale lock can point at an unrelated live process. Confirm the PID is
            # actually a trainer before refusing to start.
            alive = False
            if other.isdigit():
                try:
                    cmdline = Path(f"/proc/{other}/cmdline").read_bytes().decode(errors="ignore")
                    alive = "train_ddp.py" in cmdline
                except (OSError, ValueError):
                    alive = False
            if alive:
                raise SystemExit(f"another run holds {lock} (pid {other}); refusing to start")
            print(f"stale lock from pid {other} ignored", flush=True)
        lock.write_text(str(os.getpid()))
    log = base.Logger(out_dir / "train.log") if rank == 0 else (lambda _m: None)

    log(f"CrPuOCR DDP | world={world} rank={rank} device={device} bf16={use_bf16} "
        f"epochs={epochs}")
    log(f"  train={train_manifest}")
    log(f"  dev={dev_manifest} limit={args.limit or 'all'} resume={resume or 'none'}")
    log(f"  batch_tokens={args.batch_tokens} per rank, lr={base_lr} "
        f"(warmup {warmup} + cosine)")
    log("  NCCL process group initialised; batches sharded round-robin per rank")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    tok = ClusterTokenizer(base.ROOT / cfg.tokenizer["char2idx_json"])
    train_samples = read_manifest(train_manifest)
    val_samples = read_manifest(dev_manifest)
    if args.limit:
        train_samples = train_samples[: args.limit]
        val_samples = val_samples[: args.limit]

    model = CrPuOCR(cfg.model).to(device)

    # Decoder transfer comes BEFORE the resume block, so a full resume overrides it.
    if getattr(args, "init_decoder", None):
        base.load_decoder_weights(model, args.init_decoder, log)
    if getattr(args, "freeze_decoder", False):
        if not getattr(args, "init_decoder", None):
            log("  WARNING --freeze-decoder without --init-decoder freezes a random decoder")
        base.freeze_decoder(model, log)

    start_epoch = 0
    if resume:
        state = torch.load(resume, map_location=device, weights_only=False)
        sd = state.get("model_state_dict", state)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            log(f"  WARNING resume: missing={missing[:4]} unexpected={unexpected[:4]}")
        start_cer = state.get("val_cer")
        # Continue the same timeline: the LR schedule is indexed by the ABSOLUTE
        # epoch, so resuming at epoch k picks up exactly where the cosine was.
        start_epoch = int(state.get("epoch", 0) or 0)
        log(f"  resumed from {resume}: epoch={start_epoch} val_cer={start_cer} "
            f"optimizer_state={'yes' if 'optimizer_state_dict' in state else 'no'}")

    # find_unused_parameters=True is required: the width-merge stages are applied
    # conditionally (factor 1 uses none, factor 16 uses all four), so a batch of
    # short lines leaves the deeper stages without gradients and DDP aborts the
    # next reduction otherwise.
    ddp_model = DDP(
        model, device_ids=[local_rank], output_device=local_rank,
        find_unused_parameters=True,
    )
    # Differential LR: a warm-started decoder keeps its Khmer prior only if it is not
    # shoved as hard as the randomly initialised pixel path. Frozen params never reach
    # the optimizer.
    dec_scale = (
        float(getattr(args, "decoder_lr_scale", 1.0))
        if getattr(args, "init_decoder", None) else 1.0
    )
    dec_ids = {id(prm) for prm in model.decoder.parameters()}
    xattn_scale = float(getattr(args, "xattn_lr_scale", 1.0) or 1.0)
    # Cross-attention is the component that ran away (344%/564% weight drift while the
    # token embedding moved 4.7%), so it gets the slowest rate of all.
    xattn_ids = {
        id(p) for layer in model.decoder.decoder.layers
        for p in layer.multihead_attn.parameters()
    }
    pixel = [p for p in ddp_model.parameters() if p.requires_grad and id(p) not in dec_ids]
    dec_rest = [p for p in model.decoder.parameters() if p.requires_grad and id(p) not in xattn_ids]
    dec_xattn = [p for p in model.decoder.parameters() if p.requires_grad and id(p) in xattn_ids]
    groups = [
        {"params": pixel, "lr": base_lr},
        {"params": dec_rest, "lr": base_lr * dec_scale},
        {"params": dec_xattn, "lr": base_lr * dec_scale * xattn_scale},
    ]
    optimizer = torch.optim.AdamW(groups, lr=base_lr)
    log(f"  lr groups: pixel {base_lr:g} · decoder {base_lr * dec_scale:g} · "
        f"cross-attn {base_lr * dec_scale * xattn_scale:g} (x{xattn_scale:g})")
    if resume and "optimizer_state_dict" in locals().get("state", {}):
        optimizer.load_state_dict(state["optimizer_state_dict"])

    # Train loader is sharded per rank; the dev loader stays whole and only rank 0
    # consumes it (a 3k-line teacher-forced pass costs ~30 s, cheaper than a
    # collective-heavy sharded evaluation).
    train_loader, _, n_train, _ = base.build_dataloaders(
        cfg, args, tok, train_samples, val_samples,
        cache_path=base.ROOT / "runs" / "image_sizes_cache.json",
        log=log, shard=(rank, world),
    )
    val_loader, _, _, n_val = base.build_dataloaders(
        cfg, args, tok, val_samples, val_samples,
        cache_path=base.ROOT / "runs" / "image_sizes_cache.json",
        log=log, shard=None,
    )
    log(f"  train lines total={n_train} dev={n_val} batches/rank≈{len(train_loader)}")

    # Greedy CER is the metric that actually decides whether the model works; TF CER
    # can look fine while free-running output is nonsense. It is slow, so sample it
    # periodically rather than every epoch.
    mean = float((cfg.preprocess or {}).get("normalize_mean", 0.5))
    std = float((cfg.preprocess or {}).get("normalize_std", 0.5))
    greedy_every = 5
    # Baseline for the cross-attention drift monitor: the weights as initialised (from
    # the transfer or the resumed checkpoint). Growth beyond a few hundred percent is
    # the signature of the collapse diagnosed on the earlier run.
    xattn_ref = _xattn_weights(model)
    xattn_abort = float(getattr(args, "abort_on_xattn_drift", 0) or 0)
    run_state = {"abort": False}
    best_greedy = float("inf")
    # Seed the best-so-far from the resumed checkpoint, otherwise the first epoch
    # after a resume always counts as an improvement and clobbers best.pth with a
    # worse model (observed: 57.62% overwriting a 56.76% best).
    best = float("inf")
    if resume:
        try:
            best = float(state.get("val_cer") or float("inf"))
        except (TypeError, ValueError):
            best = float("inf")
    stale = 0
    for epoch in range(start_epoch, epochs):
        lr = base.lr_at(epoch, epochs, base_lr, min_lr, warmup)
        for g in optimizer.param_groups:
            g["lr"] = lr
        if hasattr(train_loader.batch_sampler, "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)

        t0 = time.perf_counter()
        loss, lines, trunc = base.train_one_epoch(
            TrainProxy(ddp_model, model), train_loader, optimizer, device,
            cfg.train.grad_clip_norm, use_bf16,
            cfg.model.pad_id, log, args.log_every,
        )
        # Rank-local counters summed across ranks: the loss denominator and the
        # truncation count are both per-rank otherwise, and rank 0 would report
        # only its own shard.
        stats = torch.tensor(
            [loss, float(lines), float(trunc), float(n_train)],
            dtype=torch.float64, device=device,
        )
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        # loss was a weighted mean of this rank's shard; re-derive the global mean
        # by weighting with the share of lines seen.
        seen = stats[1].item()
        g_loss = (loss * lines / seen) if seen else float("nan")
        g_trunc_pct = 100.0 * stats[2].item() / max(1.0, stats[1].item())
        dt = time.perf_counter() - t0

        if rank == 0:
            log(f"  rank0 local loss={loss:.4f} | global lines/epoch={seen:.0f} "
                f"({dt:.0f}s, {seen / max(dt, 1e-6):.0f} lines/s)")
            if g_trunc_pct > 2.0:
                log(f"  WARNING: {g_trunc_pct:.2f}% of lines exceeded the token budget")
            cer, _, _ = base.evaluate_teacher_forced(
                model, val_loader, tok, device, use_bf16
            )
            improved = cer < best
            best = min(best, cer)
            stale = 0 if improved else stale + 1
            g_txt = ""
            drift = _xattn_drift(model, xattn_ref)
            drift_txt = " xattn=" + "/".join(f"{d:.0f}%" for d in drift)
            if xattn_abort and max(drift) > xattn_abort:
                log(f"  WARNING: cross-attention drifted {max(drift):.0f}% "
                    f"(limit {xattn_abort:.0f}%) -- the runaway signature; stopping")
                run_state["abort"] = True
            if greedy_every and (epoch + 1) % greedy_every == 0:
                g_cer, _ = base.evaluate_greedy(
                    model, val_samples[:40], tok, device, use_bf16, 40, mean, std,
                    args.attn_cap_elems,
                )
                best_greedy = min(best_greedy, g_cer)
                g_txt = f" greedy={g_cer:.4f}"
            log(f"epoch {epoch + 1}/{epochs} loss={g_loss:.4f} te_cer={cer:.4f}"
                f"{g_txt} lr={lr:.2e} {dt:.0f}s trunc={g_trunc_pct:.2f}%{drift_txt}"
                + (" *best*" if improved else ""))
            payload = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": {
                    "model": base.asdict(cfg.model),
                    "train": base.asdict(cfg.train),
                    "tokenizer": cfg.tokenizer,
                },
                "epoch": epoch + 1,
                "val_cer": cer,
            }
            # One file per epoch so any point can be resumed from; best/last stay
            # for compatibility with the earlier runs. 67 MB each (~3.4 GB per 50
            # epochs) and removing them is safe: only the newest are needed.
            torch.save(payload, out_dir / f"epoch_{epoch + 1:03d}.pth")
            torch.save(payload, out_dir / "last.pth")
            if improved:
                torch.save(payload, out_dir / "best.pth")
        dist.barrier()

        # Coordinated stop: only rank 0 measures drift, so the decision must be
        # broadcast or the other rank waits at the next barrier forever.
        abort_flag = torch.tensor(
            [1.0 if run_state["abort"] else 0.0], device=device
        )
        dist.all_reduce(abort_flag, op=dist.ReduceOp.MAX)
        if abort_flag.item() > 0:
            break

        if cfg.train.early_stop_patience and stale >= cfg.train.early_stop_patience:
            if rank == 0:
                log(f"no improvement for {stale} epochs: stopping early")
            break

    if rank == 0:
        log(f"done. best teacher-forced CER={best:.4f} | outputs in {out_dir}")
        lock.unlink(missing_ok=True)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
