"""CrPuOCR training script (design spec §6).

Design decisions, and why:

* **Token-budget batching** — batches are filled up to `batch_tokens` (not a fixed
  image count) via `TokenBudgetBatchSampler`, because at native resolution the
  attention cost scales with tokens, not images. Per-sample (H, W) are computed
  once and cached to a JSON file so repeat runs skip ~20k image opens.
* **Loss** — teacher-forced cross-entropy over the 2101-entry cluster vocab,
  `ignore_index=pad_id(0)`, on the logits `forward()` aligns to `labels[:, 1:]`.
* **Precision** — bf16 `torch.autocast` on CUDA; no GradScaler (bf16 has the
  same exponent range as fp32).
* **Schedule** — linear warmup for `warmup_epochs`, then cosine decay to
  `min_lr`, applied per epoch (`lr_at`), matching the retired staged-cyclic
  schedule in Netra.
* **Validation** — every epoch reports (1) TEACHER-FORCED CER over the whole dev
  manifest (argmax over teacher-forced logits vs reference tokens; this is the
  best-checkpoint criterion because it is cheap) and (2) a real greedy-decode
  CER on a small subset (`--val-decode-lines`, default 30), batched for speed.
* **Truncation accounting** (spec §7) — the `PatchTokenizer.truncated` counter
  delta is reported per epoch as % of lines seen; >2% warns (raise the budget).
* **Single GPU only** — DDP is broken on Windows; bf16 autocast.
* Ladder: 100-line overfit smoke (`--smoke`, which evaluates on the train lines
  themselves) → pilot → full run. Early stop on `early_stop_patience` (0=off).

Usage:
    python scripts/train.py --smoke --limit 100 --epochs 60
    python scripts/train.py --limit 500 --epochs 2
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import random
import sys
import time
from types import SimpleNamespace
from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import os

# Varying (B, T) shapes fragment the caching allocator badly; expandable
# segments keep long-line batches from OOMing a 16 GB GPU. Must be set before
# torch is imported; ignored gracefully where unsupported.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from crpuc.config import Config, load_config  # noqa: E402
from crpuc.data.collate import TokenBudgetBatchSampler  # noqa: E402
from crpuc.data.manifest import LineSample, ManifestDataset, read_manifest  # noqa: E402
from crpuc.metrics import aggregate  # noqa: E402
from crpuc.model.model import CrPuOCR  # noqa: E402
from crpuc.model.patchify import choose_downsample_factor, tokens_per_sample  # noqa: E402
from crpuc.preprocess import preprocess_image  # noqa: E402
from crpuc.tokenizer import ClusterTokenizer  # noqa: E402


def sample_token_count(h: int, w: int, cfg: Config) -> int:
    """Tokens a sample yields at the model's chosen merge factor (capped)."""
    factor = choose_downsample_factor(
        h, w, cfg.model.patch_size, cfg.model.max_tokens_per_line, cfg.model.max_factor
    )
    return min(
        tokens_per_sample(h, w, cfg.model.patch_size, factor),
        cfg.model.max_tokens_per_line,
    )


# --------------------------------------------------------------------- logging


class Logger:
    """Prints to stdout (flush=True) and appends to out_dir/train.log."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str) -> None:
        print(msg, flush=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")


def log_skip(log: Logger, path: str, err: Exception, state: dict) -> None:
    state["skipped"] = state.get("skipped", 0) + 1
    if state["skipped"] <= 5:
        log(f"  WARNING: skipping unreadable image {path}: {err}")


# ------------------------------------------------------------- data & batching


class SafeLineDataset(ManifestDataset):
    """ManifestDataset that returns None for unreadable images instead of raising."""

    def __init__(self, samples: list[LineSample], log: Logger, **kwargs) -> None:
        super().__init__(samples, verify_exists=False, **kwargs)
        self._log = log
        self._state: dict = {}

    def __getitem__(self, idx: int):
        try:
            return super().__getitem__(idx)
        except Exception as e:  # noqa: BLE001 — never crash a run (spec §7)
            log_skip(self._log, self.samples[idx].image_path, e, self._state)
            return None


def collate_filtered(batch: list, tokenizer: ClusterTokenizer):
    """Filter unreadable samples, then collate to the `collate_lines` contract.

    Label padding is done here rather than via `collate_lines`/`pad_tokens`:
    `pad_tokens` assumes (T_i, D) tensors, so on 1-D id tensors it builds an
    (N, max_len, L0) tensor and the assignment fails (repo bug, reported; this
    script may not modify crpuc/). Same output keys as `collate_lines`.
    """
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    images = [b[0] for b in batch]
    paths = [b[2] for b in batch]
    ids = [torch.tensor(tokenizer.encode(b[1]), dtype=torch.long) for b in batch]
    lengths = torch.tensor([t.numel() for t in ids], dtype=torch.long)
    labels = torch.full((len(ids), int(lengths.max())), tokenizer.pad_idx, dtype=torch.long)
    for i, t in enumerate(ids):
        labels[i, : t.numel()] = t
    return {"images": images, "labels": labels, "label_lengths": lengths, "paths": paths}


def load_sizes(
    samples: list[LineSample], cache_path: Path, log: Logger
) -> tuple[list[LineSample], list[tuple[int, int]]]:
    """Per-sample (H, W), cached in a JSON so repeat runs skip image opens.

    Unreadable files are dropped with a logged warning (spec §7: never crash).
    """
    cache: dict[str, list[int]] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    kept: list[LineSample] = []
    sizes: list[tuple[int, int]] = []
    state: dict = {}
    new_entries = 0
    for s in samples:
        # Key on the manifest string, not Path(...).resolve(): on WSL the images
        # live on /mnt/d (9p) and realpath() costs a syscall per component for all
        # 100k+ samples, which stalled loader construction for minutes.
        key = str(s.image_path)
        hit = cache.get(key)
        if hit is None:
            try:
                with Image.open(s.image_path) as im:
                    hit = [im.height, im.width]
                cache[key] = hit
                new_entries += 1
            except Exception as e:  # noqa: BLE001
                log_skip(log, s.image_path, e, state)
                continue
        kept.append(s)
        sizes.append((hit[0], hit[1]))
    if new_entries:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
    if state.get("skipped"):
        log(f"  skipped {state['skipped']} unreadable images total")
    log(f"  sizes: {len(kept)} readable ({new_entries} newly measured, cache={cache_path.name})")
    return kept, sizes


class AttentionCappedBatches:
    """Split batches whose B x heads x T^2 attention area exceeds a cap.

    The token budget bounds sum(B x T) per batch, but attention memory scales
    with B x T^2: a batch of a few very long lines can still blow up attention
    memory (this OOMed a 16 GB GPU on ~2k-token lines). The cap splits only the
    extreme batches; ordinary batches pass through unchanged.
    """

    def __init__(
        self,
        inner: TokenBudgetBatchSampler,
        tokens: list[int],
        cap_elements: int,
        heads: int,
    ) -> None:
        self.inner = inner
        self.tokens = tokens  # per-sample token count, aligned with sizes
        self.cap = cap_elements
        self.heads = heads

    def set_epoch(self, epoch: int) -> None:
        self.inner.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self.inner)  # upper bound; a few batches split further

    def __iter__(self):
        for batch in self.inner:
            t_max = max(self.tokens[i] for i in batch)
            max_b = max(1, self.cap // (self.heads * t_max * t_max))
            for k in range(0, len(batch), max_b):
                yield batch[k : k + max_b]


def build_dataloaders(
    cfg: Config,
    args: argparse.Namespace,
    tok: ClusterTokenizer,
    train_samples: list[LineSample],
    val_samples: list[LineSample],
    cache_path: Path,
    log: Logger,
    shard: tuple[int, int] | None = None,
) -> tuple[DataLoader, DataLoader, int, int]:
    """Build train/val loaders.

    ``shard=(rank, world_size)`` keeps every world_size-th batch on this rank. The
    batch list is already cost-sorted, so round-robin sharding preserves bucketing
    and makes each rank's work comparable (used by the DDP trainer; ignored here).
    """
    mean = float((cfg.preprocess or {}).get("normalize_mean", 0.5))
    std = float((cfg.preprocess or {}).get("normalize_std", 0.5))

    class ShardedBatches:
        """Round-robin batch shard that drops the remainder.

        DDP all-reduces once per step, so every rank MUST run the same number of
        steps or the job hangs in the last collective. The remainder is dropped
        rather than handed to rank 0.
        """

        def __init__(self, inner, rank: int, world: int) -> None:
            self.inner, self.rank, self.world = inner, rank, world
            self.epoch = getattr(inner, "epoch", 0)

        def __iter__(self):
            items = list(self.inner)
            usable = len(items) - (len(items) % self.world)
            return iter([b for i, b in enumerate(items[:usable]) if i % self.world == self.rank])

        def __len__(self) -> int:
            return max(1, len(list(self.inner)) // self.world)

        def set_epoch(self, epoch: int) -> None:
            self.epoch = epoch
            if hasattr(self.inner, "set_epoch"):
                self.inner.set_epoch(epoch)

    def make(samples: list[LineSample], shuffle: bool, seed: int) -> tuple[DataLoader, int]:
        kept, sizes = load_sizes(samples, cache_path, log)
        ds = SafeLineDataset(kept, log=log, tokenizer=None, mean=mean, std=std)
        sampler = TokenBudgetBatchSampler(
            sizes,
            batch_tokens=args.batch_tokens,
            patch_size=cfg.model.patch_size,
            max_tokens=cfg.model.max_tokens_per_line,
            max_images=cfg.train.max_batch_images,
            shuffle=shuffle,
            seed=seed,
        )
        # NOTE: the sampler sizes batches with the *conservative* default
        # max_factor=8; the model itself uses max_factor=16, so batches for the
        # longest lines are slightly smaller than strictly necessary (safe side).
        per_sample_tokens = [sample_token_count(h, w, cfg) for h, w in sizes]
        batch_sampler = AttentionCappedBatches(
            sampler, per_sample_tokens, args.attn_cap_elems, cfg.model.nhead
        )
        if shard is not None:
            batch_sampler = ShardedBatches(batch_sampler, shard[0], shard[1])
        loader = DataLoader(
            ds,
            batch_sampler=batch_sampler,
            collate_fn=partial(collate_filtered, tokenizer=tok),
            num_workers=args.num_workers,
            persistent_workers=args.num_workers > 0,
        )
        return loader, len(kept)

    train_loader, n_train = make(train_samples, shuffle=True, seed=args.seed)
    val_loader, n_val = make(val_samples, shuffle=False, seed=args.seed)
    return train_loader, val_loader, n_train, n_val


# ------------------------------------------------------------------- lr / loss


def lr_at(
    epoch: int, total_epochs: int, base_lr: float, min_lr: float, warmup_epochs: int,
    schedule: str = "cosine",
) -> float:
    """Linear warmup, then cosine / linear / constant decay to min_lr (per epoch).

    schedule="constant" keeps base_lr after warmup (useful for stability probes:
    it isolates the LR value from the decay).
    """
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return base_lr * (epoch + 1) / warmup_epochs
    span = max(1, total_epochs - warmup_epochs)
    progress = min(1.0, max(0.0, (epoch - warmup_epochs) / span))
    if schedule == "constant":
        return base_lr
    if schedule == "linear":
        return base_lr - (base_lr - min_lr) * progress
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def batch_loss(
    model: CrPuOCR,
    batch: dict,
    device: torch.device,
    pad_id: int,
    use_bf16: bool,
) -> tuple[torch.Tensor, int]:
    images = [im.to(device, non_blocking=True) for im in batch["images"]]
    labels = batch["labels"].to(device)
    lengths = batch["label_lengths"].to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        logits = model(images, labels, lengths)  # (B, L-1, vocab)
        targets = labels[:, 1:].reshape(-1)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), targets, ignore_index=pad_id
        )
    n_targets = int((targets != pad_id).sum().item())
    return loss, n_targets


def train_one_epoch(
    model: CrPuOCR,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float,
    use_bf16: bool,
    pad_id: int,
    log: Logger,
    log_every: int,
    start_step: int = 0,
    ckpt_hook: "Callable[[int], None] | None" = None,
    ckpt_every: int = 0,
) -> tuple[float, int, int]:
    """Returns (mean loss, lines seen, truncation delta).

    start_step resumes mid-epoch: the batch sampler is deterministic for a given
    (seed, epoch), so skipping the first `start_step` batches lands on exactly the
    batch that was in flight when the machine died. This matters on a box that loses
    power — an epoch here is ~80 minutes, and an epoch-level checkpoint throws all of
    that away.
    """
    model.train()
    trunc_before = model.patchify.truncated
    total_loss, total_targets, lines = 0.0, 0, 0
    stream = loader if start_step <= 0 else itertools.islice(loader, start_step, None)
    for it, batch in enumerate(stream, start=start_step):
        if batch is None:
            continue
        loss, n_targets = batch_loss(model, batch, device, pad_id, use_bf16)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        bs = len(batch["images"])
        total_loss += loss.item() * n_targets
        total_targets += n_targets
        lines += bs
        if log_every and (it + 1) % log_every == 0:
            log(f"    batch {it + 1}: loss={loss.item():.4f} lines={lines}")
        if ckpt_hook is not None and ckpt_every and (it + 1) % ckpt_every == 0:
            ckpt_hook(it + 1)
    trunc_delta = model.patchify.truncated - trunc_before
    return total_loss / max(1, total_targets), lines, trunc_delta


# -------------------------------------------------------------- validation


@torch.no_grad()
def evaluate_teacher_forced(
    model: CrPuOCR, loader: DataLoader, tok: ClusterTokenizer, device: torch.device,
    use_bf16: bool,
) -> tuple[float, int, int]:
    """Cheap per-epoch metric: argmax over teacher-forced logits vs references."""
    model.eval()
    refs, hyps = [], []
    trunc_before = model.patchify.truncated
    lines = 0
    for batch in loader:
        if batch is None:
            continue
        images = [im.to(device, non_blocking=True) for im in batch["images"]]
        labels = batch["labels"].to(device)
        lengths = batch["label_lengths"]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(images, labels, lengths.to(device))
        pred_ids = logits.argmax(-1).cpu()
        for i in range(labels.shape[0]):
            n = int(lengths[i].item()) - 1  # target positions (after <sos>)
            refs.append(tok.decode(labels[i, 1 : 1 + n].tolist()))
            hyps.append(tok.decode(pred_ids[i, :n].tolist()))
        lines += labels.shape[0]
    trunc_delta = model.patchify.truncated - trunc_before
    return aggregate(refs, hyps).cer, lines, trunc_delta


@torch.no_grad()
def evaluate_train_probe(
    model: CrPuOCR, samples, tok: ClusterTokenizer, device: torch.device,
    use_bf16: bool, n: int = 384, mean: float = 0.5, std: float = 0.5,
) -> float:
    """Teacher-forced CER over a fixed sample of TRAINING lines (T0).

    Dev CER cannot distinguish underfitting from a generalisation gap: a model that
    cannot fit its own training data looks the same as one that fits train and fails
    dev. This probe makes train CER visible every epoch, at a fixed seed, on the
    exact data the model is being optimised on.
    """
    import random as _random
    from PIL import Image

    from crpuc.preprocess import preprocess_image

    if n <= 0 or not samples:
        return float("nan")
    pick = _random.Random(0).sample(samples, min(n, len(samples)))
    was_training = model.training
    model.eval()
    refs, hyps = [], []
    for i in range(0, len(pick), 8):
        chunk = pick[i:i + 8]
        images, seqs = [], []
        for s in chunk:
            try:
                enc = tok.encode(s.text)
            except Exception:                     # skip unreadable, as the loader does
                continue
            # the decoder's positional table is 512 entries; a longer target cannot be
            # represented, so skip rather than crash the epoch. Encode BEFORE opening the
            # image so a skipped row cannot desynchronise images from labels.
            if len(enc) > 500:
                continue
            try:
                with Image.open(s.image_path) as im:
                    img = preprocess_image(im, mean=mean, std=std)
            except Exception:
                continue
            images.append(img)
            seqs.append(enc)
        if not images or len(images) != len(seqs):
            continue
        width = max(len(x) for x in seqs)
        labels = torch.zeros(len(seqs), width, dtype=torch.long)
        lengths = torch.tensor([len(x) for x in seqs], dtype=torch.long)
        for k, seq in enumerate(seqs):
            labels[k, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model([im.to(device) for im in images], labels.to(device),
                           lengths.to(device))
        pred = logits.argmax(-1).cpu()
        for j in range(labels.shape[0]):
            m = int(lengths[j]) - 1
            refs.append(tok.decode(labels[j, 1:1 + m].tolist()))
            hyps.append(tok.decode(pred[j, :m].tolist()))
    if was_training:
        model.train()
    return aggregate(refs, hyps).cer if refs else float("nan")


@torch.no_grad()
def greedy_decode_batch(
    model: CrPuOCR, images: list, tok: ClusterTokenizer, device: torch.device,
    use_bf16: bool, max_len: int, rep_penalty: float = 1.0,
) -> list[list[int]]:
    """Batched greedy decoding (much faster than one-image-at-a-time).

    ``rep_penalty`` > 1 divides the logit of every already-generated token by the
    penalty (and multiplies it when negative), the CTRL/HF formulation. Greedy
    decoding without it loops: every arm so far reports greedy CER of 130-650%
    while teacher-forced CER is ~60%, because the model repeats one token forever.
    Specials are excluded so pad/eos are never suppressed.
    """
    memory, mem_mask = model.encode_batch([im.to(device) for im in images])
    b = memory.shape[0]
    seqs: list[list[int]] = [[tok.sos_idx] for _ in range(b)]
    finished = [False] * b
    pad, eos = tok.pad_idx, tok.eos_idx
    for _ in range(max_len):
        width = max(len(s) for s in seqs)
        tgt = torch.full((b, width), pad, dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            tgt[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model.decoder(tgt, memory, memory_key_padding_mask=mem_mask)
        step = logits[:, -1].float()
        if rep_penalty and rep_penalty != 1.0:
            step = step.clone()
            for i, s in enumerate(seqs):
                for t in set(s):
                    if t in (pad, eos, tok.sos_idx):
                        continue
                    step[i, t] = step[i, t] / rep_penalty if step[i, t] > 0 else step[i, t] * rep_penalty
        nxt = step.argmax(-1).tolist()
        for i in range(b):
            if finished[i]:
                continue
            if int(nxt[i]) == eos:
                finished[i] = True
            else:
                seqs[i].append(int(nxt[i]))
        if all(finished):
            break
    return [s[1:] for s in seqs]  # strip <sos>


@torch.no_grad()
def evaluate_greedy(
    model: CrPuOCR, samples: list[LineSample], tok: ClusterTokenizer,
    device: torch.device, use_bf16: bool, n_lines: int, mean: float, std: float,
    attn_cap: int, rep_penalty: float = 1.0, dump_path: Path | None = None,
) -> tuple[float, int]:
    """Real greedy-decode CER on the first `n_lines` dev lines (0 disables).

    When dump_path is given, every (ref, hyp, per-line CER) pair is written there as
    UTF-8 TSV, so a dashboard or a chat summary can show what the model actually
    produced instead of only an aggregate number.
    """
    if n_lines <= 0 or not samples:
        return float("nan"), 0
    model.eval()
    refs, hyps = [], []
    trunc_before = model.patchify.truncated
    heads = model.config.nhead
    cap = attn_cap
    cfg_proxy = SimpleNamespace(model=model.config)  # for sample_token_count
    pending: list[tuple[LineSample, torch.Tensor, int]] = []

    def flush(pending: list[tuple[LineSample, torch.Tensor, int]]) -> None:
        if not pending:
            return
        ids_list = greedy_decode_batch(
            model, [im for _, im, _ in pending], tok, device, use_bf16,
            model.config.max_decode_len, rep_penalty=rep_penalty,
        )
        for (s, _, _), ids in zip(pending, ids_list):
            refs.append(s.text)
            hyps.append(tok.decode(ids))

    for s in samples[: min(n_lines, len(samples))]:
        try:
            with Image.open(s.image_path) as im:
                image = preprocess_image(im, mean=mean, std=std)
        except Exception:
            continue
        h, w = image.shape[-2], image.shape[-1]
        t = sample_token_count(h, w, cfg_proxy)
        t_max = max(t, max((p[2] for p in pending), default=0))
        if pending and (len(pending) + 1) * heads * t_max * t_max > cap:
            flush(pending)
            pending = []
        pending.append((s, image, t))
    flush(pending)
    trunc_delta = model.patchify.truncated - trunc_before
    if dump_path is not None and refs:
        import csv as _csv
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        with dump_path.open("w", encoding="utf-8", newline="") as f:
            w = _csv.writer(f, delimiter="\t")
            w.writerow(["cer", "ref", "hyp"])
            for ref, hyp in zip(refs, hyps):
                w.writerow([f"{aggregate([ref], [hyp]).cer:.4f}", ref, hyp])
    return aggregate(refs, hyps).cer, trunc_delta


# ------------------------------------------------------------------ checkpoints


# Filled in main() once the CLI is parsed; recorded in every checkpoint so a resume
# onto different hardware can tell whether `step` still means the same position.
_BATCH_GEOMETRY: dict = {}


def save_checkpoint(
    path: Path, model: CrPuOCR, cfg: Config, epoch: int, val_cer: float,
    optimizer: torch.optim.Optimizer | None = None,
    train_probe_cer: float | None = None,
    step: int = 0,
) -> None:
    """Full training state, so an interrupted run resumes exactly.

    Optimizer state is the part that matters in practice: Adam's moments and the
    epoch counter cannot be reconstructed from weights, and restarting a cosine
    schedule from peak LR undoes the decay that already happened.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # torch.compile wraps the module in OptimizedModule, whose state_dict() keys are
    # prefixed with "_orig_mod." — saving that would break --resume and every reader.
    model = getattr(model, "_orig_mod", model)
    payload = {
        "model_state_dict": model.state_dict(),
        "config": {
            "model": asdict(cfg.model),
            "train": asdict(cfg.train),
            "tokenizer": cfg.tokenizer,
        },
        "epoch": epoch,
        "val_cer": val_cer,
        "step": step,
        # Batch geometry, so a resume onto different hardware knows whether `step`
        # still refers to the same position (a bigger batch means fewer batches).
        "batch_geometry": _BATCH_GEOMETRY,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if train_probe_cer is not None:
        payload["train_probe_cer"] = train_probe_cer
    torch.save(payload, path)


# ------------------------------------------------------------------ cuda shim


# ------------------------------------------------------- decoder transfer

def load_decoder_weights(model: CrPuOCR, path: str | Path, log) -> int:
    """Copy a Netra-family decoder into CrPuOCR.

    Netra names its decoder `dec.*`; CrPuOCR names it `decoder.*`. Verified: 40
    tensors, 6,545,461 parameters on both sides, every shape identical. Unmatched or
    mis-shaped tensors abort rather than silently leaving a randomly initialised
    decoder in place.
    """
    state = torch.load(path, map_location="cpu", weights_only=False)
    state = state.get("model_state_dict", state)
    remap = {"decoder." + k[len("dec."):]: v for k, v in state.items() if k.startswith("dec.")}
    if not remap:
        raise SystemExit(f"{path}: no dec.* tensors found -- not a Netra checkpoint?")
    own = model.state_dict()
    bad = [k for k, v in remap.items() if k not in own or tuple(own[k].shape) != tuple(v.shape)]
    if bad:
        raise SystemExit(f"decoder shape mismatch on {len(bad)} tensors, e.g. {bad[:3]}")
    model.load_state_dict(remap, strict=False)
    log(f"  decoder warm-started: {len(remap)} tensors, "
        f"{sum(v.numel() for v in remap.values()):,} params from {Path(path).name}")
    return len(remap)


def param_breakdown(model: CrPuOCR) -> str:
    """One-line per-module parameter count.

    mem_proj appears only when the encoder width differs from the decoder's; it is
    listed at 0 on the legacy single-width model so the line keeps the same shape
    across configs and a widened run is readable at a glance.
    """
    parts = []
    for name in ("patchify", "pos", "encoder", "mem_proj", "decoder"):
        mod = getattr(model, name, None)
        n = sum(p.numel() for p in mod.parameters()) if mod is not None else 0
        parts.append(f"{name}={n:,}")
    total = sum(p.numel() for p in model.parameters())
    return "  params: " + " | ".join(parts) + f" | total={total:,}"


def freeze_decoder(model: CrPuOCR, log) -> None:
    """Freeze the decoder so only the pixel path (patchify + pos + encoder) learns.

    A frozen pretrained decoder is a fixed target: the encoder must emit memory that
    this decoder already interprets, instead of both drifting into a
    language-model-only solution.
    """
    n = 0
    for prm in model.decoder.parameters():
        prm.requires_grad = False
        n += prm.numel()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"  decoder FROZEN: {n:,} params fixed, {trainable:,} trainable "
        f"({100 * trainable / (trainable + n):.1f}% of the model)")


def apply_cuda_mask_shim(model: CrPuOCR) -> None:
    """Move attention padding masks onto the tensors they mask.

    Repo bug (reported, not fixed in place): `CrPuOCR.encode_batch`
    (crpuc/model/model.py:116-122) builds `lengths` and the padding mask on CPU
    even when the images live on CUDA, so the encoder's self-attention and the
    decoder's cross-attention receive a CPU attn_bias and SDPA raises a
    device-mismatch RuntimeError. Wrapping the two mask consumers (encoder
    forward, decoder forward_hidden) keeps crpuc/ untouched while reusing the
    original implementations.
    """
    enc_fwd = model.encoder.forward

    def encoder_forward(tokens, key_padding_mask=None):
        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.to(tokens.device)
        return enc_fwd(tokens, key_padding_mask=key_padding_mask)

    model.encoder.forward = encoder_forward  # plain fn: instance attr, no re-bind

    dec_fwd = model.decoder.forward_hidden

    def forward_hidden(tgt_tokens, memory, memory_key_padding_mask=None):
        if memory_key_padding_mask is not None:
            memory_key_padding_mask = memory_key_padding_mask.to(memory.device)
        return dec_fwd(tgt_tokens, memory, memory_key_padding_mask)

    model.decoder.forward_hidden = forward_hidden


# ------------------------------------------------------------------------ main


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="CrPuOCR trainer (design spec §6)")
    ap.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    ap.add_argument("--train-manifest", default=None, help="default: data.train_manifest")
    ap.add_argument("--dev-manifest", default=None, help="default: data.dev_manifest")
    ap.add_argument("--out-dir", default=None, help="default: runs/<timestamp|smoke>")
    ap.add_argument("--epochs", type=int, default=None, help="default: train.epochs")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N lines (0=all)")
    ap.add_argument("--batch-tokens", type=int, default=None, help="default: train.batch_tokens")
    ap.add_argument("--device", default=None, help="default: cuda if available")
    ap.add_argument("--seed", type=int, default=None, help="default: train.seed")
    ap.add_argument("--lr", type=float, default=None, help="default: train.base_lr")
    ap.add_argument("--smoke", action="store_true",
                    help="overfit mode: validate on the train lines themselves")
    ap.add_argument("--num-workers", type=int, default=None, help="default: data.num_workers")
    ap.add_argument("--log-every", type=int, default=0, help="per-batch logging interval")
    ap.add_argument("--val-decode-lines", type=int, default=30,
                    help="greedy-decode CER subset size (0 disables)")
    ap.add_argument("--resume", default=None,
                    help="continue a run from its last.pth/best.pth: restores weights, "
                         "Adam moments, the epoch counter and the best dev CER, then "
                         "runs the remaining epochs of the same schedule")
    ap.add_argument("--compile", action="store_true",
                    help="wrap the model in torch.compile (inductor). Needs Triton and a "
                         "C++ compiler — i.e. a Linux container, not Windows. Silently "
                         "falls back to eager if unsupported.")
    ap.add_argument("--compile-mode", default="default",
                    choices=["default", "reduce-overhead", "max-autotune"],
                    help="torch.compile mode; reduce-overhead caches CUDA graphs and is "
                         "the best fit for fixed-shape batches")
    ap.add_argument("--ckpt-every-steps", type=int, default=300,
                    help="write last.pth every N batches so a power cut costs at most N "
                         "batches instead of a whole epoch (0 disables mid-epoch saves)")
    ap.add_argument("--init-model", default=None,
                    help="load a full checkpoint (all modules) before training, e.g. to "
                         "test whether a high-LR collapse is recoverable at a sane LR")
    ap.add_argument("--init-decoder", default=None,
                    help="path to a Netra-family checkpoint whose dec.* tensors initialise "
                         "the decoder (prefix-remapped); e.g. models/L10_5e5/best.pth")
    ap.add_argument("--abort-on-xattn-drift", type=float, default=0.0,
                    help="stop the run if any decoder cross-attention layer drifts more "
                         "than N%% from its initial weights (0 = monitor only); the "
                         "collapsed run hit 344%%/564%% by the time CER reached 100%%")
    ap.add_argument("--qk-norm", action="store_true",
                    help="per-head q/k LayerNorm on decoder attention (bounds the "
                         "cross-attention weight growth that collapsed a prior run)")
    ap.add_argument("--pos-mode", default=None, choices=["table", "xy"],
                    help="table = learned separable tables (default); "
                         "xy = explicit sin/cos of token-centre pixel coordinates")
    ap.add_argument("--mem-proj-lr-scale", type=float, default=1.0,
                    help="LR scale for the fresh enc->dec memory adapter, as a multiple of "
                         "the pixel LR (default 1.0). Independent of --xattn-lr-scale: at "
                         "xattn 0.1 the adapter would sit at 7e-7 and never learn its mapping.")
    ap.add_argument("--warmup-epochs", type=int, default=None,
                    help="override train.warmup_epochs; 0 starts at the full LR "
                         "(needed for short stability probes, where a 5-epoch warmup "
                         "would never reach the LR under test)")
    ap.add_argument("--min-lr", type=float, default=None,
                    help="override train.min_lr: the floor the schedule decays toward "
                         "(cosine/linear). Ignored by --scheduler constant.")
    ap.add_argument("--scheduler", default=None, choices=["cosine", "linear", "constant"],
                    help="post-warmup decay shape per epoch (default: cosine). "
                         "'constant' holds the peak LR, which separates 'this LR is too "
                         "high' from 'the decay reached it too late' in a short probe.")
    ap.add_argument("--max-images", type=int, default=0,
                    help="override train.max_batch_images (the sampler's image cap). If this "
                         "is too small the token budget never binds: at patch 16 a batch of 64 "
                         "lines is only ~5.4k tokens, so arms compared at a fixed 64 were not "
                         "compute-matched. Scale it with patch size (~128/256/512).")
    ap.add_argument("--patch-size", type=int, default=0,
                    help="override model.patch_size (0 = keep config). 8 = fine detail, "
                         "16 = NaViT-style: ~3.2x cheaper encoder, ~4x fewer tokens/line")
    ap.add_argument("--xattn-lr-scale", type=float, default=1.0,
                    help="extra multiplier on the decoder LR for CROSS-attention only; "
                         "cross-attn is where the runaway happened (344/564%% drift), so "
                         "e.g. 0.1 gives 5e-05 pixel / 5e-06 decoder / 5e-07 cross-attn")
    ap.add_argument("--decoder-lr-scale", type=float, default=0.1,
                    help="learning-rate multiplier for the (warm-started) decoder; "
                         "0.1 keeps its Khmer prior while letting it adapt to the new memory")
    ap.add_argument("--stem-layers", type=int, default=1,
                    help="1 = single 8x8 strided patch conv (current); 3 = three 3x3 "
                         "stride-2 convs (96->192->384) giving each token learned local "
                         "stroke features. Same token grid, +~150k params.")
    ap.add_argument("--enc-d-model", type=int, default=0,
                    help="encoder width (0 = d_model, the legacy single-width model). "
                         "A different value widens patchify/pos/encoder and inserts a "
                         "Linear(enc_d_model -> d_model) adapter on the memory, so the "
                         "decoder keeps its warm-start shapes.")
    ap.add_argument("--enc-layers", type=int, default=0,
                    help="encoder depth (0 = model.num_encoder_layers). Note the token "
                         "budget, not the layer count, bounds attention memory.")
    ap.add_argument("--freeze-decoder-mode", choices=["all", "sa_ffn"], default="all",
                    help="what --freeze-decoder-epochs pins: 'all' = the whole decoder "
                         "(self-attn, cross-attn, FFN); 'sa_ffn' = only self-attention + "
                         "FFN, leaving cross-attention training so the decoder can learn "
                         "the new encoder's memory layout while keeping its Khmer prior.")
    ap.add_argument("--dropout", type=float, default=None,
                    help="override cfg.model.dropout (underfitting suggests the default "
                         "0.1 plus token dropout is throttling the fit)")
    ap.add_argument("--weight-decay", type=float, default=0.0,
                    help="Adam weight decay (0 = off, the previous behaviour)")
    ap.add_argument("--optimizer", default="adam", choices=["adam", "adamw"],
                    help="optimiser; adamw decouples weight decay from the adaptive "
                         "step so --weight-decay behaves as a true decay")
    ap.add_argument("--repetition-penalty", type=float, default=1.0,
                    help="greedy-decode repetition penalty (1.0 = off). Divides the "
                         "logit of already-generated tokens, the CTRL/HF way; targets "
                         "the 130-650%% greedy CER produced by decoder loops. Does not "
                         "affect training loss or the teacher-forced checkpoint metric")
    ap.add_argument("--train-probe", type=int, default=384,
                    help="lines sampled from the training manifest each epoch to log "
                         "train CER (0 disables). Train CER is the metric that makes "
                         "underfitting visible; dev alone hides it.")
    ap.add_argument("--token-dropout", type=float, default=0.0,
                    help="fraction of encoder memory tokens hidden from the decoder per "
                         "step during training (0.15 = 15%%). Regularises the decoder "
                         "against a still-moving encoder.")
    ap.add_argument("--input-token-dropout", type=float, default=0.0,
                    help="fraction of teacher-forced DECODER INPUT tokens replaced with "
                         "<unk> during training (0.15 = 15%%). Targets stay clean, so the "
                         "decoder cannot copy the previous token and must read the encoder "
                         "memory through cross-attention. Distinct from --token-dropout "
                         "(which hides memory tokens).")
    ap.add_argument("--freeze-decoder-epochs", type=int, default=0,
                    help="freeze the decoder for the first N epochs, then unfreeze it. "
                         "Lets the encoder and cross-attention adapt to the new memory "
                         "statistics at a high LR before the decoder is allowed to move.")
    ap.add_argument("--freeze-decoder", action="store_true",
                    help="train only patchify+pos+encoder, keep the pretrained decoder fixed")
    ap.add_argument("--attn-cap-elems", type=int, default=2 ** 27,
                    help="max B x heads x T^2 attention elements per batch "
                         "(splits token-budget batches that exceed it)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _BATCH_GEOMETRY.update(max_images=int(args.max_images),
                           batch_tokens=int(args.batch_tokens))
    cfg = load_config(args.config)
    if getattr(args, "patch_size", 0):
        cfg.model.patch_size = int(args.patch_size)
    if getattr(args, "stem_layers", 1) != 1:
        cfg.model.stem_layers = int(args.stem_layers)
    if getattr(args, "enc_d_model", 0):
        cfg.model.enc_d_model = int(args.enc_d_model)
    if getattr(args, "enc_layers", 0):
        cfg.model.enc_layers = int(args.enc_layers)
    if getattr(args, "dropout", None) is not None:
        cfg.model.dropout = float(args.dropout)
    if getattr(args, "max_images", 0):
        cfg.train.max_batch_images = int(args.max_images)

    train_manifest = Path(args.train_manifest or cfg.data.train_manifest)
    if not train_manifest.is_absolute():
        train_manifest = ROOT / train_manifest
    # --smoke: the acceptance test measures CER on the *same* lines being
    # overfit, so the dev manifest defaults to the train manifest.
    dev_manifest = Path(args.dev_manifest or (train_manifest if args.smoke else cfg.data.dev_manifest))
    if not dev_manifest.is_absolute():
        dev_manifest = ROOT / dev_manifest

    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        run_name = ("smoke_" if args.smoke else "") + time.strftime("%Y%m%d_%H%M%S")
        out_dir = ROOT / "runs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(out_dir / "train.log")

    epochs = args.epochs if args.epochs is not None else cfg.train.epochs
    if getattr(args, "warmup_epochs", None) is not None:
        cfg.train.warmup_epochs = args.warmup_epochs
    if getattr(args, "min_lr", None) is not None:
        cfg.train.min_lr = float(args.min_lr)
    if getattr(args, "scheduler", None):
        cfg.train.scheduler = args.scheduler
    schedule_kind = getattr(cfg.train, "scheduler", "cosine") or "cosine"
    if getattr(args, "pos_mode", None):
        cfg.model.pos_mode = args.pos_mode
    if getattr(args, "qk_norm", False):
        cfg.model.qk_norm = True
    args.batch_tokens = args.batch_tokens or cfg.train.batch_tokens
    args.seed = args.seed if args.seed is not None else cfg.train.seed
    base_lr = args.lr if args.lr is not None else cfg.train.base_lr
    args.num_workers = args.num_workers if args.num_workers is not None else cfg.data.num_workers
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_bf16 = cfg.train.precision == "bf16" and device.type == "cuda"

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    log(f"CrPuOCR training | device={device} bf16={use_bf16} epochs={epochs}")
    log(f"  train={train_manifest} dev={dev_manifest} limit={args.limit or 'all'}")
    log(f"  positional encoding: {cfg.model.pos_mode}"
        + (f" ({cfg.model.pos_freqs} sin/cos freqs per axis)" if cfg.model.pos_mode == "xy" else ""))
    log(f"  batch_tokens={args.batch_tokens} max_images={cfg.train.max_batch_images} "
        f"workers={args.num_workers} lr={base_lr} (warmup {cfg.train.warmup_epochs} + "
        f"{schedule_kind} to min_lr {cfg.train.min_lr})")
    log("  checkpoint criterion: TEACHER-FORCED dev CER (greedy CER is reported but "
        "too slow to drive checkpointing)")

    tok = ClusterTokenizer(ROOT / cfg.tokenizer["char2idx_json"])
    train_samples = read_manifest(train_manifest)
    val_samples = read_manifest(dev_manifest)
    if args.limit:
        train_samples, val_samples = train_samples[: args.limit], val_samples[: args.limit]
        log(f"  limited to first {args.limit} lines of each manifest")

    model = CrPuOCR(cfg.model).to(device)

    model.token_dropout = float(getattr(args, "token_dropout", 0.0) or 0.0)
    model.input_token_dropout = float(getattr(args, "input_token_dropout", 0.0) or 0.0)
    if model.input_token_dropout:
        log(f"  decoder-input token dropout: {model.input_token_dropout:.0%} of teacher-forced "
            f"input tokens -> <unk>")
    if model.token_dropout:
        log(f"  encoder-token dropout: {model.token_dropout:.0%} of memory tokens hidden "
            f"from the decoder during training")
    if getattr(args, "init_decoder", None):
        load_decoder_weights(model, args.init_decoder, log)
    if getattr(args, "init_model", None):
        # Full-weight resume/warm start, used to test whether a high-LR checkpoint is
        # recoverable (load the collapsed state, then train at a sane LR).
        _st = torch.load(args.init_model, map_location="cpu", weights_only=False)
        _sd = _st.get("model_state_dict", _st)
        model.load_state_dict(_sd)
        log(f"  full weights loaded from {args.init_model} (epoch={_st.get('meta')})")

    # Compile AFTER the warm-start loads: load_decoder_weights matches state-dict keys
    # by name, and an OptimizedModule prefixes them with "_orig_mod." so all 40 decoder
    # tensors would be rejected as "shape mismatch".
    #
    # torch.compile is lazy — wrapping succeeds and the real failure lands on the first
    # batch, mid-epoch. So force one synthetic forward here and fall back to eager if
    # Inductor cannot compile (Windows: no Triton, no cl.exe).
    if getattr(args, "compile", False):
        if device.type != "cuda":
            log("  torch.compile: skipped (needs CUDA)")
        else:
            try:
                import torch as _t
                candidate = _t.compile(model, mode=getattr(args, "compile_mode", "default"))
                # Grayscale, not RGB: patchify.proj is a [d, 1, p, p] conv, so a 3-channel
                # probe raises "expected input to have 1 channels" from inside F.conv2d
                # and reads as "torch.compile unavailable".
                _base = getattr(model, "_orig_mod", model)
                _ch = int(_base.patchify.proj.weight.shape[1]) if hasattr(_base, "patchify") else 1
                _img = _t.randn(_ch, 64, 256, device=device)
                _lab = _t.randint(0, 64, (1, 8), device=device)
                _len = _t.tensor([8], device=device)
                with _t.no_grad():
                    candidate([_img], _lab, _len)
                model = candidate
                log(f"  torch.compile: enabled and warmed (inductor, "
                    f"mode={getattr(args, 'compile_mode', 'default')}); "
                    f"cache={os.environ.get('TORCHINDUCTOR_CACHE_DIR', '~/.cache/inductor')}")
            except Exception as e:  # noqa: BLE001
                log(f"  torch.compile: unavailable ({type(e).__name__}: "
                    f"{str(e).splitlines()[0][:100]}); continuing eager")

    if getattr(args, "freeze_decoder", False):
        if not getattr(args, "init_decoder", None):
            log("  WARNING --freeze-decoder without --init-decoder freezes a random decoder")
        freeze_decoder(model, log)
    if device.type == "cuda":
        apply_cuda_mask_shim(model)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"  model: {n_params:,} params (encoder d={model.enc_dim} x{model.enc_layers}L, "
        f"decoder d={cfg.model.d_model}"
        + (f", mem_proj {model.enc_dim}->{cfg.model.d_model}" if model.mem_proj is not None
           else "")
        + ")")
    log(param_breakdown(model))

    train_loader, val_loader, n_train, n_val = build_dataloaders(
        cfg, args, tok, train_samples, val_samples,
        ROOT / "runs" / "image_sizes_cache.json", log,
    )
    if n_train == 0:
        log("ERROR: no readable training images")
        return 1

    # Differential LR: a warm-started decoder should not be shoved as hard as the
    # randomly initialised pixel path, or it forgets the prior it was given.
    dec_scale = float(getattr(args, "decoder_lr_scale", 1.0)) if getattr(args, "init_decoder", None) else 1.0
    xattn_scale = float(getattr(args, "xattn_lr_scale", 1.0) or 1.0)
    dec_ids = {id(prm) for prm in model.decoder.parameters()}
    # Cross-attention gets its own group: it is the component that must adapt to the
    # new memory, and the one that ran away (344%/564% drift) when pushed as hard as
    # the rest of the decoder.
    xattn_ids = {
        id(p) for layer in model.decoder.decoder.layers
        for p in layer.multihead_attn.parameters()
    }
    # The memory adapter lives between encoder and decoder and feeds cross-attention,
    # so it belongs in the cross-attention group. Left in the default sweep it would be
    # pulled into the pixel group and run at the pixel LR, which is the opposite of
    # what it needs (it must adapt to a warm-started decoder).
    mem_params = list(model.mem_proj.parameters()) if model.mem_proj is not None else []
    mem_ids = {id(p) for p in mem_params}
    pixel = [p for p in model.parameters()
             if p.requires_grad and id(p) not in dec_ids and id(p) not in mem_ids]
    dec_rest = [p for p in model.decoder.parameters() if p.requires_grad and id(p) not in xattn_ids]
    dec_xattn = [p for p in model.decoder.parameters() if p.requires_grad and id(p) in xattn_ids]
    # The adapter is a *fresh random* projection, not a warm-started tensor: at the
    # cross-attn rate it would barely move (7e-7 when xattn is scaled 0.1), so it gets
    # its own group defaulting to the pixel LR.
    mem_scale = float(getattr(args, "mem_proj_lr_scale", 1.0) or 1.0)
    # The split must be exhaustive: Adam only steps params it is handed, so a tensor
    # missing from every group would silently never train.
    _grouped = {id(p) for g in (pixel, dec_rest, dec_xattn, mem_params) for p in g}
    _missing = [n for n, p in model.named_parameters()
                if p.requires_grad and id(p) not in _grouped]
    if _missing:
        raise SystemExit(
            f"parameter group split left {len(_missing)} trainable tensors ungrouped: "
            f"{_missing[:3]}"
        )
    groups = [
        {"params": pixel, "lr": base_lr, "lr_scale": 1.0},
        {"params": dec_rest, "lr": base_lr * dec_scale, "lr_scale": dec_scale},
        {"params": dec_xattn, "lr": base_lr * dec_scale * xattn_scale,
         "lr_scale": dec_scale * xattn_scale},
    ]
    if mem_params:
        groups.append({"params": mem_params, "lr": base_lr * mem_scale, "lr_scale": mem_scale})
    _wd = float(getattr(args, "weight_decay", 0.0) or 0.0)
    # Adam is the historical default; AdamW decouples the decay from the adaptive
    # step, so weight decay means what the CLI says rather than being folded into
    # the gradient (which is what Adam's L2 mode does).
    _opt_name = (getattr(args, "optimizer", None) or "adam").lower()
    # fused=True runs the whole Adam step as one CUDA kernel; worth ~5% of step time
    # on this box (torch.compile is not available on Windows: no Triton, no cl.exe).
    # Fall back silently when the build lacks a fused path (CPU, older torch).
    _fused = getattr(device, "type", str(device)) == "cuda"
    def _make(cls):
        if _fused:
            try:
                return cls(groups, lr=base_lr, weight_decay=_wd, fused=True), True
            except (TypeError, RuntimeError) as e:  # noqa: BLE001
                log(f"  fused optimizer unavailable ({type(e).__name__}); using the default path")
        return cls(groups, lr=base_lr, weight_decay=_wd), False

    if _opt_name == "adamw":
        optimizer, _used_fused = _make(torch.optim.AdamW)
    else:
        optimizer, _used_fused = _make(torch.optim.Adam)
    log(f"  optimizer: {_opt_name}{' (fused)' if _used_fused else ''}")
    if _wd:
        log(f"  weight decay: {_wd:g}")
    log(f"  lr groups: pixel {base_lr:g} ({len(pixel)} tensors) · "
        f"decoder {base_lr * dec_scale:g} ({len(dec_rest)}) · "
        f"cross-attn {base_lr * dec_scale * xattn_scale:g} ({len(dec_xattn)})"
        + (f" · mem_proj {base_lr * mem_scale:g} ({len(mem_params)})" if mem_params else ""))
    mean = float((cfg.preprocess or {}).get("normalize_mean", 0.5))
    std = float((cfg.preprocess or {}).get("normalize_std", 0.5))

    csv_path = out_dir / "metrics.csv"
    # appending on resume keeps the earlier epochs; truncating would hide the history
    # that the resume is supposed to continue
    resumed_metrics = bool(getattr(args, "resume", None)) and csv_path.exists()
    with csv_path.open("a" if resumed_metrics else "w", encoding="utf-8", newline="") as f:
        if not resumed_metrics:
            csv.writer(f).writerow(
                ["epoch", "lr", "train_loss", "tr_cer", "te_cer", "greedy_cer",
                 "epoch_sec", "trunc_pct", "lines_seen"]
            )

    best_cer = float("inf")
    bad_epochs = 0
    epoch_times: list[float] = []
    start_epoch = 0
    start_step = 0

    if getattr(args, "resume", None):
        # Continue a run exactly: weights + Adam moments + epoch counter + best CER.
        # The cosine schedule keys off the GLOBAL epoch, so the remaining LR decay
        # continues instead of jumping back to peak.
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        getattr(model, "_orig_mod", model).load_state_dict(ck["model_state_dict"])
        if ck.get("optimizer_state_dict"):
            try:
                optimizer.load_state_dict(ck["optimizer_state_dict"])
            except Exception as e:  # noqa: BLE001 — layout differs between fused/plain
                log(f"  WARNING: optimizer state incompatible ({type(e).__name__}: {e}); "
                    f"continuing with fresh optimizer moments")
        start_epoch = int(ck.get("epoch", -1)) + 1
        best_cer = float(ck.get("val_cer", float("inf")))
        step_in_epoch = int(ck.get("step", 0) or 0)
        start_step = step_in_epoch
        # A checkpoint taken at 96 images/16k tokens cannot say "step 21000" on a card
        # running 160 images/24k tokens — that epoch has far fewer batches and islice
        # would skip past the end, training nothing while burning a paid hour.
        geom_ck = ck.get("batch_geometry") or {}
        if geom_ck and _BATCH_GEOMETRY and geom_ck != _BATCH_GEOMETRY:
            log(f"  batch geometry changed {geom_ck} -> {_BATCH_GEOMETRY}")
            log(f"  restarting epoch {start_epoch + 1} from batch 0 (weights + Adam kept)")
            start_step = 0
        log(f"  RESUMED from {args.resume}: epoch {start_epoch + 1}/{epochs}, "
            f"step {step_in_epoch}, best dev CER {best_cer:.4f}, optimizer state "
            f"{'restored' if ck.get('optimizer_state_dict') else 'MISSING'}")
        if start_epoch >= epochs:
            log(f"  nothing to do: checkpoint already at epoch {start_epoch}/{epochs}")
            return 0

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        lr = lr_at(epoch, epochs, base_lr, cfg.train.min_lr, cfg.train.warmup_epochs,
                   schedule=schedule_kind)
        for g in optimizer.param_groups:
            # preserve the per-group ratios: assigning the bare schedule value here
            # silently flattened decoder/cross-attn LR to the pixel LR after epoch 1
            g["lr"] = lr * g.get("lr_scale", 1.0)
        if hasattr(train_loader.batch_sampler, "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)

        # Belt-and-braces: checkpoints written before batch_geometry existed cannot say
        # whether their step is still valid, so clamp against the real batch count.
        if start_step:
            try:
                # TokenBudgetBatchSampler has no __len__, so count the real batches.
                # Only runs on resume, and pure grouping costs a couple of seconds.
                _n_batches = sum(1 for _ in train_loader.batch_sampler)
            except Exception:  # noqa: BLE001
                _n_batches = 0
            if _n_batches and start_step >= _n_batches:
                log(f"  WARNING: resume step {start_step} >= {_n_batches} batches in this "
                    f"epoch (batch geometry differs); restarting the epoch at batch 0")
                start_step = 0

        # Freeze-then-unfreeze schedule: hold the decoder still while the encoder and
        # cross-attention adapt to the new memory statistics, then let it move.
        freeze_n = int(getattr(args, "freeze_decoder_epochs", 0) or 0)
        if freeze_n:
            want_frozen = epoch < freeze_n
            mode = getattr(args, "freeze_decoder_mode", "all")
            for name, p in model.decoder.named_parameters():
                # "all" pins the entire decoder. "sa_ffn" pins only the Khmer language
                # model (self-attention + FFN, with their pre-LNs) and leaves cross-
                # attention free to learn the new encoder's memory layout -- the part
                # that must adapt from step one, and the part whose absence from the
                # fit produced six flat epochs at ~70% on the full corpus.
                if mode == "sa_ffn" and not (
                    "self_attn" in name or "linear1" in name or "linear2" in name
                    or "norm1" in name or "norm3" in name
                ):
                    p.requires_grad = True
                else:
                    p.requires_grad = not want_frozen
            if epoch == 0:
                n_frozen = sum(1 for _, p in model.decoder.named_parameters()
                               if not p.requires_grad)
                n_all = sum(1 for _ in model.decoder.named_parameters())
                log(f"  decoder freeze mode={mode}: {n_frozen}/{n_all} tensors pinned "
                    f"for {freeze_n} epochs")
            if epoch == freeze_n:
                log(f"  decoder UNFROZEN at epoch {epoch + 1} (was frozen for {freeze_n})")

        # mid-epoch checkpointing: this box loses power, and an epoch is ~80 minutes.
        # Save the full state (weights + Adam + epoch + step) every N batches so a
        # resume costs at most N batches, not a whole epoch.
        def _mid_ckpt(step_no: int, _e=epoch, _s=start_step) -> None:
            if step_no % max(1, int(getattr(args, "ckpt_every_steps", 300))) != 0:
                return
            save_checkpoint(out_dir / "last.pth", model, cfg, _e,
                            float("inf") if _e == start_epoch else best_cer,
                            optimizer=optimizer, step=_s + step_no)
            log(f"    checkpoint: {out_dir / 'last.pth'} (epoch {_e + 1}, step {_s + step_no})")

        loss, lines, tr_trunc = train_one_epoch(
            model, train_loader, optimizer, device, cfg.train.grad_clip_norm,
            use_bf16, cfg.model.pad_id, log, args.log_every,
            start_step=start_step,
            ckpt_hook=_mid_ckpt,
            ckpt_every=int(getattr(args, "ckpt_every_steps", 300) or 0),
        )
        start_step = 0        # only the resumed epoch skips forward
        te_cer, val_lines, va_trunc = evaluate_teacher_forced(
            model, val_loader, tok, device, use_bf16
        )
        # T0: train CER on a fixed sample, so underfitting is visible per epoch
        tr_cer = evaluate_train_probe(
            model, train_samples, tok, device, use_bf16,
            n=int(getattr(args, "train_probe", 384) or 0), mean=mean, std=std,
        )
        g_cer, g_trunc = evaluate_greedy(
            model, val_samples, tok, device, use_bf16, args.val_decode_lines, mean, std,
            args.attn_cap_elems, rep_penalty=float(getattr(args, "repetition_penalty", 1.0) or 1.0),
            dump_path=out_dir / f"samples_epoch{epoch + 1:02d}.tsv"
            if int(getattr(args, "val_decode_lines", 0) or 0) > 0 else None,
        )

        secs = time.time() - t0
        epoch_times.append(secs)
        eta = sum(epoch_times) / len(epoch_times) * (epochs - epoch - 1)
        lines_seen = lines + val_lines
        trunc = tr_trunc + va_trunc + g_trunc
        trunc_pct = 100.0 * trunc / max(1, lines_seen)
        if trunc_pct > 2.0:
            log(f"  WARNING: {trunc_pct:.1f}% of lines exceeded the token budget "
                f"({trunc}/{lines_seen}) — consider raising max_tokens_per_line")

        flag = ""
        if te_cer < best_cer:
            best_cer, bad_epochs = te_cer, 0
            save_checkpoint(out_dir / "best.pth", model, cfg, epoch, te_cer,
                            optimizer=optimizer, train_probe_cer=tr_cer)
            flag = " *best*"
        else:
            bad_epochs += 1
        save_checkpoint(out_dir / "last.pth", model, cfg, epoch, te_cer,
                        optimizer=optimizer, train_probe_cer=tr_cer)

        with csv_path.open("a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(
                [epoch, f"{lr:.3e}", f"{loss:.4f}",
                 f"{tr_cer:.4f}" if tr_cer == tr_cer else "", f"{te_cer:.4f}",
                 f"{g_cer:.4f}" if g_cer == g_cer else "", f"{secs:.1f}",
                 f"{trunc_pct:.2f}", lines_seen]
            )
        log(f"epoch {epoch + 1}/{epochs} loss={loss:.4f} tr_cer={tr_cer:.4f} "
            f"te_cer={te_cer:.4f} "
            f"greedy_cer={g_cer:.4f} lr={lr:.2e} {secs:.1f}s eta={eta / 60:.1f}min "
            f"trunc={trunc_pct:.2f}%{flag}")

        if cfg.train.early_stop_patience and bad_epochs >= cfg.train.early_stop_patience:
            log(f"early stop: no teacher-forced CER improvement for "
                f"{cfg.train.early_stop_patience} epochs")
            break

    # explicit end-of-run artefacts: last.pth is already the final epoch, but naming it
    # makes "the finished weights" unambiguous, and the reload check proves the file is
    # valid rather than merely written
    final_path = out_dir / "final.pth"
    save_checkpoint(final_path, model, cfg, epochs - 1, best_cer,
                    optimizer=optimizer, train_probe_cer=None)
    try:
        probe = torch.load(final_path, map_location="cpu", weights_only=False)
        same = all(torch.equal(probe["model_state_dict"][k], v.cpu())
                   for k, v in model.state_dict().items())
        log(f"final checkpoint: {final_path} ({final_path.stat().st_size / 1e6:.0f} MB, "
            f"weights match in-memory model: {same}, "
            f"optimizer state: {'yes' if 'optimizer_state_dict' in probe else 'NO'})")
    except Exception as e:  # noqa: BLE001
        log(f"ERROR: final checkpoint did not reload: {e}")

    log(f"done. best teacher-forced CER={best_cer:.4f} | outputs in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
