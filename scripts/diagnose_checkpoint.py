"""Diagnose a checkpoint: can it fit its own training distribution?

Every number we have so far is dev CER. That cannot distinguish two very different
failures:

    train CER ~= dev CER ~= 50%   -> UNDERFITTING: capacity / optimisation / geometry.
                                     More data will not help.
    train CER ~5%, dev CER ~50%   -> GENERALISATION: the crops or the dev distribution
                                     differ from training.

It also breaks CER down by line height and by source, which tests the specific
hypothesis that native-resolution input (heights spanning 27-390 px) is what the
encoder is failing to absorb.

Usage (run where the manifest paths resolve):
    python scripts/diagnose_checkpoint.py --checkpoint runs/MIX_QK50/best.pth \
        --train-manifest data/train_mix_local.tsv --dev-manifest data/dev_local.tsv \
        --n-train 1500
"""

from __future__ import annotations

import argparse
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crpuc.data.manifest import ManifestDataset, read_manifest   # noqa: E402
from crpuc.metrics import aggregate, char_error_rate, exact_match  # noqa: E402
from crpuc.model.model import CrPuOCR                            # noqa: E402
from crpuc.tokenizer import ClusterTokenizer                     # noqa: E402

SOURCES = ("WildKhmerST", "KhmerSynthetic1M", "hanuman", "62k-images", "KEPTA",
           "KhmerST", "KHOB", "document-synthetic", "scene-text", "printed-words",
           "synthtiger", "nvidia", "sroie")


def source_of(path: str) -> str:
    for s in SOURCES:
        if s.lower() in path.lower():
            return s
    return "other"


def height_bucket(h: int) -> str:
    if h < 48:
        return "<48"
    if h < 80:
        return "48-79"
    if h < 128:
        return "80-127"
    if h < 256:
        return "128-255"
    return ">=256"


def collate(batch):
    images = [b[0] for b in batch]
    ids = [b[1] for b in batch]
    width = max(len(i) for i in ids)
    labels = torch.zeros(len(ids), width, dtype=torch.long)
    lengths = torch.tensor([len(i) for i in ids], dtype=torch.long)
    for k, seq in enumerate(ids):
        labels[k, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return {"images": images, "labels": labels, "label_lengths": lengths}


@torch.no_grad()
def run(model, samples, tok, device, batch_size=8):
    """Teacher-forced decode; returns [(ref, hyp, height, source)]."""
    out = []
    for i in range(0, len(samples), batch_size):
        chunk = samples[i:i + batch_size]
        batch = collate([(s["image"], s["ids"]) for s in chunk])
        images = [im.to(device) for im in batch["images"]]
        labels = batch["labels"].to(device)
        lengths = batch["label_lengths"].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            logits = model(images, labels, lengths)
        pred = logits.argmax(-1).cpu()
        for j in range(labels.shape[0]):
            n = int(lengths[j]) - 1
            ref = tok.decode(labels[j, 1:1 + n].tolist())
            hyp = tok.decode(pred[j, :n].tolist())
            out.append((ref, hyp, chunk[j]["height"], chunk[j]["source"]))
        print(f"    {min(i + batch_size, len(samples))}/{len(samples)}", end="\r", flush=True)
    return out


def report(title, rows):
    refs = [r[0] for r in rows]
    hyps = [r[1] for r in rows]
    print(f"\n== {title}  (n={len(rows)})")
    print(f"   teacher-forced CER : {aggregate(refs, hyps).cer:.2%}")
    print(f"   exact match        : {sum(exact_match(r, h) for r, h in zip(refs, hyps)) / len(rows):.2%}")
    print(f"   median ref length  : {st.median([len(r) for r in refs]):.0f} chars")

    def group(key):
        g = defaultdict(list)
        for r, h, k in ((r[0], r[1], key(r)) for r in rows):
            g[k].append(char_error_rate(r, h))
        return g

    print("   --- by line height (px) ---")
    for k, v in sorted(group(lambda r: height_bucket(r[2])).items()):
        print(f"     {k:8} n={len(v):5}  CER {st.mean(v):6.2%}")

    print("   --- by source ---")
    for k, v in sorted(group(lambda r: r[3]).items(), key=lambda kv: -len(kv[1]))[:9]:
        print(f"     {k:20} n={len(v):5}  CER {st.mean(v):6.2%}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--train-manifest", required=True)
    ap.add_argument("--dev-manifest", default=None)
    ap.add_argument("--n-train", type=int, default=1500)
    ap.add_argument("--n-dev", type=int, default=1500)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    # checkpoints store the config as a plain dict (asdict), but CrPuOCR wants the
    # dataclass; rebuild it and drop any keys the current schema no longer has
    import dataclasses
    from crpuc.model.model import CrPuOCRConfig
    mcfg = cfg["model"] if isinstance(cfg, dict) else cfg.model
    if isinstance(mcfg, dict):
        valid = {f.name for f in dataclasses.fields(CrPuOCRConfig)}
        mcfg = CrPuOCRConfig(**{k: v for k, v in mcfg.items() if k in valid})
    model = CrPuOCR(mcfg)
    state = ck.get("model_state_dict") or ck.get("model")
    model.load_state_dict(state)
    model.to(device).eval()
    print(f"checkpoint: {args.checkpoint}")
    print(f"epoch={ck.get('epoch')} val_cer={ck.get('val_cer')} "
          f"params={sum(p.numel() for p in model.parameters()):,}")

    tok = ClusterTokenizer()

    def load(manifest, n):
        samples = read_manifest(manifest)
        random.seed(args.seed)
        if n and n < len(samples):
            samples = random.sample(samples, n)
        rows = []
        for s in samples:
            from PIL import Image
            from crpuc.preprocess import preprocess_image
            with Image.open(s.image_path) as im:
                img = preprocess_image(im)
            rows.append({"image": img, "ids": tok.encode(s.text),
                         "height": img.shape[-2], "source": source_of(s.image_path)})
        return rows

    report("TRAIN lines (same distribution the model was trained on)",
           run(model, load(args.train_manifest, args.n_train), tok, device))
    if args.dev_manifest:
        report("DEV lines", run(model, load(args.dev_manifest, args.n_dev), tok, device))
    return 0


if __name__ == "__main__":
    sys.exit(main())
