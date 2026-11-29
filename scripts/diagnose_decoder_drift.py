"""How far did the transferred decoder move before the run collapsed?

Compares the epoch-6 checkpoint (best, te_cer 63.5%) and epoch-14 (collapsed,
te_cer 100%) against the pretrained L10_5e5 decoder they were initialised from.

A smooth rise in TRAIN loss ending in confident-but-wrong output is not an
LR-explosion signature; it looks like catastrophic drift of the transferred decoder.
This measures that directly.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

L10 = "/mnt/d/khmer-datasets/netra-runs/models/L10_5e5/best.pth"
RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "crpuocr/runs/CrPuOCR_v1.4"


def load(path, prefix):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = sd.get("model_state_dict", sd)
    return {k: v.float() for k, v in sd.items() if k.startswith(prefix)}


def rel_drift(a: dict, b: dict, rename=lambda k: k) -> tuple[float, float]:
    num = den = 0.0
    for k, v in b.items():
        o = a[rename(k)]
        num += ((v - o) ** 2).sum().item()
        den += (o**2).sum().item()
    return num**0.5, (num / den) ** 0.5


orig = load(L10, "dec.")
e6 = load(RUN / "epoch_006.pth", "decoder.")
e14 = load(RUN / "epoch_014.pth", "decoder.")
ren = lambda k: k.replace("decoder.", "dec.", 1)  # noqa: E731

d6, r6 = rel_drift(orig, e6, ren)
d14, r14 = rel_drift(orig, e14, ren)
print("decoder drift vs pretrained L10_5e5")
print(f"  epoch 6  (best,  te 63.5%) : L2 {d6:8.2f}   {100 * r6:5.1f}% of ||w||")
print(f"  epoch 14 (collapsed, 100%) : L2 {d14:8.2f}   {100 * r14:5.1f}% of ||w||")
print(f"  tensors: {len(e6)}   params: {sum(v.numel() for v in e6.values()):,}")
print()

print(f"{'component':<48}{'e6':>8}{'e14':>8}")
for key in (
    "decoder.tok_emb.weight",
    "decoder.out_proj.weight",
    "decoder.decoder.layers.0.self_attn.in_proj_weight",
    "decoder.decoder.layers.0.multihead_attn.in_proj_weight",
    "decoder.decoder.layers.1.multihead_attn.in_proj_weight",
):
    a = orig[ren(key)]
    short = key.split(".", 1)[1]
    print(f"{short:<48}{100 * ((e6[key] - a).norm() / a.norm()):7.1f}%{100 * ((e14[key] - a).norm() / a.norm()):7.1f}%")

print()
# did the encoder move much between those two epochs?
p6 = load(RUN / "epoch_006.pth", "")
p14 = load(RUN / "epoch_014.pth", "")
for group in ("patchify.", "pos.", "encoder."):
    ks = [k for k in p6 if k.startswith(group)]
    n = sum(((p14[k] - p6[k]) ** 2).sum().item() for k in ks) ** 0.5
    d = sum((p6[k] ** 2).sum().item() for k in ks) ** 0.5
    print(f"{group:<12} moved {100 * n / d:5.2f}% of its norm between epoch 6 and 14")
