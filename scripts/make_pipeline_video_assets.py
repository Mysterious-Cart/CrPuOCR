"""Build the assets for the pipeline explainer video.

Everything here comes from the real corpus and a real trained checkpoint:
  * three actual line crops at different widths (25th / 50th / 95th percentile)
  * their true token grids and the merge factor the model picks for them
  * the learned positional tables, projected to RGB with PCA, from a trained run
  * one real packed batch, as the sampler actually composes it

Outputs PNGs + meta.json into docs/video/assets/ for the HyperFrames composition.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from crpuc.data.collate import TokenBudgetBatchSampler  # noqa: E402
from crpuc.model.patchify import (  # noqa: E402
    choose_downsample_factor,
    token_grid,
    tokens_per_sample,
)

OUT = ROOT / "docs" / "video" / "assets"
MAX_TOKENS, PATCH, MAX_FACTOR = 2048, 8, 16


def pca_rgb(vecs: np.ndarray) -> np.ndarray:
    """(N, d) -> (N, 3) unit-scaled RGB via PCA, so structure becomes visible."""
    centred = vecs - vecs.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    proj = centred @ vt[:3].T
    lo, hi = np.percentile(proj, 1, axis=0), np.percentile(proj, 99, axis=0)
    proj = np.clip((proj - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
    return (proj * 255).astype(np.uint8)


def save_strip(vecs: np.ndarray, path: Path, height: int = 48) -> None:
    """(N, d) -> vertical strip PNG, x = position along the axis."""
    rgb = pca_rgb(vecs)[None, :, :]                      # (1, N, 3)
    img = Image.fromarray(rgb).resize((vecs.shape[0], height), Image.NEAREST)
    img.save(path)


def win_path(p: str) -> str:
    """The manifests store /mnt/d/... (WSL); this script runs on Windows."""
    for drive in ("d", "c"):
        prefix = f"/mnt/{drive}/"
        if p.startswith(prefix):
            return drive.upper() + ":/" + p[len(prefix):]
    return p


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(
        open(ROOT / "data" / "train_mix.tsv", encoding="utf-8", newline=""),
        delimiter="\t"))
    for r in rows:
        r["image"] = win_path(r["image"])
    # real rows carry no source label; only synthetic ones are marked
    real = [r for r in rows
            if r.get("source", "").strip() != "synthetic" and Path(r["image"]).exists()]
    print(f"{len(rows):,} rows, {len(real):,} real with readable images")

    scored = []
    for r in real:
        h, w = int(r["height"]), int(r["width"])
        f = choose_downsample_factor(h, w, PATCH, MAX_TOKENS, MAX_FACTOR)
        scored.append((tokens_per_sample(h, w, PATCH, f), f, h, w, r))
    scored.sort(key=lambda x: x[0])

    meta = {"lines": [], "patch": PATCH, "max_tokens": MAX_TOKENS}
    picks = {"short": int(len(scored) * 0.10), "median": len(scored) // 2,
             "long": int(len(scored) * 0.95)}
    for name, idx in picks.items():
        toks, f, h, w, r = scored[idx]
        thin_h, thin_w = token_grid(h, w, PATCH)
        img = Image.open(r["image"]).convert("L")
        img.save(OUT / f"line_{name}.png")
        meta["lines"].append({
            "name": name, "file": f"line_{name}.png", "width": w, "height": h,
            "rows": thin_h, "cols_before": thin_w, "factor": int(f),
            "cols_after": int(np.ceil(thin_w / int(f))), "tokens": toks,
            "text": (r["text"] or "")[:60],
        })
        print(f"  {name:6s} {w:5d}x{h:<4d} factor {int(f)}  "
              f"{thin_h}x{thin_w} -> {thin_h}x{int(np.ceil(thin_w / int(f)))}  = {toks} tokens")

    # --- real batch composition (what the packing scene draws) ---------------
    sizes = [(int(r["height"]), int(r["width"])) for r in rows
             if Path(r["image"]).exists()]
    sampler = TokenBudgetBatchSampler(sizes, batch_tokens=32768, patch_size=PATCH,
                                      max_tokens=MAX_TOKENS, max_images=256,
                                      shuffle=False, seed=1)
    batches = list(sampler)
    # batches are cost-sorted, so take one from the middle: the first batch is all
    # tiny lines and would misrepresent what a typical batch looks like
    first = batches[len(batches) // 2]
    costs = [tokens_per_sample(h, w, PATCH,
                               choose_downsample_factor(h, w, PATCH, MAX_TOKENS, MAX_FACTOR))
             for h, w in sizes]
    batch_tokens = [costs[i] for i in first]
    meta["batch"] = {"lines": len(first), "budget": 32768,
                     "tokens": sorted(batch_tokens), "total": sum(batch_tokens)}
    print(f"  batch: {len(first)} lines, {sum(batch_tokens):,} tokens")

    # --- positional tables from the trained checkpoint ----------------------
    ck = torch.load(ROOT / "runs" / "probe_qknorm_best.pth", map_location="cpu",
                    weights_only=False)
    sd = ck.get("model_state_dict") or ck.get("model") or ck
    h_key = next(k for k in sd if "table_h" in k)
    w_key = next(k for k in sd if "table_w" in k)
    table_h = sd[h_key].float().squeeze(0).numpy()        # (d, max_h)
    table_w = sd[w_key].float().squeeze(0).numpy()        # (d, max_w)
    print(f"  positional tables: {h_key} {table_h.shape}, {w_key} {table_w.shape}")

    save_strip(table_w.T, OUT / "pos_w.png", height=56)
    save_strip(table_h.T, OUT / "pos_h.png", height=56)

    # field for the median line: separable sum, then PCA of the combined vectors
    med = meta["lines"][1]
    rows_n, cols_n = med["rows"], med["cols_after"]
    eh = np.stack([np.interp(np.linspace(0, table_h.shape[1] - 1, rows_n),
                             np.arange(table_h.shape[1]), table_h[d])
                   for d in range(table_h.shape[0])], axis=1)          # (rows, d)
    ew = np.stack([np.interp(np.linspace(0, table_w.shape[1] - 1, cols_n),
                             np.arange(table_w.shape[1]), table_w[d])
                   for d in range(table_w.shape[0])], axis=1)          # (cols, d)
    field = (eh[:, None, :] + ew[None, :, :]).reshape(rows_n * cols_n, -1)
    rgb = pca_rgb(field).reshape(rows_n, cols_n, 3)
    Image.fromarray(rgb).resize((cols_n * 8, rows_n * 8), Image.NEAREST).save(
        OUT / "pos_field.png")
    meta["pos"] = {"d_model": int(table_h.shape[0]), "max_h": int(table_h.shape[1]),
                   "max_w": int(table_w.shape[1]), "field_rows": rows_n,
                   "field_cols": cols_n}

    (OUT / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nwrote {len(list(OUT.iterdir()))} files to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
