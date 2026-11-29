"""Build a small, distribution-preserving bundle for the rented-GPU A/B.

Uploading the full 1.6 GB corpus over a ~0.5 MB/s link is impractical, so this
takes a stratified sample instead: the same synthetic/real ratio as the full mix
and the same line-length distribution (quantile-stratified by token count), plus
the whole dev split so teacher-forced CER stays comparable across arms.

Output: C:/Users/soeng/crpucocr-bundle/subset/{train.tsv,dev.tsv,img/*.jpg}
"""
from __future__ import annotations

import csv
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from crpuc.model.patchify import choose_downsample_factor, tokens_per_sample  # noqa: E402

OUT = Path("C:/Users/soeng/crpucocr-bundle/subset")
N_TRAIN = int(sys.argv[1]) if len(sys.argv) > 1 else 16000
MAX_TOKENS, PATCH, MAX_FACTOR = 2048, 8, 16


def win_path(p: str) -> str:
    for d in ("d", "c"):
        pre = f"/mnt/{d}/"
        if p.startswith(pre):
            return d.upper() + ":/" + p[len(pre):]
    return p


def read_tsv(path: Path) -> list[dict]:
    rows = list(csv.DictReader(open(path, encoding="utf-8", newline=""), delimiter="\t"))
    for r in rows:
        r["image"] = win_path(r["image"])
    return rows


def cost(r: dict) -> int:
    h, w = int(r["height"]), int(r["width"])
    f = choose_downsample_factor(h, w, PATCH, MAX_TOKENS, MAX_FACTOR)
    return tokens_per_sample(h, w, PATCH, f)


def stratified(rows: list[dict], n: int, seed: int = 7) -> list[dict]:
    """Sample n rows, keeping the quantile profile of the token-cost distribution."""
    rng = random.Random(seed)
    ordered = sorted(rows, key=cost)
    k = max(1, len(ordered) // n)
    picked = [ordered[i] for i in range(k // 2, len(ordered), k)][:n]
    if len(picked) < n:
        extra = [r for r in ordered if r not in picked]
        rng.shuffle(extra)
        picked += extra[: n - len(picked)]
    return picked


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "img").mkdir(exist_ok=True)

    train = read_tsv(ROOT / "data" / "train_mix.tsv")
    dev = read_tsv(ROOT / "data" / "dev_wsl.tsv")
    print(f"source: {len(train):,} train, {len(dev):,} dev")

    synth = [r for r in train if r.get("source", "").strip() == "synthetic"]
    real = [r for r in train if r.get("source", "").strip() != "synthetic"]
    n_synth = int(N_TRAIN * 0.8)
    sample = stratified(synth, n_synth) + stratified(real, N_TRAIN - n_synth)
    random.Random(11).shuffle(sample)
    print(f"sampled {len(sample):,} train ({n_synth:,} synth / {N_TRAIN - n_synth:,} real)")

    # copy each distinct image once, rewrite paths relative to the bundle root
    mapping: dict[str, str] = {}
    missing = 0

    def icon(r: dict) -> str | None:
        nonlocal missing
        src = r["image"]
        if src in mapping:
            return mapping[src]
        p = Path(src)
        if not p.exists():
            missing += 1
            return None
        name = f"img/{len(mapping):06d}{p.suffix.lower()}"
        shutil.copyfile(p, OUT / name)
        mapping[src] = name
        return name

    for label, rows in (("train", sample), ("dev", dev)):
        kept = []
        for r in rows:
            rel = icon(r)
            if rel is not None:
                kept.append((rel, r["text"], r.get("source", ""), r["height"], r["width"]))
        with open(OUT / f"{label}.tsv", "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["image", "text", "source", "height", "width"])
            w.writerows(kept)
        print(f"  {label}.tsv: {len(kept):,} rows")

    total = sum(f.stat().st_size for f in (OUT / "img").iterdir())
    print(f"  images: {len(mapping):,} files, {total / 1e6:.0f} MB "
          f"({missing} missing at source)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
