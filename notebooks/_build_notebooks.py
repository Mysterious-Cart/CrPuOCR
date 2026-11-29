"""Generate the CrPuOCR notebooks (.ipynb). Re-run after editing cells here.

    python notebooks/_build_notebooks.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write(name: str, nb: dict) -> None:
    p = HERE / name
    p.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", p)


# ---------------------------------------------------------------- 01 data prep
data_nb = notebook([
    md("""
# 01 — Data preparation

Pulls the Khmer line corpus, extracts it, and writes the two manifests the trainer
consumes: `train_b.tsv` / `dev_b.tsv` with **absolute** image paths.

**Why the token bound matters:** the decoder's positional table is a fixed
`nn.Parameter(max_len=512)`. A line whose cluster-token count exceeds that cannot be
trained on — the forward pass raises
`size of tensor a (568) must match tensor b (512)`. The full corpus has such lines;
this notebook drops them (8 of 106,000 in the 100k sample).

Edit the CONFIG cell and run top to bottom. Nothing here needs a GPU.
"""),
    code("""
from pathlib import Path
import sys

# notebook lives in CrPuOCR/notebooks/
REPO = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "notebooks"))

CONFIG = dict(
    # "hf"  -> download the published private corpus
    # "raw" -> build from an existing image<TAB>text TSV on this machine
    mode="hf",
    hf_repo="Mysterious-Cart/crpucocr-khmer-106k",
    hf_file="data_subset.tgz",
    raw_manifest=None,          # mode="raw": e.g. "D:/khmer-datasets/bilingual-filtered/train_106k_h64.tsv"
    raw_dev_manifest=None,

    workdir=REPO.parent / "crpucocr-corpus",   # where the images end up
    n_train=106_000,
    n_dev=2_400,
    max_tokens=500,             # must stay < 512 (decoder positional table)
    seed=0,
)
CONFIG
"""),
    code("""
import hashlib, subprocess, tarfile
from pathlib import Path

WORK = Path(CONFIG["workdir"])
WORK.mkdir(parents=True, exist_ok=True)
print("workdir:", WORK)

if CONFIG["mode"] == "hf":
    from huggingface_hub import hf_hub_download
    import os
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")     # Xet fails on flaky links
    p = hf_hub_download(repo_id=CONFIG["hf_repo"], filename=CONFIG["hf_file"],
                        repo_type="dataset", local_dir=str(WORK))
    print("downloaded:", p, Path(p).stat().st_size, "bytes")
    if not (WORK / "subset").is_dir():
        with tarfile.open(p) as tf:
            tf.extractall(WORK)
    image_root = WORK / "subset"
    raw_train = image_root / "train.tsv"
    raw_dev = image_root / "dev.tsv"
else:
    image_root = None
    raw_train = Path(CONFIG["raw_manifest"])
    raw_dev = Path(CONFIG["raw_dev_manifest"])

print("images root:", image_root, "| raw train:", raw_train)
"""),
    code("""
import csv
csv.field_size_limit(10_000_000)   # paragraph-length labels exceed csv's default

def to_absolute(src: Path, dst: Path, root: Path | None, has_header=False) -> Path:
    \"\"\"Rewrite relative image paths to absolute ones; write image<TAB>text.\"\"\"
    rows = []
    with src.open(encoding="utf-8", errors="replace", newline="") as f:
        r = csv.reader(f, delimiter="\\t")
        first = next(r)
        if first and first[0].strip().lower() == "image":     # real header
            pass
        else:                                                  # data row: keep it
            r = iter([first] + list(r))
        for row in r:
            if len(row) < 2 or not row[0] or not row[1]:
                continue
            img = Path(row[0])
            if root is not None and not img.is_absolute():
                img = root / img
            if not img.is_file():
                continue
            rows.append((str(img).replace("\\\\", "/"), row[1]))
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\\t")
        w.writerow(["image", "text"])
        w.writerows(rows)
    print(f"{dst.name}: {len(rows):,} rows")
    return dst

if CONFIG["mode"] == "hf":
    train_all = to_absolute(raw_train, WORK / "train_all.tsv", image_root, has_header=True)
    dev_all = to_absolute(raw_dev, WORK / "dev_all.tsv", image_root, has_header=True)
else:
    train_all = to_absolute(raw_train, WORK / "train_all.tsv", None, has_header=True)
    dev_all = to_absolute(raw_dev, WORK / "dev_all.tsv", None, has_header=True)
"""),
    code("""
import random
from crpuc.data.manifest import read_manifest
from crpuc.tokenizer import ClusterTokenizer

tok = ClusterTokenizer(REPO / "crpuc/assets/char2idx_cluster.json")

def token_bound(src: Path, dst: Path, n: int, max_tokens: int, seed: int) -> Path:
    \"\"\"Keep at most n rows whose tokenised target fits the decoder's 512 table.\"\"\"
    samples = read_manifest(src)
    random.Random(seed).shuffle(samples)
    kept, too_long = [], 0
    for s in samples:
        if len(tok.encode(s.text)) > max_tokens:
            too_long += 1
            continue
        kept.append(s)
        if len(kept) >= n:
            break
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\\t")
        w.writerow(["image", "text"])
        for s in kept:
            w.writerow([s.image_path, s.text])
    print(f"{dst.name}: kept {len(kept):,} | dropped too long {too_long:,} | pool {len(samples):,}")
    return dst

train_b = token_bound(train_all, WORK / "train_b.tsv", CONFIG["n_train"], CONFIG["max_tokens"], CONFIG["seed"])
dev_b = token_bound(dev_all, WORK / "dev_b.tsv", CONFIG["n_dev"], CONFIG["max_tokens"], CONFIG["seed"] + 1)
"""),
    code("""
# sanity: images open, labels non-empty, token lengths, script mix
import random, statistics
from PIL import Image

rows = read_manifest(train_b)
print("rows:", len(rows))
probe = random.Random(0).sample(rows, min(2000, len(rows)))
print("missing images in probe:", sum(1 for r in probe if not Path(r.image_path).is_file()))

lens = [len(tok.encode(r.text)) for r in probe]
print(f"tokens/line: median {statistics.median(lens):.0f}  "
      f"p95 {sorted(lens)[max(0, int(.95*len(lens))-1)]}  max {max(lens)}  (limit {CONFIG['max_tokens']})")

khmer = sum(1 for r in probe if any("\\u1780" <= ch <= "\\u17ff" for ch in r.text))
print(f"labels containing Khmer: {khmer/len(probe):.1%}")

for r in random.Random(1).sample(rows, min(3, len(rows))):
    with Image.open(r.image_path) as im:
        print(f"  {im.width}x{im.height}px  {r.text[:40]!r}")
"""),
])

# ------------------------------------------------------------------- 02 training
train_nb = notebook([
    md("""
# 02 — Training

Everything is driven by the `ARM` dict below. `nb_utils.build_train_cmd` turns it
into the exact `scripts/train.py` command and prints an audit line first.

### The learning-rate contract (this is where runs get misconfigured)

`train.py` resolves four groups as:

| group | resolved LR |
|---|---|
| encoder / pixel (patchify + pos tables + encoder) | `base_lr` |
| decoder (self-attn, FFN, embeddings, out_proj) | `base_lr × decoder_lr_scale` |
| cross-attn | `base_lr × decoder_lr_scale × xattn_lr_scale` |
| mem_proj (the enc→dec adapter) | `base_lr × mem_proj_lr_scale` |

So cross-attn is scaled **relative to the decoder group**, not the base. To hit an
absolute rate, set `xattn_lr_abs` and let `nb_utils.lr_groups` divide by
`base × decoder_lr_scale` (an absolute 3e-4 at base 4e-4 / decoder 0.05 is
`xattn_lr_scale = 15`, not 0.75).

The adapter is a freshly initialised projection: at the cross-attn rate it barely
moves, so it has its own multiplier (default 1.0 = pixel rate).
"""),
    code("""
from pathlib import Path
import sys

REPO = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "notebooks"))
import nb_utils as U

ARM = dict(
    name="G_enc448_adapter",

    train_manifest=str(Path(r"D:/khmer-datasets/bilingual-filtered/train_106k_h64.tsv")),
    dev_manifest=str(Path(r"D:/khmer-datasets/bilingual-filtered/dev_khmer_tb.tsv")),

    model=dict(
        enc_d_model=448,        # 0 = use d_model (stock 384)
        enc_layers=6,           # 0 = use num_encoder_layers
        d_model=384,            # decoder width — DO NOT change: it breaks the Netra warm start
        nhead=8,
        dim_feedforward=1024,
        patch_size=8,
        pos_mode="table",       # or "xy" (explicit sin/cos of pixel coordinates)
    ),

    optim=dict(
        base_lr=7e-5,           # encoder/pixel group
        decoder_lr_scale=0.1,   # decoder = 7e-6
        xattn_lr_abs=2.1e-5,    # absolute cross-attn LR (scale is derived)
        mem_proj_lr_scale=1.0,  # adapter = pixel LR
        optimizer="adam",       # "adamw" if you want true decoupled decay
        weight_decay=0.0,
    ),

    schedule=dict(
        epochs=15,
        warmup_epochs=0,          # linear warmup: ep0 gets base/(warmup+1) ... full LR
        scheduler="cosine",       # cosine | linear | constant (post-warmup)
        min_lr=1e-6,              # floor the schedule decays toward
        dropout=0.1,
        token_dropout=0.0,        # hides encoder MEMORY tokens from cross-attn
        input_token_dropout=0.0,  # corrupts teacher-forced DECODER INPUT tokens
        # limit=0,                # only train on the first N lines (fast probes)
        # freeze_decoder_epochs=0,
        # repetition_penalty=1.0,
    ),

    batch=dict(batch_tokens=32768, max_images=128, attn_cap=2**29, num_workers=2),

    io=dict(
        init_decoder=r"D:/khmer-datasets/netra-runs/models/L10_5e5/best.pth",
        init_model=None,                     # full-weight resume (recovery tests)
        out_dir=str(REPO / "runs" / "G_enc448_adapter_15ep"),
        device="cuda:0",
        seed=1234,
        train_probe=384,
    ),
)
print(U.describe_arm(ARM))
U.lr_groups(ARM)
"""),
    code("""
# dry run — inspect the command before spending GPU time
cmd = U.build_train_cmd(ARM)
print(" ".join(cmd))
"""),
    code("""
# launch (streams every line the trainer prints)
# rc = U.run_train(cmd)
# print("exit", rc)
"""),
    code("""
# curves straight from the run's own metrics.csv (saved as curves.png next to it)
U.plot_metrics(ARM["io"]["out_dir"])
"""),
])

# ------------------------------------------------------------------- 03 evaluate
eval_nb = notebook([
    md("""
# 03 — Evaluation & collapse checks

Three questions, kept separate because they fail independently:

1. **Teacher-forced CER** — can it reproduce text when handed the true prefix?
2. **Greedy CER + samples** — what a user actually gets free-running.
3. **Collapse report** — empty-output rate, distinct outputs, non-finite weights.
   A model that emits `''` for every image has stopped reading the image, no matter
   what its loss curve says; a model that emits one boilerplate phrase per line is
   coasting on the language prior.
"""),
    code("""
from pathlib import Path
import sys

REPO = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "notebooks"))
import nb_utils as U

CHECKPOINT = REPO / "runs" / "G_5090_enc448_15ep" / "best.pth"
MANIFEST = Path(r"D:/khmer-datasets/bilingual-filtered/dev_khmer_tb.tsv")
N = 50
DEVICE = "cuda:0"
ENC_D_MODEL = 0     # 0 = infer from the weights
ENC_LAYERS = 0      # 0 = infer
"""),
    code("""
model, tok, cfg, meta = U.load_checkpoint(CHECKPOINT, device=DEVICE,
                                         enc_d_model=ENC_D_MODEL, enc_layers=ENC_LAYERS)
print(f"{cfg.enc_d_model}x{cfg.enc_layers} encoder, d{cfg.d_model} decoder, "
      f"{sum(p.numel() for p in model.parameters()):,} params, meta={meta}")
print("non-finite tensors:", U.nonfinite_report(model))
"""),
    code("""
rows = U.eval_manifest(model, tok, MANIFEST, n=N, device=DEVICE)
rep = U.collapse_report(rows)
U.table([{**r, "px": f"{r['size'][0]}x{r['size'][1]}",
          "tf_cer_pct": round(r["tf_cer"] * 100, 1),
          "greedy_cer_pct": round(r["greedy_cer"] * 100, 1)} for r in rows],
        columns=["px", "tf_cer_pct", "greedy_cer_pct", "ref", "greedy"])
rep
"""),
    code("""
# the three collapse signatures, spelled out
print(f"empty outputs        : {rep['empty_rate']:.0%}   (100% => predicts EOS immediately)")
print(f"distinct outputs     : {rep['distinct']}/{rep['n']}   (1 => one phrase for every image)")
print(f"mean teacher-forced  : {rep['mean_tf_cer']:.1%}")
print(f"mean greedy          : {rep['mean_greedy_cer']:.1%}   (>100% => emits more text than the ref)")
"""),
    code("""
# CER by line height — the bucket where the architecture is supposed to win
buckets = {"<48": [], "48-79": [], "80-127": [], "128-255": [], ">=256": []}
for r in rows:
    h = r["size"][1]
    k = "<48" if h < 48 else "48-79" if h < 80 else "80-127" if h < 128 else "128-255" if h < 256 else ">=256"
    buckets[k].append(r["tf_cer"])
for k, v in buckets.items():
    print(f"  {k:>8}: n={len(v):3d}  mean TF CER {100*sum(v)/len(v):5.1f}%" if v else f"  {k:>8}: —")
"""),
    code("""
# save the per-line results next to the checkpoint
import csv
out = Path(CHECKPOINT).parent / "eval_sample.csv"
with out.open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["tf_cer", "greedy_cer", "width", "height", "ref", "greedy"])
    for r in rows:
        w.writerow([f"{r['tf_cer']:.4f}", f"{r['greedy_cer']:.4f}",
                    r["size"][0], r["size"][1], r["ref"], r["greedy"]])
print("wrote", out)
"""),
])

# ----------------------------------------------------------------- arms registry
registry_nb = notebook([
    md("""
# 04 — Arm registry

Every arm measured in this project, with the numbers that actually came off the
card. Copy a row's dict into `02_train.ipynb` to re-run it.

`result` is the best teacher-forced dev CER unless noted; `collapsed` means the
loss rose and free-running output degenerated (see `03_eval.ipynb`).
"""),
    code("""
import sys
sys.path.insert(0, str(__import__("pathlib").Path.cwd()))
import nb_utils as U

arms = [
    dict(name="E_h64_C", enc="6L d384", epoch=10, base=7e-5, dec=0.1, xattn=2.1e-5,
         mem="-", tokdrop=0.0, indrop=0.0, warmup=0, best_dev_tf=66.83,
         status="killed at ep3", note="h>=64 corpus, C recipe; 3 epochs logged then the host wedged"),
    dict(name="G_enc448", enc="6L d448 + adapter", epoch=15, base=7e-5, dec=0.1, xattn=2.1e-5,
         mem=7e-5, tokdrop=0.0, indrop=0.0, warmup=0, best_dev_tf=61.45,
         status="done, 15 ep", note="greedy stuck at 97.5%; flat from ep9"),
    dict(name="L4e_low", enc="6L d448 + adapter", epoch=2, base=4e-4, dec=0.05, xattn=3e-4,
         mem=4e-4, tokdrop=0.0, indrop=0.0, warmup=0, best_dev_tf=100.0,
         status="collapsed", note="loss 5.16 -> 5.35, TF CER 100% both epochs"),
    dict(name="L4e_high", enc="6L d448 + adapter", epoch=2, base=4e-4, dec=0.1, xattn=4e-4,
         mem=4e-4, tokdrop=0.0, indrop=0.0, warmup=0, best_dev_tf=100.0,
         status="collapsed", note="loss 5.26 -> 5.40"),
    dict(name="L4e_x25", enc="6L d448 + adapter", epoch=2, base=4e-4, dec=0.05, xattn=1e-4,
         mem=4e-4, tokdrop=0.0, indrop=0.0, warmup=0, best_dev_tf=99.98,
         status="collapsed", note="loss 5.08 -> 5.44; cross-attn was NOT the cause"),
    dict(name="H_proposed", enc="6L d448 + adapter", epoch=35, base=None, dec=0.1, xattn=None,
         mem=None, tokdrop=0.0, indrop=0.15, warmup=2, best_dev_tf=None,
         status="not run", note="long cosine + decoder-input token dropout; base LR undecided"),
]

U.table(arms, columns=["name", "enc", "epoch", "base", "dec", "xattn", "mem",
                       "warmup", "indrop", "best_dev_tf", "status"])
"""),
    code("""
# print a ready-to-paste ARM dict for one row (fill the blanks before running)
row = arms[1]
template = dict(
    name=row["name"],
    train_manifest=r"D:/khmer-datasets/bilingual-filtered/train_106k_h64.tsv",
    dev_manifest=r"D:/khmer-datasets/bilingual-filtered/dev_khmer_tb.tsv",
    model=dict(enc_d_model=448, enc_layers=6, d_model=384, nhead=8,
               dim_feedforward=1024, patch_size=8, pos_mode="table"),
    optim=dict(base_lr=row["base"], decoder_lr_scale=row["dec"],
               xattn_lr_abs=row["xattn"], mem_proj_lr_scale=1.0,
               optimizer="adam", weight_decay=0.0),
    schedule=dict(epochs=row["epoch"], warmup_epochs=row["warmup"], dropout=0.1,
                  token_dropout=row["tokdrop"], input_token_dropout=row["indrop"]),
    batch=dict(batch_tokens=32768, max_images=128, attn_cap=2**29, num_workers=2),
    io=dict(init_decoder=r"D:/khmer-datasets/netra-runs/models/L10_5e5/best.pth",
            init_model=None, out_dir=f"runs/{row['name']}", device="cuda:0",
            seed=1234, train_probe=384),
)
template
"""),
])

write("01_data_prep.ipynb", data_nb)
write("02_train.ipynb", train_nb)
write("03_eval.ipynb", eval_nb)
write("04_arms_registry.ipynb", registry_nb)
