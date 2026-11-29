#!/usr/bin/env bash
# Pull CrPuOCR and train it directly on a fresh Linux GPU box (no Docker).
#
#   bash run_direct.sh                 # full: deps, corpus, manifests, resume, train
#   bash run_direct.sh --skip-data     # corpus already in place
#
# Expects a GPU with torch working, e.g. the pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime
# image, where the only pip work is four small packages.
#
# Note: --compile is deliberately NOT passed. Inductor currently dies on real batches
# with "AttributeError: type object 'TensorReferenceAnalysis' has no attribute
# 'python_mod'" (a PyTorch symbolic-shape bug, not this model). Eager is correct.
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/Mysterious-Cart/CrPuOCR.git}"
WORK="${WORK:-$HOME/crpucocr}"
HF_CORPUS="Mysterious-Cart/crpucocr-khmer-1p5m"
HF_CKPT="Mysterious-Cart/crpucocr-checkpoints"
HF_CKPT_FILE="F_p16_1p24m_local/last.pth"
RUN_NAME="F_p16_1p24m_local"
N_TRAIN=1236800
MAX_TOKENS=512
SKIP_DATA=0
if [ "${1:-}" = "--skip-data" ]; then SKIP_DATA=1; fi

# Minimal images ship python3 only, so never assume `python` exists.
if [ -n "${PYTHON:-}" ]; then PY="$PYTHON"
elif command -v python >/dev/null 2>&1; then PY=python
elif command -v python3 >/dev/null 2>&1; then PY=python3
else echo "no python interpreter on PATH" >&2; exit 1
fi

log() { printf '\n=== %s ===\n' "$*"; }

log "0/6 interpreter"
echo "$PY -> $("$PY" -V 2>&1)"

log "1/6 clone"
if [ -d "$WORK/.git" ]; then
    git -C "$WORK" fetch --depth 1 origin main && git -C "$WORK" reset --hard origin/main
else
    git clone --depth 1 "$REPO_URL" "$WORK"
fi
git -C "$WORK" rev-parse --short HEAD

log "2/6 dependencies"
if ! "$PY" -c "import torch" 2>/dev/null; then
    echo "torch missing: installing (slow; a pytorch image avoids this)"
    "$PY" -m pip install --break-system-packages torch torchvision \
        --index-url https://download.pytorch.org/whl/cu128
fi
"$PY" -m pip install -q --break-system-packages huggingface_hub pillow pyyaml numpy
"$PY" -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))"

log "3/6 hugging face token"
TOKEN_FILE="$HOME/.cache/huggingface/token"
if [ ! -s "$TOKEN_FILE" ]; then
    echo "No token at $TOKEN_FILE - the corpus and checkpoint repos are private."
    echo "Create it first:  mkdir -p ~/.cache/huggingface && printf '%s' '<your-hf-token>' > $TOKEN_FILE"
    exit 1
fi

cd "$WORK"

if [ "$SKIP_DATA" = "0" ]; then
    log "4/6 corpus (~37 GB)"
    mkdir -p work/data
    HF_HUB_DISABLE_XET=1 "$PY" - <<'PYCODE'
from huggingface_hub import snapshot_download
print(snapshot_download(
    repo_id="Mysterious-Cart/crpucocr-khmer-1p5m", repo_type="dataset",
    local_dir="work/data",
    allow_patterns=["corpus.tar.part-*", "train.tsv", "eval_real.tsv", "SHA256SUMS"]))
PYCODE
    # HF serves truncated LFS blobs occasionally and snapshot_download does not notice
    "$PY" deploy/verify_corpus.py work/data --repo "$HF_CORPUS"
    ( cd work/data && cat corpus.tar.part-* | tar -xf - && echo EXTRACT-OK )
    ( cd work/data && rm -f corpus.tar.part-* )
fi

# Outside the download guard: --skip-data means "corpus is already on disk", not
# "manifests exist" — rebuilding the manifests is seconds and training needs them.
if [ ! -s work/data/train_b.tsv ]; then
    log "5/6 manifests"
    "$PY" scripts/build_token_bounded_manifest.py \
        --source work/data/train.tsv --out work/data/train_b.tsv \
        --n "$N_TRAIN" --max-tokens "$MAX_TOKENS" --root work/data \
        --no-header --candidates 2000000
    "$PY" scripts/build_token_bounded_manifest.py \
        --source work/data/eval_real.tsv --out work/data/dev_b.tsv \
        --n 2400 --max-tokens "$MAX_TOKENS" --root work/data \
        --no-header --candidates 9600
    wc -l work/data/train_b.tsv work/data/dev_b.tsv
fi

log "6/6 checkpoint + train"
mkdir -p "runs/$RUN_NAME"
if [ ! -s "runs/$RUN_NAME/last.pth" ]; then
    # Private HF repo: read the token into a variable first, so the curl header never
    # has to inline a command substitution.
    HF_TOKEN_VALUE="$(cat "$TOKEN_FILE")"
    curl -sSL --max-time 900 -H "Authorization: Bearer ${HF_TOKEN_VALUE}" \
        -o "runs/$RUN_NAME/last.pth" \
        "https://huggingface.co/$HF_CKPT/resolve/main/$HF_CKPT_FILE"
    unset HF_TOKEN_VALUE
fi
ls -l "runs/$RUN_NAME/last.pth"

RESUME=()
if [ -s "runs/$RUN_NAME/last.pth" ]; then
    RESUME=(--resume "runs/$RUN_NAME/last.pth")
fi
# The Netra warm start only matters for a fresh run; a checkpoint already carries
# trained decoder weights.
INIT=()
if [ -s netra_best.pth ]; then
    INIT=(--init-decoder netra_best.pth)
fi

# Same LR groups and schedule as the local run; batch raised for a 32 GB card.
# The epoch in flight re-runs because the batch geometry changed (trainer detects it).
"$PY" scripts/train.py \
    --train-manifest work/data/train_b.tsv \
    --dev-manifest work/data/dev_b.tsv \
    --epochs 20 --warmup-epochs 2 --scheduler cosine --min-lr 1e-06 \
    --batch-tokens 24576 --max-images 160 --attn-cap-elems 134217728 \
    --lr 7e-05 --decoder-lr-scale 0.1 --xattn-lr-scale 0.3 --mem-proj-lr-scale 1.0 \
    --dropout 0.1 --token-dropout 0.15 --input-token-dropout 0.0 --pos-mode table \
    --num-workers 8 --train-probe 384 --enc-d-model 0 --enc-layers 0 \
    --device cuda:0 --out-dir "runs/$RUN_NAME" \
    --seed 1234 --optimizer adamw --weight-decay 0.05 --patch-size 16 \
    --val-decode-lines 40 --ckpt-every-steps 300 "${INIT[@]}" "${RESUME[@]}"

# ---- collect the artefacts -------------------------------------------------
# Without this the run dies with the instance: last/best/final.pth live only on the
# rental's disk. Publishing goes to the same private HF repo the checkpoint came from,
# so the next box can resume from it. HF_PUBLISH=0 skips the upload.
log "done"
ls -lh "runs/$RUN_NAME"/*.pth 2>/dev/null || echo "WARNING: no .pth artefacts found"
if [ "${HF_PUBLISH:-1}" = "1" ]; then
    log "publishing to $HF_CKPT"
    "$PY" deploy/publish_checkpoints.py --run "runs/$RUN_NAME" --repo "$HF_CKPT" || {
        echo "publish FAILED — pull the files before destroying the instance:"
        echo "  scp -P <PORT> root@<HOST>:$WORK/runs/$RUN_NAME/final.pth ./"
    }
fi

