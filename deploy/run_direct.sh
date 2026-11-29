#!/usr/bin/env bash
# Pull CrPuOCR and train it directly on a fresh Linux GPU box (no Docker).
#
#   bash run_direct.sh                 # full: deps, corpus, manifests, resume, train
#   bash run_direct.sh --skip-data     # data already in place
#
# Expects: python3 with torch already able to see the GPU. If the box runs the
# pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime image, torch is already there and
# the only pip work is four small packages.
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

log() { printf '\n=== %s ===\n' "$*"; }

log "1/6 clone"
if [ -d "$WORK/.git" ]; then
    git -C "$WORK" fetch --depth 1 origin main && git -C "$WORK" reset --hard origin/main
else
    git clone --depth 1 "$REPO_URL" "$WORK"
fi
git -C "$WORK" rev-parse --short HEAD

log "2/6 dependencies"
python -c "import torch" 2>/dev/null || {
    echo "torch missing: installing (slow; a pytorch image avoids this)"
    python -m pip install --break-system-packages torch torchvision \
        --index-url https://download.pytorch.org/whl/cu128
}
python -m pip install -q --break-system-packages huggingface_hub pillow pyyaml numpy
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))"

log "3/6 hugging face token"
if [ ! -s "$HOME/.cache/huggingface/token" ]; then
    echo "No HF token at ~/.cache/huggingface/token — the corpus and checkpoint repos"
    echo "are private. Copy your token there, or run: huggingface-cli login"
    exit 1
fi

if [ "$SKIP_DATA" = "0" ]; then
    log "4/6 corpus (~37 GB)"
    mkdir -p "$WORK/work/data"
    cd "$WORK"
    HF_HUB_DISABLE_XET=1 python - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download(
    repo_id="Mysterious-Cart/crpucocr-khmer-1p5m", repo_type="dataset",
    local_dir="work/data",
    allow_patterns=["corpus.tar.part-*", "train.tsv", "eval_real.tsv", "SHA256SUMS"]))
PY
    # HF serves truncated LFS blobs occasionally and snapshot_download does not notice
    python deploy/verify_corpus.py work/data --repo "Mysterious-Cart/crpucocr-khmer-1p5m"
    ( cd work/data && cat corpus.tar.part-* | tar -xf - && echo EXTRACT-OK )
    ( cd work/data && rm -f corpus.tar.part-* )

    log "5/6 manifests"
    python scripts/build_token_bounded_manifest.py \
        --source work/data/train.tsv --out work/data/train_b.tsv \
        --n "$N_TRAIN" --max-tokens "$MAX_TOKENS" --root work/data \
        --no-header --candidates 2000000
    python scripts/build_token_bounded_manifest.py \
        --source work/data/eval_real.tsv --out work/data/dev_b.tsv \
        --n 2400 --max-tokens "$MAX_TOKENS" --root work/data \
        --no-header --candidates 9600
    wc -l work/data/train_b.tsv work/data/dev_b.tsv
fi

log "6/6 checkpoint + train"
cd "$WORK"
mkdir -p "runs/$RUN_NAME"
if [ ! -s "runs/$RUN_NAME/last.pth" ]; then
    curl -sSL --max-time 900 \
        -H "Authorization: Bearer $(cat "$HOME/.cache/huggingface/token")" \
        -o "runs/$RUN_NAME/last.pth" \
        "https://huggingface.co/$HF_CKPT/resolve/main/$HF_CKPT_FILE"
fi
ls -l "runs/$RUN_NAME/last.pth"

RESUME=()
if [ -s "runs/$RUN_NAME/last.pth" ]; then RESUME=(--resume "runs/$RUN_NAME/last.pth"); fi

# The Netra decoder warm start only matters for a fresh run; when resuming, the
# checkpoint already carries trained decoder weights.
INIT=()
if [ -s netra_best.pth ]; then INIT=(--init-decoder netra_best.pth); fi

# Same LR groups / schedule as the local run; batch raised for a 32 GB card.
# epoch 5 is re-run because the batch geometry changed (the trainer detects this).
python scripts/train.py \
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
