#!/usr/bin/env bash
# Arm H: 35-epoch cosine (warmup 2) at the LR won by the ladder, with
# decoder-input token dropout 0.15. Usage on the instance:
#   bash exp_h.sh <base_lr> <dec_scale> <xattn_scale> <mem_scale>
set -uo pipefail
BASE=/workspace/crpucocr
BASE_LR="${1:-4e-4}"; DEC="${2:-0.05}"; XATTN="${3:-0.75}"; MEM="${4:-1.0}"
cd "$BASE/work" || exit 1
mkdir -p logs runs

python "$BASE/scripts/train.py" \
  --train-manifest "$BASE/work/data/train_b.tsv" \
  --dev-manifest   "$BASE/work/data/dev_b.tsv" \
  --epochs 35 --warmup-epochs 2 \
  --batch-tokens 32768 --max-images 128 --attn-cap-elems 536870912 \
  --lr "$BASE_LR" --decoder-lr-scale "$DEC" --xattn-lr-scale "$XATTN" --mem-proj-lr-scale "$MEM" \
  --token-dropout 0 --input-token-dropout 0.15 --dropout 0.1 --pos-mode table \
  --num-workers 4 --train-probe 384 \
  --enc-d-model 448 --enc-layers 6 \
  --init-decoder "$BASE/best.pth" \
  --device cuda:0 --out-dir "$BASE/work/runs/H_35ep_lr${BASE_LR}_x${XATTN}" \
  >> "$BASE/work/logs/H.log" 2>&1
