#!/usr/bin/env bash
# LR ladder on the 448/6L + adapter model: three rates from the proposed table,
# 2 epochs each at warmup 0 so a blow-up shows immediately (T1 diverged in one).
# Each arm writes work/runs/<name>; the log is work/logs/ladder.log.
set -uo pipefail
BASE=/workspace/crpucocr
cd "$BASE/work" || exit 1
mkdir -p logs runs
run_arm () {
  local name="$1" lr="$2" dec="$3" xattn="$4"
  echo "=== ARM $name  lr=$lr dec_scale=$dec xattn_scale=$xattn  $(date -u +%FT%TZ)" >> logs/ladder.log
  python "$BASE/scripts/train.py" \
    --train-manifest "$BASE/work/data/train_b.tsv" \
    --dev-manifest   "$BASE/work/data/dev_b.tsv" \
    --epochs 2 --warmup-epochs 0 \
    --batch-tokens 32768 --max-images 128 --attn-cap-elems 536870912 \
    --lr "$lr" --decoder-lr-scale "$dec" --xattn-lr-scale "$xattn" --mem-proj-lr-scale 1 \
    --token-dropout 0 --dropout 0.1 --pos-mode table \
    --num-workers 4 --train-probe 384 \
    --enc-d-model 448 --enc-layers 6 \
    --init-decoder "$BASE/best.pth" \
    --device cuda:0 --out-dir "runs/$name" \
    >> "logs/$name.log" 2>&1
  echo "=== ARM $name done rc=$?" >> logs/ladder.log
}

# IMPORTANT: train.py computes cross_attn_lr = base * dec_scale * xattn_scale, so the
# xattn scale is relative to the DECODER group, not the base LR. To hit an absolute
# cross-attn LR X, pass X / (base * dec):
#   3e-4 at (4e-4, 0.05) -> 15     4e-4 at (4e-4, 0.1) -> 10     1e-4 -> 5
# Lower bounds of the proposed table: decoder 2e-5, cross-attn 3e-4.
run_arm L4e_low  4e-4 0.05 15
# Upper bounds: decoder 4e-5, cross-attn 4e-4.
run_arm L4e_high 4e-4 0.1  10
# Cross-attention control at 1e-4: if only this one survives, the 3-4e-4 cross-attn
# rate is the blow-up, not the 4e-4 base LR.
run_arm L4e_x25  4e-4 0.05 5
echo "ALL ARMS DONE $(date -u +%FT%TZ)" >> logs/ladder.log
