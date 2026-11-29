#!/usr/bin/env bash
# Run the patch-size A/B arms sequentially on a single rented GPU.
# Each arm: 6 epochs, warm-started decoder, QK-norm, 32k token budget, drift guard.
set -uo pipefail
cd /workspace/crpucocr/work

EPOCHS=${EPOCHS:-6}
BATCH=${BATCH:-32768}
CKPT=../best.pth

run_arm () {
  local name=$1 patch=$2 out="runs/$1"
  echo "=============================================================="
  echo "ARM $name  patch=$patch  epochs=$EPOCHS  batch_tokens=$BATCH"
  echo "=============================================================="
  date -u +"start %H:%M:%S"
  python scripts/train.py \
    --train-manifest data/train_mix_local_inst.tsv \
    --dev-manifest data/dev_local_inst.tsv \
    --epochs "$EPOCHS" --warmup-epochs 0 \
    --batch-tokens "$BATCH" --attn-cap-elems 536870912 \
    --lr 7e-5 --num-workers 4 --device cuda:0 \
    --patch-size "$patch" \
    --init-decoder "$CKPT" --decoder-lr-scale 0.1 --xattn-lr-scale 0.1 \
    --qk-norm --abort-on-xattn-drift 300 \
    --out-dir "$out" > "logs/$name.log" 2>&1
  echo "exit=$? $(date -u +%H:%M:%S)"
  grep -aE "^epoch |best teacher" "logs/$name.log" | tail -3 || true
}

run_arm P8_CTRL   8
run_arm P12_MID   12
run_arm P16_NAVIT 16

echo
echo "================ SUMMARY ================"
for a in P8_CTRL P12_MID P16_NAVIT; do
  printf "%-10s " "$a"
  grep -aoE "best teacher-forced CER=[0-9.]+" "logs/$a.log" | tail -1 || echo "(no result)"
done
echo "artifacts in runs/*/best.pth"
