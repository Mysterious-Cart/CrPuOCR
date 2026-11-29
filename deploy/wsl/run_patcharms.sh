#!/usr/bin/env bash
# Queue the token-matched patch-size A/B behind whatever is currently training.
#
# The Vast arms were not compute-matched: max_images=64 capped every batch, so at
# patch 16 a batch held only ~5.4k tokens instead of 32k. Here max_images scales with
# patch size so the TOKEN budget is what binds in all three arms.
#
# Runs p8 and p12 in parallel (one per GPU), then p16 on whichever GPU frees first.
set -uo pipefail
cd /home/soeng/crpuocr
source /home/soeng/crpuocr-venv/bin/activate
export OMP_NUM_THREADS=1

EPOCHS=${EPOCHS:-6}
BATCH=32768
CAP=536870912
CKPT=/mnt/d/khmer-datasets/netra-runs/models/L10_5e5/best.pth
LOGS=/home/soeng/crpuocr/runs/patcharms
mkdir -p "$LOGS"

# ---- 1. wait for the current run to stop for good -------------------------------
idle=0
while [ "$idle" -lt 3 ]; do
  if pgrep -f "train_ddp.py" > /dev/null; then
    idle=0
  else
    idle=$((idle + 1))
  fi
  sleep 60
done
echo "$(date -u +%FT%TZ) queue: current run finished, starting arms" >> "$LOGS/queue.log"

run_arm () {   # name patch max_images gpu
  local name=$1 patch=$2 maxi=$3 gpu=$4
  echo "$(date -u +%FT%TZ) START $name patch=$patch max_images=$maxi $gpu" >> "$LOGS/queue.log"
  python scripts/train.py \
    --train-manifest data/train_mix_local.tsv \
    --dev-manifest data/dev_local.tsv \
    --epochs "$EPOCHS" --warmup-epochs 0 \
    --batch-tokens "$BATCH" --max-images "$maxi" --attn-cap-elems "$CAP" \
    --lr 7e-5 --num-workers 3 --device "$gpu" \
    --patch-size "$patch" \
    --init-decoder "$CKPT" --decoder-lr-scale 0.1 --xattn-lr-scale 0.1 \
    --qk-norm --abort-on-xattn-drift 300 \
    --out-dir "runs/$name" > "$LOGS/$name.log" 2>&1
  echo "$(date -u +%FT%TZ) END $name rc=$?" >> "$LOGS/queue.log"
}

# ---- 2. p8 and p12 concurrently, one per card ----------------------------------
run_arm P8_TOK  8  128 cuda:0 &
run_arm P12_TOK 12 256 cuda:1 &
wait

# ---- 3. p16 alone once both are done -------------------------------------------
run_arm P16_TOK 16 512 cuda:0

# ---- 4. summary ---------------------------------------------------------------
{
  echo "================ TOKEN-MATCHED ARM SUMMARY ================"
  for a in P8_TOK P12_TOK P16_TOK; do
    printf "%-9s " "$a"
    grep -aoE "best teacher-forced CER=[0-9.]+" "$LOGS/$a.log" | tail -1
  done
} >> "$LOGS/queue.log"
echo "$(date -u +%FT%TZ) queue: all arms done" >> "$LOGS/queue.log"
