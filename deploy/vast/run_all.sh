#!/usr/bin/env bash
# Everything on the rented 5090: continue MIX_QK50, then the patch-size arms.
#
# Stage 1 uses train_ddp.py with --nproc_per_node=1 because that is the only trainer
# with resume support; world=1 means no NCCL peers, so the instability we hit locally
# cannot occur. batch_tokens is doubled to 65536 because the local run was 32k PER
# RANK across 2 ranks (64k effective) and we want the same effective batch.
set -uo pipefail
cd /workspace/crpucocr/work
LOG=logs/run_all.log
mkdir -p logs runs data

echo "===== $(date -u +%FT%TZ) stage 1: resume MIX_QK50 =====" >> "$LOG"
CRPUOCR_RESUME=/workspace/crpucocr/mix_qk50_ep23.pth \
torchrun --nproc_per_node=1 --master_port=29701 scripts/train_ddp.py \
  --train-manifest data/train_inst.tsv \
  --dev-manifest data/dev_inst.tsv \
  --epochs 50 --warmup-epochs 0 \
  --batch-tokens 65536 --attn-cap-elems 1073741824 \
  --lr 7e-5 --num-workers 6 --device cuda:0 \
  --init-decoder /workspace/crpucocr/best.pth \
  --decoder-lr-scale 0.1 --xattn-lr-scale 0.1 \
  --qk-norm --abort-on-xattn-drift 300 \
  --out-dir runs/MIX_QK50 >> "$LOG" 2>&1
echo "===== stage 1 exited rc=$? $(date -u +%FT%TZ) =====" >> "$LOG"

# Stage 2/3: patch arms. max_images scales with patch size so the TOKEN budget binds
# in both (at a fixed 64 the token budget never bound at patch 16).
for spec in "P8_TOK:8:128" "P16_TOK:16:512"; do
  name=${spec%%:*}; rest=${spec#*:}; patch=${rest%%:*}; maxi=${rest##*:}
  echo "===== $(date -u +%FT%TZ) $name patch=$patch max_images=$maxi =====" >> "$LOG"
  python scripts/train.py \
    --train-manifest data/train_inst.tsv \
    --dev-manifest data/dev_inst.tsv \
    --epochs 6 --warmup-epochs 0 \
    --batch-tokens 32768 --max-images "$maxi" --attn-cap-elems 536870912 \
    --lr 7e-5 --num-workers 6 --device cuda:0 \
    --patch-size "$patch" \
    --init-decoder /workspace/crpucocr/best.pth \
    --decoder-lr-scale 0.1 --xattn-lr-scale 0.1 \
    --qk-norm --abort-on-xattn-drift 300 \
    --out-dir "runs/$name" >> "$LOG" 2>&1
  echo "===== $name exited rc=$? $(date -u +%FT%TZ) =====" >> "$LOG"
done

echo "===== ALL DONE $(date -u +%FT%TZ) =====" >> "$LOG"
grep -aE "^epoch |best teacher" "$LOG" | tail -20 >> "$LOG"
