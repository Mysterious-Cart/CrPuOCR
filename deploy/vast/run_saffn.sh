#!/usr/bin/env bash
# sa_ffn freeze test: pin decoder self-attention + FFN, train cross-attention at 3e-4
# WITH warmup (the missing ingredient in the failed attempt), full corpus, patch 8.
set -uo pipefail
ulimit -n 65536 2>/dev/null || true
cd /workspace/crpucocr/work
mkdir -p logs runs
python scripts/train.py \
  --train-manifest data/train_inst.tsv --dev-manifest data/dev_inst.tsv \
  --epochs 40 --warmup-epochs 2 \
  --batch-tokens 32768 --max-images 128 --attn-cap-elems 536870912 \
  --patch-size 8 --stem-layers 1 \
  --lr 2e-4 --decoder-lr-scale 0.1 --xattn-lr-scale 15 \
  --freeze-decoder-epochs 6 --freeze-decoder-mode sa_ffn \
  --token-dropout 0.15 --num-workers 3 --device cuda:0 \
  --init-decoder /workspace/crpucocr/best.pth \
  --abort-on-xattn-drift 300 \
  --out-dir runs/SAFFN_W40EP > logs/saffn_w.log 2>&1
echo "EXIT=$?" >> logs/saffn_w.log
