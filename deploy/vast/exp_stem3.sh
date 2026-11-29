#!/usr/bin/env bash
# Queued after the current (dropout, single-conv) experiment: 15 epochs with the
# 3-layer conv stem. Everything else identical, so the stem is the only variable.
set -uo pipefail
ulimit -n 65536 2>/dev/null || true
cd /workspace/crpucocr/work

echo "=== waiting for the current experiment $(date -u +%FT%TZ)"
while pgrep -f "scripts/train.py" > /dev/null; do sleep 60; done
echo "=== free, starting stem-3 run $(date -u +%FT%TZ)"

python scripts/train.py \
  --train-manifest data/train_inst.tsv --dev-manifest data/dev_inst.tsv \
  --epochs 15 --warmup-epochs 0 \
  --batch-tokens 32768 --max-images 128 --attn-cap-elems 536870912 \
  --lr 2e-4 --decoder-lr-scale 0.1 --xattn-lr-scale 15 \
  --freeze-decoder-epochs 6 --token-dropout 0.15 --stem-layers 3 \
  --num-workers 3 --device cuda:0 \
  --init-decoder /workspace/crpucocr/best.pth \
  --abort-on-xattn-drift 300 \
  --out-dir runs/STEM3_15EP 2>&1 | tee logs/stem3.log | grep -aE "^epoch |lr groups|dropout|UNFROZEN|WARNING"
echo "=== done $(date -u +%FT%TZ)"
