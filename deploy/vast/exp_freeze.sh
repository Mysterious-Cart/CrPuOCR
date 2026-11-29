#!/usr/bin/env bash
# Experiment: freeze the decoder for 3 epochs, run encoder AND cross-attention at a
# HIGH lr, then unfreeze. Tests whether a fast-adapting encoder + cross-attention can
# carry the fit while the decoder's Khmer prior is held fixed.
set -uo pipefail
ulimit -n 65536 2>/dev/null || true
cd /workspace/crpucocr/work

echo "=== waiting for the patch-arm chain to finish $(date -u +%FT%TZ)"
while pgrep -f "scripts/train.py" > /dev/null; do sleep 60; done
echo "=== GPU free, starting experiment $(date -u +%FT%TZ)"

python scripts/train.py \
  --train-manifest data/train_inst.tsv \
  --dev-manifest data/dev_inst.tsv \
  --epochs 6 --warmup-epochs 0 \
  --batch-tokens 32768 --max-images 128 --attn-cap-elems 536870912 \
  --lr 2e-4 \
  --decoder-lr-scale 0.1 \
  --xattn-lr-scale 10 \
  --freeze-decoder-epochs 3 \
  --num-workers 3 --device cuda:0 \
  --init-decoder /workspace/crpucocr/best.pth \
  --abort-on-xattn-drift 300 \
  --out-dir runs/EXP_FREEZE3 2>&1 | tee logs/exp_freeze3.log | grep -aE "^epoch |lr groups|UNFROZEN|WARNING"

echo "=== experiment done $(date -u +%FT%TZ)"
