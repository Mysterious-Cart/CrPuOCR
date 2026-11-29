#!/usr/bin/env bash
# Arm G on a rented 5090: Netra-sized encoder (d448 x6L) + 448->384 memory adapter,
# E's recipe, cross-attn x3, adapter at pixel LR, 15 epochs, on the HF 100k corpus.
set -uo pipefail
BASE=/workspace/crpucocr
cd "$BASE/work" || exit 1
mkdir -p logs runs data

python "$BASE/scripts/train.py" \
  --train-manifest "$BASE/work/data/train_b.tsv" \
  --dev-manifest   "$BASE/work/data/dev_b.tsv" \
  --epochs 15 --warmup-epochs 0 \
  --batch-tokens 32768 --max-images 128 --attn-cap-elems 536870912 \
  --lr 7e-5 --decoder-lr-scale 0.1 --xattn-lr-scale 3 --mem-proj-lr-scale 1 \
  --token-dropout 0 --dropout 0.1 --pos-mode table \
  --num-workers 4 --train-probe 384 \
  --enc-d-model 448 --enc-layers 6 \
  --init-decoder /workspace/crpucocr/best.pth \
  --device cuda:0 --out-dir runs/G_5090_enc448_15ep \
  >> logs/G_5090.log 2>&1
