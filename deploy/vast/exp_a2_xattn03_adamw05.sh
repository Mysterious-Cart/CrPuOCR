#!/usr/bin/env bash
# Arm F (5090): A2's recipe with two changes the user asked for -
#   cross-attention LR scale  0.1 -> 0.3   (7e-7 -> 2.1e-6)
#   Adam (no WD) -> AdamW with weight decay 0.05
# Everything else is A2 verbatim: lr 7e-5, decoder x0.1, warmup 2 epochs, cosine,
# encoder-token dropout 0.15, dropout 0.1, patch 8, 32768 tokens, 10 epochs,
# decoder warm-started from Netra L10_5e5. Greedy CER now decodes WITH a
# repetition penalty of 1.2 so the loop artefact is measured, not just reported.
set -uo pipefail
ulimit -n 65536 2>/dev/null || true
cd /workspace/crpucocr/work || { echo "no work dir"; exit 1; }
mkdir -p logs runs

echo "=== $(date -u +%FT%TZ) arm F: xattn x0.3 + AdamW wd 0.05"
echo "=== manifests"
wc -l data/train_inst.tsv data/dev_inst.tsv 2>/dev/null
head -2 data/train_inst.tsv 2>/dev/null | cut -c1-120

python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no-gpu")
PY

python scripts/train.py \
  --train-manifest data/train_inst.tsv \
  --dev-manifest data/dev_inst.tsv \
  --epochs 10 --warmup-epochs 2 \
  --batch-tokens 32768 --max-images 128 --attn-cap-elems 536870912 \
  --lr 7e-5 --decoder-lr-scale 0.1 --xattn-lr-scale 0.3 \
  --optimizer adamw --weight-decay 0.05 \
  --token-dropout 0.15 --dropout 0.1 --pos-mode table \
  --num-workers 3 --train-probe 384 \
  --repetition-penalty 1.2 \
  --init-decoder /workspace/crpucocr/best.pth \
  --device cuda:0 \
  --out-dir runs/F_xattn03_adamw05
echo "=== job exited rc=$? $(date -u +%FT%TZ)"
