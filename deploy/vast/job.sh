#!/usr/bin/env bash
# One training job per instance, selected by MODE.
#   MODE=resume            continue MIX_QK50 from the uploaded epoch-23 checkpoint
#   MODE=arm PATCH=8|16    run that patch-size arm (MAXI sets the image cap)
set -uo pipefail
# DataLoader workers exhaust the default fd limit on these containers
# ("Too many open files. Communication with the workers is no longer possible").
ulimit -n 65536 2>/dev/null || ulimit -n 32768 2>/dev/null || true
cd /workspace/crpucocr/work
mkdir -p logs runs

COMMON=(--train-manifest data/train_inst.tsv --dev-manifest data/dev_inst.tsv
        --warmup-epochs 0 --num-workers 3 --device cuda:0
        --init-decoder /workspace/crpucocr/best.pth
        --decoder-lr-scale 0.1 --xattn-lr-scale 0.1
        --abort-on-xattn-drift 300)
# NOTE: no --qk-norm. The weights being resumed/transferred were trained before the
# DDP flag bug was fixed, so they contain no q_norm/k_norm tensors; asking for them
# now would abort on the missing-key check.

if [ "${MODE:-arm}" = "resume" ]; then
  echo "=== MIX_QK50 resume from epoch 23 $(date -u +%FT%TZ)"
  # world=1: the DDP trainer is the only one with resume support, and with a single
  # process there are no NCCL peers to deadlock. 65536 tokens matches the 64k
  # effective batch the local 2-rank run used (32k per rank).
  CRPUOCR_RESUME=/workspace/crpucocr/mix_qk50_ep23.pth \
  torchrun --nproc_per_node=1 --master_port=29711 scripts/train_ddp.py \
    "${COMMON[@]}" --epochs 50 --batch-tokens 65536 --attn-cap-elems 1073741824 \
    --lr 7e-5 --out-dir runs/MIX_QK50
else
  PATCH=${PATCH:?PATCH required}; MAXI=${MAXI:?MAXI required}
  echo "=== arm patch=$PATCH max_images=$MAXI epochs=${EPOCHS:-6} $(date -u +%FT%TZ)"
  python scripts/train.py \
    "${COMMON[@]}" --epochs "${EPOCHS:-6}" --batch-tokens 32768 --max-images "$MAXI" \
    --attn-cap-elems 536870912 --lr 7e-5 --patch-size "$PATCH" \
    --out-dir "runs/P${PATCH}_TOK"
fi
echo "=== job exited rc=$? $(date -u +%FT%TZ)"
