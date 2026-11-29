#!/usr/bin/env bash
# LR bisect between G's stable 7e-5 and the dead 4e-4, at fixed decoder 2e-5 and
# absolute cross-attn 1e-4 (the rate that survived the tray). One epoch per arm:
# divergence is binary (loss ~3.0 stable vs ~5.1 dead) and shows in epoch 0.
#
# xattn scale is relative to the decoder group: scale = 1e-4 / (base * 0.05).
set -uo pipefail
BASE=/workspace/crpucocr
cd "$BASE/work" || exit 1
mkdir -p logs runs
run_arm () {
  local name="$1" lr="$2" dec="$3" xattn="$4"
  echo "=== BISECT $name base=$lr dec=$dec xattn_scale=$xattn (abs $(python -c "print(f'{$lr*$dec*$xattn:.2e}')")) $(date -u +%FT%TZ)" >> logs/bisect.log
  python "$BASE/scripts/train.py" \
    --train-manifest "$BASE/work/data/train_b.tsv" \
    --dev-manifest   "$BASE/work/data/dev_b.tsv" \
    --epochs 1 --warmup-epochs 0 \
    --batch-tokens 32768 --max-images 128 --attn-cap-elems 536870912 \
    --lr "$lr" --decoder-lr-scale "$dec" --xattn-lr-scale "$xattn" --mem-proj-lr-scale 1 \
    --token-dropout 0 --dropout 0.1 --pos-mode table \
    --num-workers 4 --train-probe 384 \
    --enc-d-model 448 --enc-layers 6 \
    --init-decoder "$BASE/best.pth" \
    --device cuda:0 --out-dir "runs/$name" \
    >> "logs/$name.log" 2>&1
  echo "=== BISECT $name done rc=$?" >> logs/bisect.log
}
run_arm B1e-4     1.0e-4  0.05 20
run_arm B1p75e-4  1.75e-4 0.05 11.4286
run_arm B2p5e-4   2.5e-4  0.05 8
echo "BISECT DONE $(date -u +%FT%TZ)" >> logs/bisect.log
