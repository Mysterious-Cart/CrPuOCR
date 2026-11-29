#!/usr/bin/env bash
# (A) Recovery test: is the 4e-4 collapse recoverable, or are the weights wrecked?
#     Load that checkpoint's full weights, train 1 epoch at the stable 7e-5 recipe.
#     Loss ~3.0 / CER ~65% => it was a bad step. Loss pinned ~5+ / CER 100% => dead.
# (B) Then the LR bisect (1 epoch each, decoder 2e-5, cross-attn fixed 1e-4).
set -uo pipefail
BASE=/workspace/crpucocr
cd "$BASE/work" || exit 1
mkdir -p logs runs

echo "=== RECOVERY from L4e_low/last.pth at 7e-5 $(date -u +%FT%TZ)" >> logs/recover.log
python "$BASE/scripts/train.py" \
  --train-manifest "$BASE/work/data/train_b.tsv" \
  --dev-manifest   "$BASE/work/data/dev_b.tsv" \
  --epochs 1 --warmup-epochs 0 \
  --batch-tokens 32768 --max-images 128 --attn-cap-elems 536870912 \
  --lr 7e-5 --decoder-lr-scale 0.1 --xattn-lr-scale 3 --mem-proj-lr-scale 1 \
  --token-dropout 0 --dropout 0.1 --pos-mode table \
  --num-workers 4 --train-probe 384 \
  --enc-d-model 448 --enc-layers 6 \
  --init-model "$BASE/work/runs/L4e_low/last.pth" \
  --device cuda:0 --out-dir "$BASE/work/runs/RECOVER_7e5" \
  >> logs/RECOVER_7e5.log 2>&1
echo "=== RECOVERY done rc=$?" >> logs/recover.log

run_arm () {
  local name="$1" lr="$2" dec="$3" xattn="$4"
  echo "=== BISECT $name base=$lr dec=$dec xattn_scale=$xattn $(date -u +%FT%TZ)" >> logs/bisect.log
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
