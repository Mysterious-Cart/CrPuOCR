#!/usr/bin/env bash
# Runs on the instance: build trainer manifests from the extracted HF subset.
set -euo pipefail
cd /workspace/crpucocr
mkdir -p work/data
{
  printf 'image\ttext\n'
  awk -F'\t' -v OFS='\t' 'NR>1 {print "/workspace/crpucocr/subset/" $1, $2}' subset/train.tsv
} > work/data/train_inst.tsv
{
  printf 'image\ttext\n'
  awk -F'\t' -v OFS='\t' 'NR>1 {print "/workspace/crpucocr/subset/" $1, $2}' subset/dev.tsv
} > work/data/dev_inst.tsv
wc -l work/data/train_inst.tsv work/data/dev_inst.tsv
head -2 work/data/train_inst.tsv
for i in 1 1000 50000; do f=$(awk -F'\t' -v n=$i 'NR==n+1{print $1}' work/data/train_inst.tsv); [ -n "$f" ] && { [ -f "$f" ] && echo "OK $f" || echo "MISSING $f"; }; done
