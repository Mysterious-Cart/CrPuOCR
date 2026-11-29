#!/usr/bin/env bash
# Run P8 then P16 sequentially on one card, 20 epochs each.
set -uo pipefail
cd /workspace/crpucocr/work
echo "=== chain start $(date -u +%FT%TZ)"
EPOCHS=20 PATCH=8  MAXI=128 MODE=arm bash deploy/vast/job.sh
echo "=== P8 done $(date -u +%FT%TZ)"
EPOCHS=20 PATCH=16 MAXI=512 MODE=arm bash deploy/vast/job.sh
echo "=== P16 done $(date -u +%FT%TZ)"
for a in P8_TOK P16_TOK; do printf "%-8s " "$a"; grep -aoE "best teacher-forced CER=[0-9.]+" "logs/job.log" 2>/dev/null | tail -1; done
echo "=== ALL DONE"
