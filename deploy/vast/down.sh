#!/usr/bin/env bash
# Destroy a Vast.ai instance and VERIFY it is gone (ack != gone).
# Usage: bash deploy/vast/down.sh <instance_id>
set -uo pipefail

ID="${1:?usage: down.sh <instance_id>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LEDGER="$HERE/ledger.tsv"

export PATH="$HOME/.local/bin:$PATH"
VAST_API_KEY="$(awk -F= '/^VASTAI_API_KEY=/{print $2}' \
  "$HOME/AppData/Local/hermes/profiles/eli/.env")"
export VAST_API_KEY

echo "==> destroying $ID (disk contents are irreversibly deleted)"
vastai destroy instance "$ID" 2>&1 | tail -3

echo "==> verifying"
for i in $(seq 1 10); do
  if vastai show instances --raw 2>/dev/null | grep -q "\"id\": *$ID\b"; then
    echo "    still listed (attempt $i), waiting 15s"
    sleep 15
  else
    echo "    ✓ verified gone"
    if [ -f "$LEDGER" ]; then
      awk -F'\t' -v id="$ID" 'BEGIN{OFS="\t"} $1==id{$5="destroyed"} {print}' "$LEDGER" > "$LEDGER.tmp" && mv "$LEDGER.tmp" "$LEDGER"
    fi
    exit 0
  fi
done
echo "    ✗ STILL LISTED after 150s — it may still be billing. Re-run or use the console."
exit 1
