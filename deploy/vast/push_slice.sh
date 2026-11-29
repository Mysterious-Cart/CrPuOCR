#!/usr/bin/env bash
# One upload slice: read the remote offset, append for SECONDS, report the delta.
# Called repeatedly; every call resumes exactly where the last one stopped, so a
# timeout costs nothing. This is the pattern that actually moves bytes on this box.
set -uo pipefail
F=/c/Users/soeng/crpucocr-bundle/data_subset.tgz
K=$HOME/.ssh/id_ed25519_vast
H=ssh7.vast.ai
P=39354
T=2859294720
SECONDS_LIMIT=${1:-300}

size() {
    ssh -i "$K" -p "$P" -o StrictHostKeyChecking=no -o ConnectTimeout=20 \
        -o ServerAliveInterval=20 root@$H "stat -c %s /workspace/crpucocr/data_subset.tgz 2>/dev/null || echo 0" \
        2>/dev/null | tr -d '\r' | tail -1
}

BEFORE=$(size); BEFORE=${BEFORE:-0}
if [ "$BEFORE" -ge "$T" ]; then
    echo "already complete: $BEFORE"
    exit 0
fi

timeout "$SECONDS_LIMIT" bash -c "tail -c +$((BEFORE + 1)) '$F' | ssh -i '$K' -p $P -o StrictHostKeyChecking=no -o ServerAliveInterval=20 root@$H 'cat >> /workspace/crpucocr/data_subset.tgz'" 2>/dev/null
AFTER=$(size); AFTER=${AFTER:-0}

echo "before=$BEFORE after=$AFTER moved=$(( (AFTER - BEFORE) / 1048576 ))MB pct=$(( AFTER * 100 / T ))% remaining=$(( (T - AFTER) / 1048576 ))MB"
