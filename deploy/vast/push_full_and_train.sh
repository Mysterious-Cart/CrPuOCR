#!/usr/bin/env bash
# Push the FULL 105,868-line corpus to one instance (verified chunked upload), then run
# P8 and P16 on it — the same data the local MIX_QK50 run is training on.
#   usage: bash push_full_and_train.sh <host> <port>
set -uo pipefail
H=${1:?host}; P=${2:?port}
B=/c/Users/soeng/crpucocr-bundle
KEY=~/.ssh/id_ed25519_vast
SSHO="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=15 -o ConnectTimeout=15"
CH=32M      # 96 MB chunks never completed on this link; 32 MB did (7/7 for the subset)

rsh() { ssh -i "$KEY" -p "$P" $SSHO root@"$H" "$@"; }

push_chunk() {  # local remote
  local lf=$1 rf=$2 sz want got tries=0
  sz=$(stat -c %s "$lf"); want=$(md5sum "$lf" | cut -d' ' -f1)
  while [ $tries -lt 12 ]; do
    tries=$((tries+1))
    cur=$(rsh "stat -c %s '$rf' 2>/dev/null || echo 0" 2>/dev/null | tail -1); cur=${cur:-0}
    [ "$cur" -gt "$sz" ] && { rsh "truncate -s 0 '$rf'"; cur=0; }
    if [ "$cur" -lt "$sz" ]; then
      tail -c +$((cur+1)) "$lf" | rsh "cat >> '$rf'" || sleep 3
      rsh "truncate -s $sz '$rf' 2>/dev/null" || true
    fi
    got=$(rsh "md5sum '$rf' 2>/dev/null | cut -d' ' -f1" 2>/dev/null | tail -1)
    [ "$got" = "$want" ] && { echo "  $(basename "$rf") ok"; return 0; }
    rsh "truncate -s 0 '$rf'" 2>/dev/null || true
  done
  echo "  $(basename "$rf") FAILED"; return 1
}

echo "== pushing full corpus $(date -u +%FT%TZ)"
d=parts.$$; rm -rf "$d"; mkdir -p "$d"; split -b $CH "$B/data.tgz" "$d/c_"
rsh "rm -rf /tmp/full && mkdir -p /tmp/full"
i=0; for c in "$d"/c_*; do i=$((i+1)); push_chunk "$c" "/tmp/full/$(printf '%03d' $i)" || { echo "ABORT chunk $i"; exit 1; }; done
rsh "cd /tmp/full && cat \$(ls|sort) > /workspace/crpucocr/data.tgz"
rm -rf "$d"
L=$(md5sum "$B/data.tgz" | cut -d' ' -f1); R=$(rsh "md5sum /workspace/crpucocr/data.tgz | cut -d' ' -f1" | tail -1)
echo "local=$L remote=$R"; [ "$L" = "$R" ] || { echo INTEGRITY_FAIL; exit 1; }; echo INTEGRITY_OK

echo "== extracting $(date -u +%FT%TZ)"
rsh "cd /workspace/crpucocr && rm -rf data-img && mkdir -p data-img && tar xf data.tgz -C data-img && R=/workspace/crpucocr/data-img/crpuocr-data && cd work && { printf 'image\ttext\n'; sed \"s#/mnt/d/khmer-datasets#\$R#g\" data/train_mix.tsv | tail -n +2; } > data/train_full.tsv && { printf 'image\ttext\n'; sed \"s#/mnt/d/khmer-datasets#\$R#g\" data/dev_wsl.tsv | tail -n +2; } > data/dev_full.tsv && echo \"train=\$(wc -l < data/train_full.tsv) dev=\$(wc -l < data/dev_full.tsv) img=\$(find \$R -type f | wc -l)\""

echo "== training P8 then P16 on the full corpus $(date -u +%FT%TZ)"
rsh "cd /workspace/crpucocr/work && cp data/train_full.tsv data/train_inst.tsv && cp data/dev_full.tsv data/dev_inst.tsv && setsid nohup bash -c 'EPOCHS=30 PATCH=8 MAXI=128 MODE=arm bash deploy/vast/job.sh; cp runs/P8_TOK/best.pth runs/p8_full_best.pth 2>/dev/null; EPOCHS=30 PATCH=16 MAXI=512 MODE=arm bash deploy/vast/job.sh' > logs/full_both.log 2>&1 < /dev/null & sleep 5; echo launched"
echo "== ALL DISPATCHED $(date -u +%FT%TZ)"
