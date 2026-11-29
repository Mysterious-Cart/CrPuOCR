#!/usr/bin/env bash
# Verified, resumable deploy of the subset bundle to ONE instance.
#   usage: bash push_any.sh <host> <port> [keep_full]
# Pushes code.tgz + best.pth + data_subset.tgz in 32 MB md5-checked chunks, verifies the
# assembled tarball, extracts it, and writes header-correct manifests. Does NOT launch.
set -uo pipefail
H=${1:?host}; P=${2:?port}
B=/c/Users/soeng/crpucocr-bundle
KEY=~/.ssh/id_ed25519_vast
SSHO="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=15 -o ConnectTimeout=15"

rsh() { ssh -i "$KEY" -p "$P" $SSHO root@"$H" "$@"; }

push_chunk() {  # local remote
  local lf=$1 rf=$2 sz want got tries=0
  sz=$(stat -c %s "$lf"); want=$(md5sum "$lf" | cut -d' ' -f1)
  while [ $tries -lt 20 ]; do
    tries=$((tries+1))
    cur=$(rsh "stat -c %s '$rf' 2>/dev/null || echo 0" 2>/dev/null | tail -1); cur=${cur:-0}
    [ "$cur" -gt "$sz" ] && { rsh "truncate -s 0 '$rf'"; cur=0; }
    if [ "$cur" -lt "$sz" ]; then
      tail -c +$((cur+1)) "$lf" | rsh "cat >> '$rf'" || sleep 2
      rsh "truncate -s $sz '$rf' 2>/dev/null" || true
    fi
    got=$(rsh "md5sum '$rf' 2>/dev/null | cut -d' ' -f1" 2>/dev/null | tail -1)
    [ "$got" = "$want" ] && { echo "  $(basename "$rf") ok"; return 0; }
    rsh "truncate -s 0 '$rf'" 2>/dev/null || true
  done
  echo "  $(basename "$rf") FAILED"; return 1
}

push_file() {  # local remote
  local lf=$1 rf=$2 d=parts.$$ sz
  sz=$(stat -c %s "$lf")
  if [ "$sz" -le 40000000 ]; then push_chunk "$lf" "$rf"; return $?; fi
  rm -rf "$d"; mkdir -p "$d"; split -b 32M "$lf" "$d/c_"
  rsh "rm -rf /tmp/up && mkdir -p /tmp/up"
  local i=0
  for c in "$d"/c_*; do i=$((i+1)); push_chunk "$c" "/tmp/up/$(printf '%03d' $i)" || { rm -rf "$d"; return 1; }; done
  rsh "cd /tmp/up && cat \$(ls|sort) > '$rf'"; rm -rf "$d"
  [ "$(rsh "md5sum '$rf' | cut -d' ' -f1" | tail -1)" = "$(md5sum "$lf" | cut -d' ' -f1)" ] \
    && echo "  $(basename "$rf") verified" || { echo "  $(basename "$rf") MISMATCH"; return 1; }
}

echo "== freeing disk + pushing to $H:$P"
rsh 'rm -f /workspace/crpucocr/data.tgz /workspace/crpucocr/data_subset.tgz; mkdir -p /workspace/crpucocr/logs'
push_file "$B/code.tgz" /workspace/crpucocr/code.tgz || exit 1
push_file "$B/best.pth" /workspace/crpucocr/best.pth || exit 1
push_file "$B/data_subset.tgz" /workspace/crpucocr/data_subset.tgz || exit 1

echo "== extracting + manifests (header included)"
rsh "cd /workspace/crpucocr && rm -rf subset work && tar xzf data_subset.tgz && mkdir -p work && tar xzf code.tgz -C work && cd work && mkdir -p data logs runs && { printf 'image\ttext\n'; awk -F'\t' -v OFS='\t' 'NR>1{print \"/workspace/crpucocr/subset/\"\$1, \$2}' ../subset/train.tsv; } > data/train_inst.tsv && { printf 'image\ttext\n'; awk -F'\t' -v OFS='\t' 'NR>1{print \"/workspace/crpucocr/subset/\"\$1, \$2}' ../subset/dev.tsv; } > data/dev_inst.tsv && echo \"train=\$(wc -l < data/train_inst.tsv) dev=\$(wc -l < data/dev_inst.tsv) img=\$(ls ../subset/img | wc -l)\" && head -1 data/train_inst.tsv"
echo "== READY (not launched)"
