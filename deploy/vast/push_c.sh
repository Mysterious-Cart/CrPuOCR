#!/usr/bin/env bash
# Chunked, verified upload. The plain append loop overshot (a stale size read made it
# re-append a tail), so each 32 MB chunk is pushed then truncated to its exact size and
# md5-checked remotely; mismatches restart that chunk from zero.
set -uo pipefail
B=/c/Users/soeng/crpucocr-bundle
KEY=~/.ssh/id_ed25519_vast
SSHO="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=15 -o ConnectTimeout=15"
CH=32M

push_chunk() { # host port local remote
  local h=$1 p=$2 lf=$3 rf=$4 sz want got tries=0
  sz=$(stat -c %s "$lf"); want=$(md5sum "$lf" | cut -d' ' -f1)
  while [ $tries -lt 25 ]; do
    tries=$((tries+1))
    cur=$(ssh -i "$KEY" -p "$p" $SSHO root@"$h" "stat -c %s '$rf' 2>/dev/null || echo 0" 2>/dev/null | tail -1); cur=${cur:-0}
    if [ "$cur" -gt "$sz" ]; then ssh -i "$KEY" -p "$p" $SSHO root@"$h" "truncate -s 0 '$rf'"; cur=0; fi
    if [ "$cur" -lt "$sz" ]; then
      tail -c +$((cur+1)) "$lf" | ssh -i "$KEY" -p "$p" $SSHO root@"$h" "cat >> '$rf'" || sleep 2
      ssh -i "$KEY" -p "$p" $SSHO root@"$h" "truncate -s $sz '$rf' 2>/dev/null" || true
    fi
    got=$(ssh -i "$KEY" -p "$p" $SSHO root@"$h" "md5sum '$rf' 2>/dev/null | cut -d' ' -f1" 2>/dev/null | tail -1)
    [ "$got" = "$want" ] && { echo "      chunk $(basename "$rf") ok (try $tries)"; return 0; }
    ssh -i "$KEY" -p "$p" $SSHO root@"$h" "truncate -s 0 '$rf'" 2>/dev/null || true
  done
  echo "      chunk $(basename "$rf") FAILED"; return 1
}

push_file() { # host port local remote
  local h=$1 p=$2 lf=$3 rf=$4 d=parts.$$
  rm -rf "$d"; mkdir -p "$d"; split -b $CH "$lf" "$d/c_"
  ssh -i "$KEY" -p "$p" $SSHO root@"$h" "rm -rf /tmp/up && mkdir -p /tmp/up"
  local i=0 ok=0
  for c in "$d"/c_*; do
    i=$((i+1))
    push_chunk "$h" "$p" "$c" "/tmp/up/$(printf '%03d' $i)" || { ok=1; }
  done
  [ $ok -eq 0 ] || { echo "   ABORT: a chunk failed"; rm -rf "$d"; return 1; }
  ssh -i "$KEY" -p "$p" $SSHO root@"$h" "cd /tmp/up && cat \$(ls | sort) > '$rf' && md5sum '$rf' | cut -d' ' -f1"
  rm -rf "$d"
  [ "$(ssh -i "$KEY" -p "$p" $SSHO root@"$h" "md5sum '$rf' | cut -d' ' -f1" 2>/dev/null | tail -1)" = "$(md5sum "$lf" | cut -d' ' -f1)" ] \
    && echo "   $(basename "$rf") verified" || { echo "   $(basename "$rf") MISMATCH"; return 1; }
}

echo "=== pushing subset to ssh9 $(date +%H:%M)"
push_file ssh3.vast.ai 22816 "$B/data_subset.tgz" /workspace/crpucocr/data_subset.tgz && \
  ssh -i "$KEY" -p 22816 $SSHO root@ssh3.vast.ai "cd /workspace/crpucocr && rm -rf subset work && tar xzf data_subset.tgz && mkdir -p work && tar xzf code.tgz -C work && cd work && mkdir -p data logs runs && awk -F'\t' -v OFS='\t' 'NR>1{print \"/workspace/crpucocr/subset/\"\$1, \$2}' ../subset/train.tsv > data/train_inst.tsv && awk -F'\t' -v OFS='\t' 'NR>1{print \"/workspace/crpucocr/subset/\"\$1, \$2}' ../subset/dev.tsv > data/dev_inst.tsv && echo train=\$(wc -l < data/train_inst.tsv) dev=\$(wc -l < data/dev_inst.tsv) img=\$(ls ../subset/img | wc -l) && setsid nohup env MODE=arm PATCH=16 MAXI=512 bash deploy/vast/job.sh > logs/job.log 2>&1 < /dev/null & sleep 8; tail -2 logs/job.log"
echo "=== done $(date +%H:%M)"
