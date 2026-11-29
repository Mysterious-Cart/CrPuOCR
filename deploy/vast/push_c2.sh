#!/usr/bin/env bash
# Push the verified subset to ssh3 (P16 instance) and prepare it, WITHOUT launching:
# the fixed job.sh is scp'd afterwards so the extraction cannot overwrite it.
set -uo pipefail
B=/c/Users/soeng/crpucocr-bundle
KEY=~/.ssh/id_ed25519_vast
SSHO="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=15 -o ConnectTimeout=15"
H=ssh3.vast.ai; P=22816

push_chunk() {
  local lf=$1 rf=$2 sz want got tries=0
  sz=$(stat -c %s "$lf"); want=$(md5sum "$lf" | cut -d' ' -f1)
  while [ $tries -lt 25 ]; do
    tries=$((tries+1))
    cur=$(ssh -i "$KEY" -p $P $SSHO root@$H "stat -c %s '$rf' 2>/dev/null || echo 0" 2>/dev/null | tail -1); cur=${cur:-0}
    if [ "$cur" -gt "$sz" ]; then ssh -i "$KEY" -p $P $SSHO root@$H "truncate -s 0 '$rf'"; cur=0; fi
    if [ "$cur" -lt "$sz" ]; then
      tail -c +$((cur+1)) "$lf" | ssh -i "$KEY" -p $P $SSHO root@$H "cat >> '$rf'" || sleep 2
      ssh -i "$KEY" -p $P $SSHO root@$H "truncate -s $sz '$rf' 2>/dev/null" || true
    fi
    got=$(ssh -i "$KEY" -p $P $SSHO root@$H "md5sum '$rf' 2>/dev/null | cut -d' ' -f1" 2>/dev/null | tail -1)
    [ "$got" = "$want" ] && { echo "chunk $(basename "$rf") ok"; return 0; }
    ssh -i "$KEY" -p $P $SSHO root@$H "truncate -s 0 '$rf'" 2>/dev/null || true
  done
  echo "chunk $(basename "$rf") FAILED"; return 1
}

d=parts.$$; rm -rf "$d"; mkdir -p "$d"; split -b 32M "$B/data_subset.tgz" "$d/c_"
ssh -i "$KEY" -p $P $SSHO root@$H "rm -rf /tmp/up && mkdir -p /tmp/up"
i=0; for c in "$d"/c_*; do i=$((i+1)); push_chunk "$c" "/tmp/up/$(printf '%03d' $i)" || exit 1; done
ssh -i "$KEY" -p $P $SSHO root@$H "cd /tmp/up && cat \$(ls|sort) > /workspace/crpucocr/data_subset.tgz"
rm -rf "$d"
R=$(ssh -i "$KEY" -p $P $SSHO root@$H "md5sum /workspace/crpucocr/data_subset.tgz | cut -d' ' -f1" | tail -1)
L=$(md5sum "$B/data_subset.tgz" | cut -d' ' -f1)
echo "local=$L remote=$R"
[ "$L" = "$R" ] || { echo "INTEGRITY_FAIL"; exit 1; }
echo "INTEGRITY_OK"
ssh -i "$KEY" -p $P $SSHO root@$H "cd /workspace/crpucocr && rm -rf subset work && tar xzf data_subset.tgz && mkdir -p work && tar xzf code.tgz -C work && cd work && mkdir -p data logs runs && { printf 'image\ttext\n'; awk -F'\t' -v OFS='\t' 'NR>1{print \"/workspace/crpucocr/subset/\"\$1, \$2}' ../subset/train.tsv; } > data/train_inst.tsv && { printf 'image\ttext\n'; awk -F'\t' -v OFS='\t' 'NR>1{print \"/workspace/crpucocr/subset/\"\$1, \$2}' ../subset/dev.tsv; } > data/dev_inst.tsv && echo train=\$(wc -l < data/train_inst.tsv) dev=\$(wc -l < data/dev_inst.tsv) img=\$(ls ../subset/img | wc -l)"
echo "PREPARED"
