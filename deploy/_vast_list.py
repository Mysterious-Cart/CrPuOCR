"""Print active Vast instances: status, GPU, price, uptime, running cost."""
import json
import sys
import time

data = json.load(sys.stdin)
insts = data.get("instances", data) if isinstance(data, dict) else data
print(f"active instances: {len(insts)}\n")
now = time.time()
total = 0.0
for i in insts:
    start = i.get("start_date") or now
    hours = (now - start) / 3600
    dph = float(i.get("dph_total") or 0)
    spent = hours * dph
    total += spent
    print(f"id={i.get('id')}  status={i.get('actual_status')}  "
          f"{i.get('gpu_name')} x{i.get('num_gpus')}")
    print(f"  label : {i.get('label')}")
    print(f"  ssh   : {i.get('ssh_host')}:{i.get('ssh_port')}  ip={i.get('public_ipaddr')}")
    print(f"  price : ${dph:.3f}/h   up {hours:.1f} h   spent ~${spent:.2f}")
    print(f"  image : {i.get('image_uuid')}")
    print(f"  disk  : {i.get('disk_space')} GB\n")
print(f"total spent on running instances: ~${total:.2f}")
