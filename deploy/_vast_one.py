"""Dump SSH-relevant fields for one Vast instance (API says v1)."""
import json
import sys

data = json.load(sys.stdin)
insts = data.get("instances", data) if isinstance(data, dict) else data
want = sys.argv[1] if len(sys.argv) > 1 else None
for i in insts:
    if want and str(i.get("id")) != str(want):
        continue
    print("id", i.get("id"), "status", i.get("actual_status"),
          "cur_state", i.get("cur_state"))
    for k in ("ssh_host", "ssh_port", "public_ipaddr", "ports", "jupyter_port",
              "image_uuid", "template_hash_id", "machine_id", "start_date",
              "status_msg", "disk_space", "extra_env"):
        v = i.get(k)
        if v not in (None, "", [], {}):
            print(f"  {k}: {v}")
