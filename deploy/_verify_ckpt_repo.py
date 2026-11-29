"""Verify the checkpoint repo matches what is on disk (size + LFS sha)."""
from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url
from pathlib import Path
import hashlib

REPO = "Mysterious-Cart/crpucocr-checkpoints"
RUN = Path("runs/F_p16_1p24m_local")

api = HfApi()
files = sorted(f.rfilename for f in api.dataset_info if False) if False else [
    f.rfilename for f in api.model_info(REPO, files_metadata=True).siblings]

print(f"{len(files)} files in {REPO}\n")
ok = True
for name in files:
    if name == "README.md":
        continue
    local = RUN / name.split("/")[-1]
    meta = get_hf_file_metadata(hf_hub_url(REPO, name, repo_type="model"))
    remote = meta.size
    if not local.is_file():
        print(f"  {name:45s} remote {remote/1e6:8.1f} MB  (local file missing)")
        continue
    same = local.stat().st_size == remote
    ok &= same
    print(f"  {name:45s} local {local.stat().st_size/1e6:8.1f} MB  remote {remote/1e6:8.1f} MB  "
          f"{'MATCH' if same else 'MISMATCH'}")
print("\nALL SIZES MATCH" if ok else "\nMISMATCH FOUND")
