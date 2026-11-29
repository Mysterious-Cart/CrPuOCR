"""Execute a notebook's code cells in one namespace (no Jupyter needed).

    python notebooks/_exec_nb.py notebooks/03_eval.ipynb
    python notebooks/_exec_nb.py notebooks/01_data_prep.ipynb --after0 "CONFIG['mode']='raw'"

--after0 runs a small statement after the first cell, so a notebook can be tested
without downloading the full corpus.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook")
    ap.add_argument("--after0", default=None)
    args = ap.parse_args()

    nb = json.loads(Path(args.notebook).read_text(encoding="utf-8"))
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    ns: dict = {"__name__": "__main__"}
    for i, cell in enumerate(cells):
        src = "".join(cell["source"])
        print(f"\n===== cell {i} =====", flush=True)
        try:
            exec(compile(src, f"{Path(args.notebook).name}#{i}", "exec"), ns)
        except Exception:
            traceback.print_exc()
            print(f"FAILED at cell {i} of {args.notebook}")
            return 1
        if i == 0 and args.after0:
            print(f"--- after0: {args.after0}")
            exec(args.after0, ns)
    print(f"\nOK: {args.notebook} ({len(cells)} code cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
