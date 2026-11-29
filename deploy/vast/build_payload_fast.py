"""Assemble data_subset.tgz without staging: stream straight from the package dir.

Layout produced (what push_any.sh expects):
    subset/train.tsv     image column = img/<source>/<file>.jpg
    subset/dev.tsv
    subset/img/<source>/<file>.jpg

The transform rewrites the package's `images/khmer/...` prefix to `subset/img/...`
so no copy or hardlink pass is needed (cross-volume hardlinks stalled on this box).
"""

import csv
import os
import subprocess
import sys
import tarfile
from pathlib import Path

BUNDLE = Path(r"C:/Users/soeng/crpucocr-bundle")
PKG = Path(r"D:/khmer-datasets/bilingual-package")
MARK = "bilingual-package/"
TGZ = BUNDLE / "data_subset.tgz"

csv.field_size_limit(10 ** 9)

MANIFESTS = {
    "train.tsv": r"D:/khmer-datasets/bilingual-filtered/train_106k_khmer.tsv",
    "dev.tsv": r"D:/khmer-datasets/bilingual-filtered/dev_khmer_tb.tsv",
}


def rel(p: str) -> str:
    return p.replace("\\", "/").split(MARK, 1)[1]


def main() -> int:
    (BUNDLE / "subset").mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for name, src in MANIFESTS.items():
        out = BUNDLE / "subset" / name
        n = 0
        with open(src, newline="", encoding="utf-8") as f, open(out, "w", newline="", encoding="utf-8") as w:
            wr = csv.writer(w, delimiter="\t", lineterminator="\n")
            wr.writerow(["image", "text"])
            for row in csv.DictReader(f, delimiter="\t"):
                r = rel(row["image"])
                paths.append(r)
                wr.writerow(["img/" + r.split("images/khmer/", 1)[-1], row["text"]])
                n += 1
        print(f"{name}: {n} rows")

    uniq = list(dict.fromkeys(paths))
    lst = BUNDLE / "filelist.txt"
    lst.write_text("\n".join(uniq) + "\n", encoding="utf-8")
    print(f"unique images {len(uniq)}")

    if TGZ.exists():
        TGZ.unlink()
    cmd = [
        "tar", "-cf", str(TGZ),
        "-C", str(PKG),
        "-T", str(lst),
        "--transform", "s|^images/khmer/|subset/img/|",
    ]
    print("tarring ...", flush=True)
    rc = subprocess.call(cmd)
    print(f"tar rc={rc} size={TGZ.stat().st_size / 1e9:.2f} GB")
    if rc != 0:
        return rc

    # append the manifests (uncompressed tar allows -r)
    subprocess.check_call(["tar", "-rf", str(TGZ), "-C", str(BUNDLE),
                           "subset/train.tsv", "subset/dev.tsv"])

    with tarfile.open(TGZ) as t:
        names = t.getnames()
    print(f"members={len(names)} sample={names[:2]} has_tsv={[n for n in names if n.endswith('.tsv')]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
