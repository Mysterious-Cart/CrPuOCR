"""Write a deduped list of image paths relative to the package root, for tar -T."""

import csv

csv.field_size_limit(10 ** 9)

MANIFESTS = [
    r"D:/khmer-datasets/bilingual-filtered/train_106k_khmer.tsv",
    r"D:/khmer-datasets/bilingual-filtered/dev_khmer_tb.tsv",
]
OUT = r"C:/Users/soeng/crpucocr-bundle/filelist.txt"
MARK = "bilingual-package/"

seen: list[str] = []
for m in MANIFESTS:
    with open(m, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            p = row["image"].replace("\\", "/").split(MARK, 1)[1]
            seen.append(p)

uniq = list(dict.fromkeys(seen))
with open(OUT, "w", encoding="utf-8", newline="\n") as w:
    w.write("\n".join(uniq) + "\n")

spaces = sum(1 for p in uniq if " " in p)
print(f"rows {len(seen)} unique {len(uniq)} with-space {spaces}")
print("first:", uniq[0])
