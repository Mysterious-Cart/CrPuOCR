"""Measure how badly the printed-document segmenter behaves on handwriting.

The production segmenter (app/python/segmenter.py) is Otsu + horizontal projection
profiles, built for clean printed Khmer. On ruled notebook pages the rules form a
continuous ink plateau across the page, so bands merge; on sloping handwriting the
bands cut across lines.

This probe answers three questions before you commit to labelling hundreds of pages:
  1. How many lines does it find per page, and how tall are they?
  2. How much do adjacent boxes overlap (Khmer needs overlap for coeng subscripts,
     so zero overlap means it is clipping)?
  3. Does it merge two visual lines into one band (the ruled-line failure)?

Outputs a contact sheet PNG (crops with their box drawn) to inspect by eye, plus a
JSON of the boxes ready to push to Label Studio as pre-annotations.

Usage
    python scripts/handwriting_probe.py --input C:/path/to/notebook_pages --limit 12
    python scripts/handwriting_probe.py --input scan.pdf
"""

from __future__ import annotations

import argparse
import io
import json
import statistics as st
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app" / "python"))

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def images_to_pdf(paths: list[Path]) -> bytes:
    """Wrap images in a PDF so the PDF-based segmenter can read them.

    Re-encodes through PIL to PNG instead of handing raw files to pymupdf: some
    scans are JPEGs with odd colour profiles that pymupdf refuses ('unknown image
    file format'), while PIL reads them fine.
    """
    import fitz
    from PIL import Image

    doc = fitz.open()
    for p in paths:
        with Image.open(p) as im:
            im = im.convert("RGB")
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            page = doc.new_page(width=im.width, height=im.height)
            page.insert_image(page.rect, stream=buf.getvalue())
    data = doc.tobytes()
    doc.close()
    return data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True, help="folder of scans, or a PDF")
    ap.add_argument("--limit", type=int, default=12, help="pages to probe")
    ap.add_argument("--out", type=Path, default=Path("runs/handwriting_probe"))
    args = ap.parse_args()

    from segmenter import segment_pdf          # noqa: E402  (app/python)

    if args.input.is_dir():
        files = sorted(
            p for p in args.input.rglob("*")
            if p.suffix.lower() in IMG_EXT
            and not p.name.startswith("._")        # macOS resource forks, not images
            and "__MACOSX" not in p.parts
        )
        files = files[: args.limit]
        if not files:
            print(f"no images under {args.input}")
            return 2
        print(f"images: {len(files)}")
        pdf_bytes = images_to_pdf(files)
    else:
        pdf_bytes = args.input.read_bytes()
        print(f"pdf: {args.input}")

    pages = segment_pdf(pdf_bytes)
    args.out.mkdir(parents=True, exist_ok=True)

    from PIL import Image, ImageDraw

    all_h, overlaps, per_page = [], [], []
    sheet_rows = []
    for pg in pages:
        per_page.append(len(pg.lines))
        boxes = sorted(pg.lines, key=lambda b: b.bbox[1])
        for b in boxes:
            all_h.append(b.bbox[3])
        for a, c in zip(boxes, boxes[1:]):
            y0a, h0 = a.bbox[1], a.bbox[3]
            y0c = c.bbox[1]
            gap = y0c - (y0a + h0)
            overlaps.append(-gap)          # positive = boxes overlap vertically
        img = pg.page_image.convert("RGB").copy()
        d = ImageDraw.Draw(img)
        for b in boxes:
            x, y, w, h = b.bbox
            d.rectangle([x, y, x + w, y + h], outline=(220, 30, 30), width=3)
        img.thumbnail((900, 1300))
        sheet_rows.append(img)

    # contact sheet: up to 4 pages side by side
    if sheet_rows:
        cols = min(4, len(sheet_rows))
        rows = (len(sheet_rows) + cols - 1) // cols
        w, h = sheet_rows[0].size
        sheet = Image.new("RGB", (cols * w, rows * h), "white")
        for i, im in enumerate(sheet_rows):
            sheet.paste(im, ((i % cols) * w, (i // cols) * h))
        sheet_path = args.out / "contact_sheet.png"
        sheet.save(sheet_path)
        print(f"contact sheet: {sheet_path}")

    if all_h:
        all_h.sort()
        q = lambda v, p: v[min(len(v) - 1, int(len(v) * p))]
        print(f"pages probed:      {len(pages)}")
        print(f"lines found/page:  median {st.median(per_page):.0f}  min {min(per_page)}  max {max(per_page)}")
        print(f"box height p10/med/p90: {q(all_h,.1)} / {st.median(all_h):.0f} / {q(all_h,.9)}")
        ov = sum(1 for o in overlaps if o > 0) / max(1, len(overlaps))
        print(f"adjacent-box overlap rate: {ov:.0%}   (0% => coeng subscripts are being clipped)")

    preds = []
    for pg in pages:
        res = []
        for b in pg.lines:
            x, y, w, h = b.bbox
            res.append({"from_name": "line", "to_name": "image", "type": "rectangle",
                        "value": {"x": x, "y": y, "width": w, "height": h,
                                  "rotation": 0, "rectanglelabels": ["line"]}})
            res.append({"from_name": "transcription", "to_name": "image", "type": "textarea",
                        "value": {"x": x, "y": y, "width": w, "height": h,
                                  "rotation": 0, "text": [""]}})
        preds.append({"model_version": "segmenter-probe", "result": res})
    (args.out / "predictions.json").write_text(json.dumps(preds, ensure_ascii=False, indent=1),
                                               encoding="utf-8")
    print(f"predictions: {args.out / 'predictions.json'}  ({len(preds)} pages)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
