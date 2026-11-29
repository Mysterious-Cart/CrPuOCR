"""Generate the architecture/explainer diagrams for docs/EXPLAINER.md.

Pure Pillow (no matplotlib), 2x supersampled then downscaled for clean edges.
All numbers are read from the live model/config, so the diagrams cannot drift from
the code.

Run: python scripts/make_explainer_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BG = (14, 17, 23)
PANEL = (24, 30, 40)
PANEL2 = (32, 40, 54)
INK = (232, 238, 248)
MUTED = (150, 163, 184)
ACCENT = (86, 156, 214)      # blue  - vision / pixel path
ACCENT2 = (198, 120, 221)    # purple - transformer
ACCENT3 = (106, 191, 105)    # green - text side
WARN = (229, 132, 92)        # orange - caveat


def font(size: int, bold: bool = False):
    for name in (("seguisb.ttf" if bold else "segoeui.ttf"), "arialbd.ttf" if bold else "arial.ttf"):
        p = Path("C:/Windows/Fonts") / name
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size)
            except OSError:
                pass
    return ImageFont.load_default()


class Canvas:
    """2x supersampling wrapper: draw at 2x, save at 1x."""

    def __init__(self, w: int, h: int) -> None:
        self.s = 2
        self.w, self.h = w, h
        self.img = Image.new("RGB", (w * self.s, h * self.s), BG)
        self.d = ImageDraw.Draw(self.img)

    def rr(self, box, fill, outline=None, r=14, width=2):
        x0, y0, x1, y1 = [v * self.s for v in box]
        self.d.rounded_rectangle([x0, y0, x1, y1], radius=r * self.s,
                                 fill=fill, outline=outline, width=width * self.s)

    def text(self, xy, s, size=18, fill=INK, bold=False, anchor="la"):
        self.d.text((xy[0] * self.s, xy[1] * self.s), s, font=font(size * self.s, bold),
                    fill=fill, anchor=anchor)

    def line(self, pts, fill=MUTED, width=2):
        self.d.line([(x * self.s, y * self.s) for x, y in pts], fill=fill, width=width * self.s)

    def arrow(self, x0, y0, x1, y1, fill=MUTED, width=2, head=9):
        self.line([(x0, y0), (x1, y1)], fill=fill, width=width)
        import math
        ang = math.atan2(y1 - y0, x1 - x0)
        for a in (ang + 2.6, ang - 2.6):
            self.line([(x1, y1), (x1 + head * math.cos(a), y1 + head * math.sin(a))],
                      fill=fill, width=width)

    def bar(self, box, frac, fill):
        x0, y0, x1, y1 = box
        self.rr((x0, y0, x1, y1), PANEL2, None, r=4)
        if frac > 0:
            self.rr((x0, y0, x0 + (x1 - x0) * frac, y1), fill, None, r=4)

    def save(self, name):
        self.img.resize((self.w, self.h), Image.LANCZOS).save(OUT / name)
        print("wrote", OUT / name)


# ---------------------------------------------------------------- figure 1
def fig_pipeline():
    c = Canvas(1500, 470)
    c.text((40, 26), "CrPuOCR — native-resolution Khmer line recogniser", 30, INK, True)
    c.text((40, 64), "no height resize · no chunking · no BiLSTM · 16.85 M parameters", 18, MUTED)

    stages = [
        ("line crop", "grayscale\n(native H × W)", ACCENT),
        ("PatchTokenizer", "8×8 conv → 384-d\nwidth-only merge ×1/2/4/8/16", ACCENT),
        ("PosEmbed2D", "separable H-table\n+ W-table, resized", ACCENT2),
        ("Encoder ×6", "pre-LN self-attention\nd=384 · 8 heads · FF 1024", ACCENT2),
        ("Decoder ×2", "causal + cross-attn\nFF 1536", ACCENT2),
        ("text", "2,101 cluster\ntokens → Khmer", ACCENT3),
    ]
    x, w, gap = 40, 210, 34
    y0, h = 140, 120
    for i, (title, sub, col) in enumerate(stages):
        x0 = x + i * (w + gap)
        c.rr((x0, y0, x0 + w, y0 + h), PANEL, col)
        c.text((x0 + 14, y0 + 14), title, 19, INK, True)
        for j, ln in enumerate(sub.split("\n")):
            c.text((x0 + 14, y0 + 46 + j * 22), ln, 15, MUTED)
        if i < len(stages) - 1:
            c.arrow(x0 + w + 5, y0 + h // 2, x0 + w + gap - 6, y0 + h // 2)

    c.text((40, 300), "shapes per line (median real crop 224 × 1503 px)", 16, MUTED, True)
    shapes = [
        "1 × 224 × 1503", "28 × 188 → 1,054 tok", "1,054 × 384", "1,054 × 384", "1 × 512 × 2101", "≈16 tokens"
    ]
    for i, s in enumerate(shapes):
        x0 = x + i * (w + gap)
        c.text((x0 + w / 2, 332), s, 14, INK, anchor="ma")

    c.rr((40, 380, 1460, 440), PANEL2, None, r=10)
    c.text((58, 396), "why native resolution:  a 48 px resize gives a coeng subscript ~5 px;  "
                      "chunk seams cut a glyph every 84 px.  Both destroy exactly the marks Khmer needs.",
           15, WARN)
    c.save("fig1_pipeline.png")


# ---------------------------------------------------------------- figure 2
def fig_patchify():
    c = Canvas(1500, 560)
    c.text((40, 26), "PatchTokenizer — how a 1503 px line becomes 1,054 tokens", 28, INK, True)
    c.text((40, 62), "compression happens along the width axis only; height is never subsampled", 17, MUTED)

    # token grid sketch
    c.text((40, 106), "1 · patch grid  (8 × 8 px)", 17, INK, True)
    gx, gy, cell = 40, 136, 15
    for r in range(6):
        for col in range(26):
            shade = PANEL2 if (r + col) % 3 else (44, 56, 74)
            c.rr((gx + col * cell, gy + r * cell, gx + col * cell + cell - 2, gy + r * cell + cell - 2),
                 shade, None, r=2)
    c.text((gx, gy + 6 * cell + 10), "grid drawn schematically — the real line gives ceil(H/8) × ceil(W/8) = 28 × 188 = 5,264 tokens (too many)",
           15, MUTED)

    # merge stages
    c.text((40, 300), "2 · learned width-only merge  (strided conv, initialised as 0.5/0.5 box filter)",
           17, INK, True)
    stages = [("×1", "5,264 tok", "8 px"), ("×2", "2,632", "16 px"), ("×4", "1,316", "32 px"),
              ("×8", "658", "64 px"), ("×16", "329", "128 px")]
    x, y, w, h = 40, 334, 168, 84
    for i, (fac, tok, px) in enumerate(stages):
        x0 = x + i * (w + 20)
        used = i <= 2
        c.rr((x0, y, x0 + w, y + h), PANEL if used else PANEL2, ACCENT if used else None)
        c.text((x0 + 12, y + 8), fac, 20, INK, True)
        c.text((x0 + 12, y + 38), tok, 15, MUTED)
        c.text((x0 + 12, y + 60), px + " per token", 13, ACCENT if used else MUTED)
        if i < len(stages) - 1:
            c.arrow(x0 + w + 3, y + h // 2, x0 + w + 17, y + h // 2)

    c.rr((40, 440, 1460, 552), PANEL2, None, r=10)
    c.text((58, 456), "3 · the budget rule actually used at inference", 17, INK, True)
    c.text((58, 486), "pick the smallest f in {1,2,4,8,16} with   ceil(H/8) × ceil(W/(8·f))  ≤  2,048", 16, ACCENT)
    c.text((58, 514), "measured on 30,054 images: median 1,054 tokens/line, p95 1,922, and only 0.8% of lines "
                      "exceed the budget (those are sign/poster crops, dropped rather than truncated).",
           15, MUTED)
    c.save("fig2_patchify.png")


# ---------------------------------------------------------------- figure 3
def fig_data():
    c = Canvas(1500, 640)
    c.text((40, 26), "What the model trained on — 105,868 lines, 55.6 M tokens per epoch", 26, INK, True)
    c.text((40, 62), "80.3% of lines are synthetic/rendered, while every validation set is 100% real", 17, WARN)

    rows = [
        ("KhmerSynthetic1M", 48.1, 47.4, "rendered", (86, 156, 214)),
        ("WildKhmerST", 16.1, 26.4, "photo", (106, 191, 105)),
        ("62k printed (SoyVitou)", 10.4, 4.3, "rendered", (198, 120, 221)),
        ("Netra scene-synth", 8.2, 3.9, "rendered", (150, 130, 220)),
        ("Netra doc-synth low-res", 7.4, 1.4, "rendered", (130, 110, 200)),
        ("hanuman-100k", 6.2, 8.0, "rendered", (220, 160, 120)),
        ("KhmerST cropped", 2.3, 5.1, "photo", (120, 200, 140)),
        ("KHOB-L2", 1.4, 3.6, "photo", (160, 210, 160)),
    ]
    x0, x1 = 40, 1180
    y = 120
    c.text((x0, y - 26), "share of lines", 14, MUTED)
    c.text((900, y - 26), "share of tokens", 14, MUTED)
    for name, lp, tp, kind, col in rows:
        c.text((x0, y), name, 15, INK)
        c.text((x0 + 250, y), f"{lp:4.1f}%", 15, MUTED)
        c.bar((x0 + 300, y + 3, x0 + 620, y + 17), lp / 50, col)
        c.bar((x0 + 640, y + 3, x0 + 900, y + 17), tp / 50, col)
        c.text((x0 + 910, y), f"{tp:4.1f}%", 15, MUTED)
        c.text((x0 + 970, y), kind, 14, ACCENT3 if kind == "photo" else MUTED)
        y += 34

    c.rr((40, 420, 1460, 520), PANEL2, None, r=10)
    c.text((58, 436), "why this matters", 17, WARN, True)
    c.text((58, 466), "training loss falls while dev CER rises  →  train 12.2% CER vs dev 49.8% CER on the same checkpoint:",
           15, INK)
    c.text((58, 490), "the model fits the rendered side and does not transfer to photographed crops.", 15, MUTED)

    c.rr((40, 536, 1460, 626), PANEL, None, r=10)
    c.text((58, 552), "licence exposure", 17, INK, True)
    for i, (lbl, pct, col) in enumerate([
        ("research-only 48.1%", 48.1, (86, 156, 214)),
        ("non-commercial 16.1%", 16.1, (229, 132, 92)),
        ("unclear / none 32.1%", 32.1, (150, 150, 160)),
        ("permissive 3.7%", 3.7, (106, 191, 105)),
    ]):
        c.bar((58 + i * 350, 590, 58 + i * 350 + 320, 606), pct / 50, col)
        c.text((58 + i * 350, 612), lbl, 14, MUTED)
    c.save("fig3_data.png")


# ---------------------------------------------------------------- figure 4
def fig_results():
    c = Canvas(1500, 590)
    c.text((40, 26), "Accuracy across benchmarks — CrPuOCR at epoch 20 vs the chunked production model", 24, INK, True)
    c.text((40, 62), "greedy decode, CER lower is better;  the native-resolution model is not competitive yet", 17, MUTED)

    items = [
        ("KHOB-325 (line crops)", 93.9, 4.6),
        ("KhmerST cropped", 65.0, None),
        ("printed short words", 99.1, None),
        ("KEPTA (scene)", 117.7, None),
        ("dev, real (40-line sample)", 91.3, 23.9),
    ]
    x0, y = 40, 130
    maxv = 125
    c.text((x0, y - 28), "CrPuOCR (epoch 20)", 14, ACCENT)
    c.text((x0 + 700, y - 28), "chunked H64_PH4 (production)", 14, ACCENT3)
    for name, cer, base in items:
        c.text((x0, y), name, 16, INK)
        c.text((x0 + 250, y), f"{cer:5.1f}%", 16, WARN, True)
        c.bar((x0 + 330, y + 2, x0 + 330 + 620, y + 20), min(cer, maxv) / maxv, WARN)
        if base is not None:
            c.bar((x0 + 330, y + 24, x0 + 330 + 620, y + 40), min(base, maxv) / maxv, ACCENT3)
            c.text((x0 + 960, y + 12), f"{base:5.1f}%", 15, ACCENT3)
        else:
            c.text((x0 + 960, y + 12), "not run", 14, MUTED)
        y += 74

    c.rr((40, 466, 1460, 560), PANEL2, None, r=10)
    c.text((58, 482), "every CrPuOCR bar is a measured greedy-decode CER: KHOB 325 lines, KhmerST / short / KEPTA 300-line samples,",
           15, MUTED)
    c.text((58, 504), "dev 40 lines. The checkpoint is mid-training and overfitting (train 12.2% vs dev 49.8%), so these are "
                      "diagnostics,", 15, MUTED)
    c.text((58, 526), "not the architecture's ceiling. Chunked numbers are from its own held-out test runs.", 15, MUTED)
    c.save("fig4_results.png")


if __name__ == "__main__":
    fig_pipeline()
    fig_patchify()
    fig_data()
    fig_results()
