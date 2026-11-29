"""Decode a handful of dev lines with a finished/partial checkpoint and print
reference vs prediction side by side (best / median / worst by CER).

    python scripts/show_samples.py --checkpoint runs/G/best.pth --manifest data/dev_b.tsv --n 40
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from crpuc.data.manifest import read_manifest  # noqa: E402
from crpuc.metrics import char_error_rate  # noqa: E402
from crpuc.model.model import CrPuOCR, CrPuOCRConfig  # noqa: E402
from crpuc.predictor import Predictor  # noqa: E402
from crpuc.preprocess import preprocess_image  # noqa: E402
from crpuc.tokenizer import ClusterTokenizer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--show", type=int, default=3, help="examples per band")
    ap.add_argument("--enc-d-model", type=int, default=0, help="override; 0 = stored config")
    ap.add_argument("--enc-layers", type=int, default=0, help="override; 0 = stored config")
    ap.add_argument("--beam", type=int, default=1, help="beam width (1 = greedy)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = state.get("model_state_dict", state)
    fields = set(CrPuOCRConfig.__dataclass_fields__)          # noqa: SLF001
    stored = state.get("config") or {}
    cfg = CrPuOCRConfig(**{k: v for k, v in stored.items() if k in fields})
    if args.enc_d_model:
        cfg.enc_d_model = args.enc_d_model
    if args.enc_layers:
        cfg.enc_layers = args.enc_layers
    tok = ClusterTokenizer(ROOT / "crpuc/assets/char2idx_cluster.json")
    model = CrPuOCR(cfg)
    model.load_state_dict(sd)
    model.to(args.device).eval()

    print(
        f"checkpoint: {Path(args.checkpoint).name}  meta={state.get('meta')}\n"
        f"config: enc_d_model={cfg.enc_d_model} enc_layers={cfg.enc_layers} "
        f"d_model={cfg.d_model} mem_proj={getattr(model.mem_proj, 'out_features', None)}\n"
        f"params: {sum(p.numel() for p in model.parameters()):,}"
    )

    samples = read_manifest(args.manifest)[: args.n]
    rows = []
    predictor = Predictor(model, tok, device=args.device)
    for s in samples:
        with Image.open(s.image_path) as im:
            size = (im.width, im.height)
            image = preprocess_image(im)
        pred = predictor.predict(image, beam_width=args.beam)
        cer = char_error_rate(s.text, pred)
        rows.append((cer, s.text, pred, size))

    rows.sort(key=lambda r: r[0])
    n = min(args.show, len(rows))
    bands = [
        ("BEST", rows[:n]),
        ("MEDIAN", rows[len(rows) // 2 - n // 2 : len(rows) // 2 - n // 2 + n]),
        ("WORST", rows[-n:]),
    ]
    for name, band in bands:
        print(f"\n===== {name} =====")
        for cer, ref, hyp, (w, h) in band:
            print(f"  CER {cer:6.1%}  {w}x{h}px")
            print(f"    ref: {ref}")
            print(f"    out: {hyp}")
    print(f"\ndecoded {len(rows)} lines; mean CER {sum(r[0] for r in rows)/len(rows):.2%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
