"""Is this checkpoint 'collapsed'? Three checks, no adjectives.

1. NaN/Inf: if any weight is non-finite the run is arithmetically dead.
2. Weight drift: L2 relative change per module vs the fresh-init baseline. The
   encoder/pos/patch/adapter start from seeded random init, so the reference is the
   *first* checkpoint this arm ever wrote (epoch 0 of a 7e-5 run), not the Netra file.
3. Output collapse: decode a few dev lines. A model that emits one token for every
   image has lost the image path, regardless of what the loss says.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path("/workspace/crpucocr")
sys.path.insert(0, str(ROOT))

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
    ap.add_argument("--reference", default=None, help="an earlier checkpoint of the same init")
    ap.add_argument("--manifest", default=str(ROOT / "work/data/dev_b.tsv"))
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = state.get("model_state_dict", state)
    fields = set(CrPuOCRConfig.__dataclass_fields__)
    cfg = CrPuOCRConfig(**{k: v for k, v in (state.get("config") or {}).items() if k in fields})
    cfg.enc_d_model, cfg.enc_layers = 448, 6

    bad = [(k, float(t.abs().max())) for k, t in sd.items() if not torch.isfinite(t).all()]
    print(f"[1] non-finite tensors: {len(bad)}" + (f" e.g. {bad[:3]}" if bad else ""))
    print(f"    loss_ema/epochs: {state.get('meta')}")

    if args.reference:
        ref = torch.load(args.reference, map_location="cpu", weights_only=False)
        rsd = ref.get("model_state_dict", ref)
        groups: dict[str, list[float]] = {}
        for k, t in sd.items():
            if k not in rsd or rsd[k].shape != t.shape:
                continue
            g = k.split(".")[0]
            d = (t.float() - rsd[k].float()).norm().item()
            n = rsd[k].float().norm().item() + 1e-12
            groups.setdefault(g, []).append(d / n)
        print("[2] relative L2 drift vs reference, per module:")
        for g, vals in sorted(groups.items()):
            print(f"    {g:12s} mean {sum(vals)/len(vals):7.3f}  max {max(vals):7.3f}  ({len(vals)} tensors)")

    model = CrPuOCR(cfg)
    model.load_state_dict(sd)
    model.to(args.device).eval()
    tok = ClusterTokenizer(ROOT / "crpuc/assets/char2idx_cluster.json")
    predictor = Predictor(model, tok, device=args.device)

    print("[3] greedy output, first lines of dev:")
    samples = read_manifest(args.manifest)[: args.n]
    outs = []
    for s in samples:
        with Image.open(s.image_path) as im:
            image = preprocess_image(im)
        pred = predictor.predict(image, beam_width=1)
        outs.append(pred)
        cer = char_error_rate(s.text, pred)
        print(f"    CER {cer:6.1%} | ref={s.text[:40]!r}")
        print(f"              | out={pred[:60]!r}")
    uniq = len(set(outs))
    print(f"[3] distinct outputs: {uniq}/{len(outs)}  (1 == emits one phrase for every image)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
