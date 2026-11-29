"""Is teacher-forced accuracy coming from the image, or from copying the prefix?

Teacher forcing lets the decoder see the true prefix, so a model can score well by
echoing the previous token(s) and never learn to read. Test: compute teacher-forced
CER with the correct image, then with images rotated by one position. If the CER is
similar, the image is not being used -- the decoder is a language model over the
label distribution, which explains fluent-but-wrong greedy output.

Usage: python scripts/diagnose_copy_shortcut.py CHECKPOINT [n_lines] [manifest]
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from crpuc.config import load_config  # noqa: E402
from crpuc.data.manifest import read_manifest  # noqa: E402
from crpuc.metrics import char_error_rate  # noqa: E402
from crpuc.model.model import CrPuOCR  # noqa: E402
from crpuc.preprocess import preprocess_image  # noqa: E402
from crpuc.tokenizer import ClusterTokenizer  # noqa: E402


def tf_text(model, tok, img, text, device) -> str:
    ids = torch.tensor([tok.encode(text)], device=device)
    with torch.no_grad():
        logits = model([img], ids, torch.tensor([ids.shape[1]], device=device))
    return tok.decode(logits.argmax(-1)[0].tolist()[: ids.shape[1] - 1])


def main() -> int:
    ckpt = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    manifest = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "data" / "dev_local.tsv"
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = ClusterTokenizer(ROOT / cfg.tokenizer["char2idx_json"])
    model = CrPuOCR(cfg.model).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)
                          .get("model_state_dict") or torch.load(ckpt, map_location=device))
    model.eval()

    samples = read_manifest(manifest)[:n]
    imgs = []
    for s in samples:
        with Image.open(s.image_path) as im:
            imgs.append(preprocess_image(im).to(device))

    matched = [char_error_rate(s.text, tf_text(model, tok, imgs[i], s.text, device))
               for i, s in enumerate(samples)]
    rotated = [char_error_rate(s.text, tf_text(model, tok, imgs[(i + 1) % len(imgs)], s.text, device))
               for i, s in enumerate(samples)]

    m = sum(matched) / len(matched)
    r = sum(rotated) / len(rotated)
    print(f"teacher-forced CER, correct image   : {m:.4f}")
    print(f"teacher-forced CER, WRONG image     : {r:.4f}")
    print(f"degradation from breaking the image : {r - m:+.4f}")
    print()
    if r - m < 0.05:
        print("VERDICT: the decoder barely notices which image it gets -> it is copying")
        print("         the prefix, not reading. Greedy failure follows directly.")
    else:
        print("VERDICT: the image is being used; the TF->greedy gap is exposure bias,")
        print("         i.e. the model needs more/longer training, not a code fix.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
