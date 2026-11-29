"""Does the decoder actually use the image?

If teacher-forced CER is decent but greedy output is fluent text unrelated to the
image, the model may have learned to be a pure language model over the label
distribution and to ignore the encoder. Test: decode the same target with (a) the
real memory and (b) an all-zero memory. If the outputs match, cross-attention is
carrying no information.

Usage: python scripts/diagnose_encoder_use.py CHECKPOINT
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


def main() -> int:
    ckpt = sys.argv[1]
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = ClusterTokenizer(ROOT / cfg.tokenizer["char2idx_json"])
    model = CrPuOCR(cfg.model).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)
                          .get("model_state_dict") or torch.load(ckpt, map_location=device))
    model.eval()

    samples = read_manifest(ROOT / "data" / "dev_local.tsv")[:6]
    print(f"{'ref':<30}{'real memory':<30}{'zero memory':<30}maxdiff")
    diffs, same = [], 0
    for s in samples:
        with Image.open(s.image_path) as im:
            img = preprocess_image(im).to(device)
        ids = torch.tensor([tok.encode(s.text)], device=device)
        tgt = ids[:, :-1]
        n = tgt.shape[1]
        with torch.no_grad():
            mem, mask = model.encode_batch([img])
            real = model.decoder(tgt, mem, memory_key_padding_mask=mask)
            zero = model.decoder(tgt, torch.zeros_like(mem), memory_key_padding_mask=mask)
        real_ids = real.argmax(-1)[0].tolist()
        zero_ids = zero.argmax(-1)[0].tolist()
        d = (real - zero).abs().max().item()
        diffs.append(d)
        same += real_ids == zero_ids
        print(f"{s.text[:28]:<30}{tok.decode(real_ids)[:28]:<30}{tok.decode(zero_ids)[:28]:<30}{d:.3f}")

    print()
    print(f"identical argmax with zeroed memory: {same}/{len(samples)}")
    print(f"mean max|logit difference|: {sum(diffs)/len(diffs):.4f}")
    print("interpretation: identical output => the decoder ignores the encoder")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
