"""Compare reference vs teacher-forced vs greedy output on the same lines.

The DDP run showed teacher-forced CER 56.9% but greedy CER 103.4% -- a 46-point gap.
This isolates whether that is exposure bias (the model only works with the true
prefix) or a decoding bug (greedy never terminating, wrong mask, etc.).

Usage: python scripts/diagnose_tf_greedy.py CHECKPOINT [n_lines]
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
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = ClusterTokenizer(ROOT / cfg.tokenizer["char2idx_json"])
    model = CrPuOCR(cfg.model).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state.get("model_state_dict", state))
    model.eval()

    manifest = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "data" / "dev_local.tsv"
    samples = read_manifest(manifest)[:n]
    print(f"{'ref':<34}{'teacher-forced':<34}{'greedy':<34}len")
    tf_cers, gr_cers, gr_lens, ref_lens = [], [], [], []
    for s in samples:
        with Image.open(s.image_path) as im:
            img = preprocess_image(im).to(device)
        ids = torch.tensor([tok.encode(s.text)], device=device)
        lens = torch.tensor([ids.shape[1]], device=device)
        with torch.no_grad():
            logits = model([img], ids, lens)
            tf_ids = logits.argmax(-1)[0].tolist()[: ids.shape[1] - 1]
            gr = model.greedy_decode(img)
        ref, tf_txt, gr_txt = s.text, tok.decode(tf_ids), tok.decode(gr)
        tf_cers.append(char_error_rate(ref, tf_txt))
        gr_cers.append(char_error_rate(ref, gr_txt))
        gr_lens.append(len(gr))
        ref_lens.append(ids.shape[1] - 1)
        print(f"{ref[:32]:<34}{tf_txt[:32]:<34}{gr_txt[:32]:<34}{len(gr)}")

    print()
    print(f"mean CER  teacher-forced {sum(tf_cers)/len(tf_cers):.4f}   greedy {sum(gr_cers)/len(gr_cers):.4f}")
    print(f"mean tokens  reference {sum(ref_lens)/len(ref_lens):.1f}   greedy {sum(gr_lens)/len(gr_lens):.1f}")
    print(f"greedy hit max_len (no <eos>): {sum(1 for x in gr_lens if x >= cfg.model.max_decode_len)}/{len(gr_lens)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
