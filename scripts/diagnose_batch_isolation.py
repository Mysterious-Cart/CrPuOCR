"""Do samples in a batch attend to each other?

CrPuOCR does NOT use sequence packing: each line is patchified separately, then the
ragged sequences are PADDED into (B, T_max, d) with a key_padding_mask. That should
make cross-sample attention impossible (each row is an independent sequence) and make
padding tokens invisible to real tokens.

This test proves both claims instead of assuming them:

  1. encode([A])            vs encode([A, B])   -> A's memory must be identical
  2. encode([A, B])         vs encode([A, B'])  -> changing B must not move A
  3. encode([A, B]) with the mask REMOVED       -> must differ (control: proves the
                                                   mask is doing work)

Usage: python scripts/diagnose_batch_isolation.py [n_lines]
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
from crpuc.model.model import CrPuOCR  # noqa: E402
from crpuc.preprocess import preprocess_image  # noqa: E402


def main() -> int:
    manifest = ROOT / "data" / "train_mix_local.tsv"
    samples = read_manifest(manifest)[:3]
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = CrPuOCR(cfg.model).to(device).eval()

    imgs = []
    for s in samples:
        with Image.open(s.image_path) as im:
            imgs.append(preprocess_image(im).to(device))
    a, b, b2 = imgs[0], imgs[1], imgs[2]
    print(f"line A {tuple(a.shape)}   line B {tuple(b.shape)}   line B' {tuple(b2.shape)}")

    def enc(batch, use_mask=True):
        with torch.no_grad():
            if not use_mask:
                seqs = [model.encode_image(x) for x in batch]
                lens = torch.tensor([s.shape[0] for s in seqs], device=device)
                mem = seqs[0].new_zeros((len(seqs), int(lens.max()), cfg.model.d_model))
                for i, s in enumerate(seqs):
                    mem[i, : s.shape[0]] = s
                return model.encoder(mem, key_padding_mask=None), lens
            mem, _mask = model.encode_batch(batch)
            return mem, None

    # reference: A alone
    mem_a, _ = enc([a])
    n_a = mem_a.shape[1]

    # A batched with B, and with a different B'
    mem_ab, _ = enc([a, b])
    mem_ab2, _ = enc([a, b2])

    d1 = (mem_ab[0, :n_a] - mem_a[0]).abs().max().item()
    d2 = (mem_ab[0, :n_a] - mem_ab2[0, :n_a]).abs().max().item()

    # control: same batch, mask removed
    with torch.no_grad():
        seqs = [model.encode_image(x) for x in (a, b)]
        lens = torch.tensor([s.shape[0] for s in seqs], device=device)
        mem = seqs[0].new_zeros((len(seqs), int(lens.max()), cfg.model.d_model))
        for i, s in enumerate(seqs):
            mem[i, : s.shape[0]] = s
        masked = model.encoder(mem, key_padding_mask=torch.arange(mem.shape[1], device=device)[None, :] >= lens[:, None])
        unmasked = model.encoder(mem, key_padding_mask=None)
    d3 = (masked[0, :n_a] - unmasked[0, :n_a]).abs().max().item()

    print()
    print(f"1. A alone vs A batched with B      : max|diff| = {d1:.3e}")
    print(f"2. A batched with B vs with B'      : max|diff| = {d2:.3e}")
    print(f"3. mask ON vs mask OFF (control)    : max|diff| = {d3:.3e}")
    print()
    ok = d1 < 1e-4 and d2 < 1e-4 and d3 > 1e-3
    print("VERDICT:", "isolated -- samples cannot attend to each other, and the mask is active"
          if ok else "PROBLEM -- inspect the mask plumbing")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
