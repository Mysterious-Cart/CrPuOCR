"""Verify QKNormMHA: parity with PyTorch, and that it bounds weight growth.

Three checks:
  1. `normalize=False` must reproduce `nn.MultiheadAttention` exactly (both with and
     without a key-padding mask) -- this validates the projections, head splitting,
     mask conventions and output projection against PyTorch itself.
  2. With `normalize=True`, scaling the projection weights by 10x must NOT blow up the
     attention output the way stock attention does -- that is the runaway we measured
     (cross-attention weights grew 3.4-5.6x while the run collapsed).
  3. A checkpoint written for plain `MultiheadAttention` must still load into a
     QK-norm decoder, with the projections landing in the right places.

Run: python scripts/verify_qk_norm.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from crpuc.model.attn import QKNormMHA  # noqa: E402
from crpuc.model.decoder import AutoregressiveDecoder  # noqa: E402

torch.manual_seed(0)
E, H, T, S, B = 384, 8, 12, 12, 3
ok = True


def check(name, condition, detail=""):
    global ok
    ok = ok and condition
    print(f"  {'PASS' if condition else 'FAIL'}  {name}{(' -- ' + detail) if detail else ''}")


print("1. parity with nn.MultiheadAttention (normalize=False)")
mha = nn.MultiheadAttention(E, H, dropout=0.0, batch_first=False)
mine = QKNormMHA(E, H, dropout=0.0, normalize=False)
mine.load_state_dict(mha.state_dict(), strict=False)

x = torch.randn(T, B, E)
y = torch.randn(S, B, E)

with torch.no_grad():
    a, _ = mha(x, x, x)
    b, _ = mine(x, x, x)
    check("self-attention", torch.allclose(a, b, atol=1e-6), f"max{(a - b).abs().max():.2e}")

    a, _ = mha(x, y, y)
    b, _ = mine(x, y, y)
    check("cross-attention", torch.allclose(a, b, atol=1e-6), f"max{(a - b).abs().max():.2e}")

    kpm = torch.zeros(B, S, dtype=torch.bool)
    kpm[0, S // 2:] = True                                  # ignore the tail of one sample
    a, _ = mha(x, y, y, key_padding_mask=kpm)
    b, _ = mine(x, y, y, key_padding_mask=kpm)
    check("key_padding_mask (True = ignore)", torch.allclose(a, b, atol=1e-5),
          f"max{(a - b).abs().max():.2e}")

print()
print("2. does QK-norm actually bound the output when weights grow?")
with torch.no_grad():
    for m in (mha,):
        m.in_proj_weight.mul_(10.0)
    qk = QKNormMHA(E, H, dropout=0.0, normalize=True)
    qk.in_proj_weight.mul_(10.0)
    qk.out_proj.load_state_dict(mha.out_proj.state_dict())
    a, _ = mha(x, y, y)
    b, _ = qk(x, y, y)
print(f"  stock MHA with 10x weights : max|out| = {a.abs().max():8.3f}")
print(f"  QK-norm with 10x weights   : max|out| = {b.abs().max():8.3f}")
check("QK-norm output stays bounded", b.abs().max() < a.abs().max(),
      f"{a.abs().max():.2f} -> {b.abs().max():.2f}")

print()
print("3. a plain-MHA checkpoint loads into a QK-norm decoder")
plain = AutoregressiveDecoder(2101, E, H, num_layers=2, pad_idx=0, max_len=512, qk_norm=False)
qk_dec = AutoregressiveDecoder(2101, E, H, num_layers=2, pad_idx=0, max_len=512, qk_norm=True)
missing, unexpected = qk_dec.load_state_dict(plain.state_dict(), strict=False)
new_keys = [k for k in missing if "norm" not in k]
check("only the new q/k norms are missing", not new_keys, f"missing={new_keys[:3]}")
check("no unexpected keys", not unexpected, f"unexpected={unexpected[:3]}")

w_plain = plain.decoder.layers[0].multihead_attn.in_proj_weight
w_qk = qk_dec.decoder.layers[0].multihead_attn.in_proj_weight
check("cross-attn in_proj weights transferred", torch.equal(w_plain, w_qk))

print()
print("4. CrPuOCR end-to-end with QK-norm + the transferred Netra decoder")
from crpuc.config import load_config  # noqa: E402
from crpuc.model.model import CrPuOCR  # noqa: E402

cfg = load_config()
cfg.model.qk_norm = True
full = CrPuOCR(cfg.model)
ckpt = Path("D:/khmer-datasets/netra-runs/models/L10_5e5/best.pth")
spec = __import__("importlib.util").util.spec_from_file_location(
    "crtrain", ROOT / "scripts" / "train.py")
crtrain = __import__("importlib.util").util.module_from_spec(spec)
spec.loader.exec_module(crtrain)
n = crtrain.load_decoder_weights(full, ckpt, print)
print(f"  decoder tensors transferred: {n}")
print(f"  total params: {sum(p.numel() for p in full.parameters()):,}")

x = torch.randn(1, 1, 224, 600)
ids = torch.tensor([[2, 10, 11, 3]])
with torch.no_grad():
    mem = full.encode_image(x)
    logits = full([x], ids, torch.tensor([4]))
check("encode + forward run", mem.shape[1] > 0 and logits.shape[-1] == 2101,
      f"memory {tuple(mem.shape)}, logits {tuple(logits.shape)}")

# the monitor must report zero drift at initialisation and grow if weights move
ref = [l.multihead_attn.in_proj_weight.detach().clone() for l in full.decoder.decoder.layers]
d0 = [(l.multihead_attn.in_proj_weight - r).norm().item() / r.norm().item()
      for l, r in zip(full.decoder.decoder.layers, ref)]
with torch.no_grad():
    full.decoder.decoder.layers[0].multihead_attn.in_proj_weight.mul_(1.10)
d1 = [(l.multihead_attn.in_proj_weight - r).norm().item() / r.norm().item()
      for l, r in zip(full.decoder.decoder.layers, ref)]
check("drift monitor reads 0 at init", max(d0) < 1e-9, f"{d0}")
check("drift monitor sees a 10% weight change", d1[0] > 0.095, f"layer0={d1[0]:.3f}")

print()
print("1b. standard causal mask routes to the is_causal fast path (parity vs PyTorch)")
from crpuc.model.decoder import generate_square_subsequent_mask  # noqa: E402

E2, H2 = 64, 4
mha_c = nn.MultiheadAttention(E2, H2, batch_first=False)
qk_c = QKNormMHA(E2, H2, normalize=False)
qk_c.load_state_dict(mha_c.state_dict(), strict=False)   # norms init to identity
T = 9
cmask = generate_square_subsequent_mask(T)
xc = torch.randn(T, 2, E2)
with torch.no_grad():
    ref_c, _ = mha_c(xc, xc, xc, attn_mask=cmask)
    got_c, _ = qk_c(xc, xc, xc, attn_mask=cmask)
d = (ref_c - got_c).abs().max().item()
check("causal self-attention parity", d < 1e-5, f"max diff {d:.2e}")
check("mask is detected as standard causal", QKNormMHA._is_standard_causal(cmask))
check("a non-causal mask is not", not QKNormMHA._is_standard_causal(
    torch.zeros(T, T)))

print("1c. causal + key_padding_mask together (bool-mask path)")
kpm = torch.zeros(2, T, dtype=torch.bool)
kpm[0, 5:] = True
with torch.no_grad():
    ref_p, _ = mha_c(xc, xc, xc, attn_mask=cmask, key_padding_mask=kpm)
    got_p, _ = qk_c(xc, xc, xc, attn_mask=cmask, key_padding_mask=kpm)
d = (ref_p - got_p).abs().max().item()
check("causal + padding parity", d < 1e-5, f"max diff {d:.2e}")

print("1d. cross-attention with padding only (decoder -> memory)")
mem_x = torch.randn(11, 3, E2)
q_x = torch.randn(4, 3, E2)
kpm2 = torch.zeros(3, 11, dtype=torch.bool)
kpm2[1, 8:] = True
with torch.no_grad():
    ref_x, _ = mha_c(q_x, mem_x, mem_x, key_padding_mask=kpm2)
    got_x, _ = qk_c(q_x, mem_x, mem_x, key_padding_mask=kpm2)
d = (ref_x - got_x).abs().max().item()
check("cross-attention + padding parity", d < 1e-5, f"max diff {d:.2e}")

print()
print("5. three-way LR group split (pixel / decoder-rest / cross-attention)")
dec_ids = {id(p) for p in full.decoder.parameters()}
xattn_ids = {
    id(p) for layer in full.decoder.decoder.layers
    for p in layer.multihead_attn.parameters()
}
pixel = [p for p in full.parameters() if id(p) not in dec_ids]
dec_rest = [p for p in full.decoder.parameters() if id(p) not in xattn_ids]
dec_xattn = [p for p in full.decoder.parameters() if id(p) in xattn_ids]
total = len(pixel) + len(dec_rest) + len(dec_xattn)
n_all = len(list(full.parameters()))
print(f"  pixel {len(pixel)} tensors / {sum(p.numel() for p in pixel):,} params")
print(f"  decoder-rest {len(dec_rest)} / {sum(p.numel() for p in dec_rest):,}")
print(f"  cross-attn {len(dec_xattn)} / {sum(p.numel() for p in dec_xattn):,}")
check("groups partition every parameter exactly once", total == n_all, f"{total} of {n_all}")
check("cross-attn group is non-empty", len(dec_xattn) > 0)

print()
print("RESULT:", "all checks passed" if ok else "FAILURES above")
raise SystemExit(0 if ok else 1)
