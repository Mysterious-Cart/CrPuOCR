# Arm A2 — architecture, design, and full hyperparameters

**Status:** running (`runs/A2_xattn01`), epoch 1/10 complete: train CER 66.85%, dev TF CER 66.92%, 1,019 s/epoch.
**What it is:** the pipeline's recipe (arm A) with cross-attention LR brought down from ×15 to ×0.1 — i.e. the
MIX_QK50 rate. Everything else about A is preserved: 2-epoch warmup, 15% encoder-token dropout, dropout 0.1, no weight decay.

Every value below was read from the live process command line, `configs/config.yaml`, the model source,
or the arm's own log — none of it is reconstructed from memory.

---

## 1. Data pipeline

| item | value |
|---|---|
| train manifest | `D:/khmer-datasets/bilingual-filtered/train_106k_khmer.tsv` — 106,000 rows |
| dev manifest | `D:/khmer-datasets/bilingual-filtered/dev_khmer_tb.tsv` — 2,400 rows |
| limit | none (`limit=all`) |
| image loading | PIL → grayscale, 1 channel |
| normalisation | `(x/255 − 0.5)/0.5` → range [−1, 1] |
| resize | **none** — lines are fed at native resolution |
| chunking | **none** — one line = one encoder sequence |
| batching | ragged, padded per batch; `ignore_index=0` for pad |
| size cache | `image_sizes_cache.json` (0 newly measured — all 106,000 headers cached) |

The corpus is the packaged Khmer set: 867,762 pure-Khmer + 131,259 mixed-labelled rows available,
sampled to 106,000 and token-bounded. This is **not** the old `train_mix.tsv` (105,868 mixed lines) that
produced the P8/MIX_QK50 checkpoints.

## 2. Model architecture

```
line image (1, H, W) at native res
  → PatchTokenizer         8×8 strided conv + width-only merge
  → PositionalEmbed2D      separable learned H/W tables
  → ragged pad + key mask
  → NativeResEncoder       6-layer transformer, pre-LN, GELU
  → AutoregressiveDecoder  2-layer causal transformer, cross-attention to memory
  → logits (B, L, 2101)
```

### Parameter budget — total 16,849,333

| module | params | composition |
|---|---:|---|
| `patchify` | 1,207,680 | 8×8/s8 conv `proj` 24,960 (1→384) + `merge_stages` 1,182,720 |
| `pos` | 811,008 | `table_h` (1,384,64) = 24,576 + `table_w` (1,384,2048) = 786,432 |
| `encoder` | 8,285,184 | 6 × transformer layer (d=384, FFN=1024) |
| `decoder` | 6,545,461 | `tok_emb` 806,784 + `decoder` 4,733,184 (2 layers) + `out_proj` 808,885 + `pos_emb` 196,608 |
| **total** | **16,849,333** | matches the log line exactly |

The decoder's 6,545,461 params / 40 tensors are **exactly** the shape of the Netra `L10_5e5` checkpoint it was
warm-started from — the transfer is parameter-for-parameter, no adapter.

### 2.1 PatchTokenizer

- **Stem:** one strided convolution, kernel 8, stride 8, 1→384 channels, `stem_layers=1`
  (the 3-layer stem was tested separately and rejected: no gain at 1.6× cost).
- **Adaptive width-only merge:** for an H×W line, the token grid is `h=ceil(H/8)`, `w=ceil(W/8)`.
  If `h·w > max_tokens_per_line (2048)`, the smallest factor `f ∈ {1,2,4,8}` with `h·ceil(w/f) ≤ 2048` is chosen.
  Height is **never** subsampled — Khmer stacks superscript vowels above and *coeng* subscripts below the base
  letter (2.5–3× x-height), so vertical loss is the expensive direction.
- **Why a learned strided conv, not a resize:** bilinear resampling can only report values on its sampling grid,
  so a thin stroke or a small coeng falling between grid points is lost. Each merge stage is initialised as a
  0.5/0.5 box filter so an untrained downsample preserves signal.

### 2.2 Positional encoding (encoder side)

`pos_mode=table` — a **separable** pair of learned embeddings, `table_h` of shape (1, 384, 64) and
`table_w` of shape (1, 384, 2048). Rows and columns are embedded independently and combined, which is why the
table costs 811k params rather than 50M for a full 64×2048×384 grid.
The alternative (`pos_mode=xy`, explicit sin/cos of token-centre pixel coordinates) exists and was tried in
round 1; it is not used here.

### 2.3 Encoder — `NativeResEncoder`

| setting | value |
|---|---|
| layers | 6 |
| d_model | 384 |
| heads | 8 (head dim 48) |
| FFN | 1,024 |
| activation | **GELU** |
| normalisation | **pre-LN** (`norm_first=True`) |
| dropout | 0.1 |

### 2.4 Decoder — `AutoregressiveDecoder`

| setting | value |
|---|---|
| layers | 2 |
| d_model | 384 |
| heads | 8 (head dim 48) |
| FFN | 1,536 (= 4×d_model) |
| activation | **ReLU** |
| normalisation | **post-LN** (`norm_first=False`) |
| attention | causal self-attention + cross-attention to encoder memory |
| token embedding | 2101×384, **not** scaled by √d_model |
| positional | single learned `pos_emb` (512×384), trunc-normal std 0.1, added to token embeddings |
| output | `out_proj` 384→2101 |
| max decode length | 512 |
| qk-norm | **off** for A2 |

Note the asymmetry: encoder is pre-LN/GELU, decoder is post-LN/ReLU. That is inherited from the Netra decoder
the transfer came from, and it is the main reason the decoder can be swapped in as a drop-in block.

### 2.5 Tokenizer

| setting | value |
|---|---|
| scheme | `khmer_kcc_cluster` — `ClusterTokenizer` |
| vocab | 2,101 |
| special ids | pad 0 · unk 1 · sos 2 · eos 3 (identical to Netra's shipped vocab) |
| coverage | Khmer clusters via the KCC segmenter; Latin/digits via char segmenters (bilingual dispatch) |
| assets | `crpuc/assets/char2idx_cluster.json`, `idx2char_cluster.json` |

Khmer cluster tokens are the reason the effective sequence is short: a syllable that is 4–6 Unicode code points
becomes 1–2 ids. The 512-token decode cap is generous relative to the corpus's 3–110-character labels.

## 3. Optimisation hyperparameters

### 3.1 Three learning-rate groups

A2's differential is the defining feature of the arm:

| group | tensors | LR | what it covers |
|---|---:|---:|---|
| pixel | 90 | **7e-5** | patchify, positional tables, encoder |
| decoder | 32 | **7e-6** (= 7e-5 × 0.1) | token embedding, self-attn, FFN, output projection |
| cross-attn | 8 | **7e-7** (= 7e-5 × 0.1 × 0.1) | the decoder's cross-attention submodule |

Ratios: `--decoder-lr-scale 0.1`, `--xattn-lr-scale 0.1`.
Cross-attention therefore runs **100× below** the encoder — the setting that made MIX_QK50 stable, and the
single knob that distinguishes A2 from A (where the cross-attn rate was ×15, i.e. 150× higher).

These are enforced per epoch by a stored `lr_scale` per group. Before that fix, the epoch loop overwrote all
three groups with the pixel LR after epoch 1, silently erasing the differential — so every run before the fix,
A2 included in its lineage, needs this to be true rather than assumed. A2's log confirms it holds.

### 3.2 Schedule

- **Warmup:** 2 epochs, linear — `lr(e) = base · (e+1)/2` for e ∈ {0,1} → 3.5e-5, 7e-5.
  (This is the visible signature in the log: epoch 1 reports `lr=3.50e-05`.)
- **Decay:** cosine over the remaining 8 epochs down to `min_lr = 1e-6`.
- Epoch 2 of C showed `6.83e-05`, epoch 3 `6.34e-05` — the same curve.

### 3.3 Full hyperparameter table

| parameter | A2 value | source |
|---|---|---|
| optimiser | **Adam** (not AdamW) | `configs/config.yaml` |
| base LR | 7e-5 | CLI |
| decoder LR scale | 0.1 | CLI |
| cross-attn LR scale | 0.1 | CLI |
| min LR | 1e-6 | config |
| weight decay | **0** | default (`--weight-decay` not passed) |
| gradient clip | 1.0 (global norm) | config `grad_clip_norm` |
| schedule | linear warmup 2 ep → cosine | CLI + config |
| epochs | 10 | CLI |
| early-stop patience | 8 | config |
| precision | bf16 autocast, **no GradScaler** | config/log |
| batch budget | 32,768 tokens | CLI |
| max images/batch | 128 | CLI |
| attention element cap | 536,870,912 (2²⁹) | CLI |
| dropout | 0.1 | CLI |
| encoder-token dropout | **0.15** | CLI |
| positional mode | table | CLI |
| patch size | 8 | config |
| stem layers | 1 | default |
| qk-norm | off | not passed |
| decoder init | `D:/khmer-datasets/netra-runs/models/L10_5e5/best.pth` (40 tensors) | CLI |
| seed | 1234 | config |
| workers | 2 | CLI |
| device | cuda:0 | CLI |
| train probe | 384 | CLI |
| checkpoint criterion | **teacher-forced dev CER** (greedy reported, too slow to drive selection) | log |
| loss | cross-entropy, `ignore_index=pad_id(0)`, no label smoothing | source |
| decoder drift guard | none (`--abort-on-xattn-drift` not passed) | CLI |

### 3.4 Encoder-token dropout (the 0.15)

During training, 15% of the encoder's memory tokens are hidden from the decoder (masked out of cross-attention).
This was introduced to absorb the unfreeze hand-off pathology measured in the freeze experiment — a run that
unfroze the decoder at high LR regressed 6.7 pp and drove greedy CER to 649%; with 15% token dropout the same
hand-off cost only 0.1 pp. A2 carries it **and** the low cross-attention rate, which is precisely why A2 vs C is
worth running: C has the low rate without the token dropout.

## 4. What A2 is designed to answer

| comparison | isolated variable | status |
|---|---|---|
| **A2 vs C** | warmup (2 vs 0) + encoder-token dropout (0.15 vs 0) | running — both on identical data, identical LR structure |
| **A2 vs A** | cross-attention rate ×0.1 vs ×15 | A stopped at epoch 2 (63.49%), so this is a partial read |
| A2 vs P8 | single-card, 10 ep, new corpus vs 5090, 30 ep, old corpus | not comparable as-is — three variables at once |

## 5. Measured behaviour (epoch 1)

| metric | value |
|---|---|
| train CER | 66.85% |
| dev TF CER | 66.92% |
| dev greedy CER | 134.19% |
| train loss | 3.1107 |
| epoch time | 1,019 s |
| truncation | 0.03% |
| LR at that epoch | 3.50e-05 (warmup) |

Greedy CER of 134% is the decoder looping — the same failure mode seen in every arm, and the reason
teacher-forced CER is the selection criterion.

## 6. Known caveats

1. **The decoder is the small half** — 2 layers, 6.5M of 16.8M params, trained at 1/10 the LR. If capacity is
   the constraint (which the underfitting diagnostic points at), the decoder is the first place to look.
2. **Post-LN/ReLU decoder vs pre-LN/GELU encoder** — inherited from the transfer; untested as a variable.
3. **Token embeddings are unscaled** (no √d_model) — a Netra convention kept for checkpoint compatibility.
4. **10 epochs is short** for 106k lines. P8 reached 56.74% at 30 epochs on a comparable corpus size, so a
   plateau near 62–63% here is at least as likely to be a step-count artefact as a recipe verdict.
5. **`--pos-mode xy` is not tested in this arm** — round 1's xy arm diverged at 2e-4 and was never re-run at 7e-5.

## 7. Where it lives

| item | path |
|---|---|
| launcher | `queue_A2.ps1` (waits for a free card, then starts) |
| stdout / stderr | `runs/A2.log`, `runs/A2.err` |
| metrics | `runs/A2_xattn01/metrics.csv` |
| weights | `runs/A2_xattn01/best.pth`, `last.pth` |
| model source | `crpuc/model/model.py`, `patchify.py`, `pos.py`, `encoder.py`, `decoder.py` |
| train loop | `scripts/train.py` |
| config | `configs/config.yaml` |
