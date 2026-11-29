# CrPuOCR — architecture plan against the measured underfitting

**Verdict.** MIX_QK50 is not a converged-but-overregularised model and not a model starved of data:
it cannot fit the lines it trained on (train TF CER 50.11%, dev 58.29%). Before buying parameters,
the plan spends ~$4.50 of the ~$10 budget on three experiments that *locate* the binding constraint —
per-token information, routing capacity, or optimisation — because the diagnostic in hand cannot
separate them.

Ground truth taken as given: train TF CER 50.11% / exact 5.33% on 1,200 train lines vs dev 58.29% /
0.83%; CER by source (KHOB 13.4% … scene-text 62.4%); CER by height, inverting between train (≥256 px:
13.6%) and dev (≥256 px: 69.6%); 16,849,333 params; 105,868 lines; 409 s/epoch on 2×RTX 5060 Ti.

---

## 1. Diagnosis

### 1.1 The arithmetic says "cannot absorb", not "has not seen enough"

| quantity | value | how derived |
|---|---|---|
| tokens/epoch at patch 8 | **55.6 M** | `data/train_mix.tsv` height/width through `choose_downsample_factor` (`patchify.py:64-81`); mean 525 tokens/line, median 320 |
| optimizer steps in 50 epochs | **≈42,400** | 105,868 lines ÷ 125 lines/step (32,768 tokens × 2 ranks ÷ 525) |
| line-exposures | **5.3 M** | 50 × 105,868 |
| tokens per parameter | **165** | 2.78 G tokens ÷ 16.85 M params |
| pixels per character | median **18.6**, p10 **8.0**, p90 **44.0** | manifest width ÷ text length |
| token rows per line | median **8**, p95 **33**, max **291** | ceil(height / 8) |

165 tokens/param and 5.3 M line-exposures are past the point where a 17 M model should reach
double-digit train CER. The chunked predecessor reached 24% greedy CER at 66k steps; this model has
42.4k steps and 50% **teacher-forced** train CER. So "needs a longer schedule" — the verdict recorded
in `docs/training-log.md:120-133` — is the weakest remaining explanation. The 100-line smoke reaching
1.13% TF CER in 60 epochs confirms machinery and objective are fine; failure appears only once the
corpus is large enough to force one parameter set to cover the whole spread.

### 1.2 Mechanisms the numbers support, ranked by evidence

**M1 — per-token information starvation (strongest).** At patch 8 (`patchify.py:113-115:
Conv2d(1, 384, kernel_size=8, stride=8)`) a character 8-19 px wide occupies 1.0-2.3 tokens
horizontally, and the whole Khmer cluster stack (x-height + superscript vowels + coeng subscripts)
must fit in `median 8` token rows. The band table says exactly this: train CER **13.6% at ≥256 px**
(plenty of pixels per glyph) vs **52-57% at 48-127 px** (41% of the corpus, 43,045 lines). Same
weights, 4× difference — a 2101-way cluster classifier that sees ~1 token per glyph cannot separate
subscripts that differ by one stroke. *Confound to kill before spending:* height correlates with
source (real photos 29-34%, synthetic 53-62%), so the height table alone cannot separate "small
glyphs" from "rendered synth". §1.4 is the $0 measurement that does.

**M2 — routing starvation at the decoder.** Two post-LN layers, `dim_feedforward = emb_dim*4`
(`decoder.py:94-100`), 6.55 M params, of which only the Khmer LM prior currently works (greedy emits
fluent corpus phrases regardless of the image, `training-log.md:114-125`). The best run drives it at
**2e-5** while the randomly initialised pixel path gets 2e-4 (`train.py:742-754`); the patch arms ran
it at 7e-6 / cross-attn **7e-7**, i.e. frozen. Cross-attention must learn to route 320-2048 memory
tokens onto output positions — the exact capability that is missing — and every recent run starved it.

**M3 — capacity under-provisioned where the task needs it.** Encoder 8.29 M = 49.2% of the model at
`dim_feedforward=1024` (ratio 2.67, not the ViT-standard 4.0). Of the 12.0% pixel path (2.02 M),
**811 k are the separable position tables** (`pos.py:37-38`) and **1.18 M are four width-merge
stages** (`patchify.py:120-129`) — and the merge stages get gradient from only **9.4% of lines**
(factor-1: 95,898 of 105,868; the DDP path needed `find_unused_parameters=True` for exactly this).
1.18 M of 16.85 M params train on a tenth of the data while the encoder that must discriminate glyphs
gets a 2.67× MLP.

**M4 — optimisation throttles fitting.** Dropout 0.1 on every sublayer (`encoder.py:48-56`,
`decoder.py:94-99`, `config.yaml:39`) plus optional encoder-token dropout (`model.py:179-184`,
`train.py:630-633`) in a model that is underfitting; Adam without weight decay (`train.py:751`);
32 k tokens/rank = **125 lines/step**, a noisy gradient for a 2101-class classifier — every
anti-overfitting device applied to an underfitting run.

### 1.3 What the same numbers rule out

- **Data volume:** 91% of the Khmer corpus is synthetic, and the synthetic sources are the worst-fit ones (KhmerSynthetic1M 55.4%, document-synthetic 60.0%, scene-text 62.4%).
- **A wrong objective:** the 100-line smoke fits to 1.13%; CE with `ignore_index=pad` (`train.py:321-326`) is adequate for fitting.
- **Truncation:** 0.01% of lines exceed `max_tokens_per_line=2048` (median 320); `PatchTokenizer.truncated` counts the rest (`patchify.py:207-211`).

### 1.4 The $0 measurement to run before any spend

Re-run `scripts/diagnose_checkpoint.py` with a **source × height crosstab** on the same 1,200 train
lines (one eval pass, ~3 min, free locally). If small-height CER is bad *within every source*
(synthetic 48-127 px still ~55% while synthetic ≥256 px drops to ~15%) → **M1 is real**, fund
resolution work. If the height effect vanishes once source is controlled → **M1 is a source artefact**:
drop R5 and reallocate its $2.02 to R7.

---

## 2. Cost model (measured anchors, not guesses)

Anchors: **189 s/epoch** on one rented RTX 5090 at 32,768 tokens/rank over all 105,868 lines
(`runs/vast_patcharms/P8_CTRL.log:1-13`), and **409 s/epoch** on the 2×5060 Ti rig at the same budget.
A 5090 ≈ 2.16× the free rig, so at $0.49/h **one epoch costs $0.026**: the ~$10 budget is ~20 GPU-hours
≈ 388 baseline epochs. Money is not the constraint; 5090 availability is. Per-step cost below is scaled
by parameter count (the job is compute-bound at ~136 k tokens/s, `training-log.md:98-104`). VRAM scales
from the single measured anchor (64 k tokens/rank = 12.3 GB at d384/6L ⇒ **192 kB/token**, linear in d
and depth) and is an estimate ±15%: confirm any arm with `--limit 2000 --epochs 1` before committing.
The free local rig is 6.8 min/epoch at baseline — use it for R1/R2/R3, spend the 5090 on R5/R6.

---

## 3. Ranked proposals

Ordered by information per dollar. "Δ train CER" is a prior from the mechanism, to be replaced by
measurement on the same 1,200 train lines as the diagnostic — **not** dev, which is what let six flat
epochs look like progress.

| # | change | params (Δ, total) | s/epoch | 20 ep | VRAM @32 k/rank | expected Δ train CER |
|---|---|---:|---:|---:|---:|---:|
| — | baseline 6L d384 ff1024 | 16.85 M | 189 | $0.51 | 6.2 GB (measured) | — |
| R1 | scale-visible positions (`pos_mode: xy`) | −785 k (16.06 M) | 189 | $0.51 | 6.2 GB | −3 … −10 |
| R2 | optimisation floor (dropout/LR/accum) | 0 (16.85 M) | 189 | $0.51 | 6.2 GB | −5 … −15 |
| R7 | CTC auxiliary head on encoder tokens | +0.81 M (17.66 M) | 199 | $0.54 | 6.2 GB | −10 … −25 |
| R3 | decoder 2L → 4L, duplicate-initialised | +4.73 M (21.58 M) | 242 | $0.66 | 6.9 GB | −3 … −8 |
| R4 | encoder 8L, ff 1024 → 2048 | +9.06 M (25.91 M) | 291 | $0.79 | 8.2 GB | −5 … −12 |
| R5 | patch 8 → 4 | 0 (16.85 M) | 605 | $1.65 | 6.2 GB (fewer lines/step) | −10 … +5 |
| R6 | encoder d512/8L + 512→384 memory adapter | +18.33 M (35.18 M) | 395 | $1.07 | ≈11.6 GB | −5 … −15 |
| R8 | encoder d768/6L | +45.16 M (62.0 M) | 695 | $1.88 | ≈9.2 GB @24 k | −5 … −10 |

### R1 — Make glyph scale visible to the encoder *(highest info/$; one config line)*
- **Hypothesis.** M1/M3: 18.6 px/char median with p10 8.0 / p90 44.0 means one network must solve five
  resolutions while its position information is *deliberately* scale-free — the learned table is resized
  to the token grid (`pos.py:42-47`), so column 10 is 80 px on a factor-1 line and 1,280 px on a
  factor-16 line (`pos_explicit.py:1-9`). If that aliasing dilutes capacity, telling the model the scale
  relieves it for ~0 parameters.
- **Where.** `model.py:77-86` (the `pos_mode` branch already selects `ExplicitCoords2D`), `config.py:71`
  (already mapped from YAML), `train.py:599-601,676-677` (`--pos-mode xy` wired). Code change: none —
  `pos_mode: xy` at `configs/config.yaml:48`.
- **Sketch.** `pos_mode: xy   # 66 sin/cos + 2 log-scale feats -> Linear(66,384) = 25,728 params`
- **Expected.** −3 … −10 pt train CER, concentrated in the 48-127 px band; dev should move too, since
  scale features transfer across sources where learned tables do not.
- **Cost.** 20 ep × 189 s = **$0.51** (or free locally, 2.3 h).
- **Risk.** The 811 k tables are discarded and the position path restarts (`pos_explicit.py:28-29`);
  nothing else is perturbed, so the decoder warm start is intact.
- **Falsifier.** 20 ep vs a matched table control, in-band train CER. Under 3 pt → scale aliasing is not
  the throttle; stop R5/R6.

### R2 — Remove the anti-overfitting devices from an underfitting run
- **Hypothesis.** M4: dropout 0.1 everywhere, optional token dropout, and a decoder LR 10× below the
  pixel path are collectively capping the fit.
- **Where.** `train.py:742-754` (LR groups), `config.yaml:39` (`dropout`), `train.py:346-361` (no
  accumulation today), `train.py:630-633` (`--token-dropout`).
- **Sketch.**
  ```
  groups = [
      {"params": pixel,     "lr": base_lr,       "lr_scale": 1.0},   # 2e-4
      {"params": dec_rest,  "lr": base_lr * 0.5, "lr_scale": 0.5},   # 2e-5 -> 1e-4
      {"params": dec_xattn, "lr": base_lr * 1.5, "lr_scale": 1.5},   # 3e-4 unchanged
  ]
  # dropout: 0.0 (config.yaml:39) ; --token-dropout 0
  # accumulate 4 micro-batches -> 128k tokens/step (fewer, better-conditioned steps)
  ```
- **Expected.** −5 … −15 pt if M4 is real; ~0 is the useful answer if it is not.
- **Cost.** 1.00× (accumulation keeps tokens/epoch constant) = **$0.51**.
- **Risk.** Raising the decoder LR re-opens the cross-attention runaway `qk_norm` exists to bound
  (`model.py:51-55`): keep `--abort-on-xattn-drift` on, consider `--qk-norm`.
- **Falsifier.** The run itself — if train loss does not fall below ~1.0, M4 is dead.

### R7 — Dense per-token supervision (CTC auxiliary head)
- **Hypothesis.** The consequence of M1: with a single CE loss at the output, an encoder token that
  contributes to no output position gets no direct gradient. CTC on the memory forces every token to
  commit to a character or blank — precisely the glyph discrimination the height table says is missing.
- **Where.** `model.py:94-103` (head beside `decoder`), `model.py:173-199` (return `ctc_logits`),
  `train.py:311-328` (loss), plus targets in `collate_filtered` (`train.py:122-140`).
- **Sketch.**
  ```
  self.ctc = nn.Linear(c.d_model, c.vocab_size + 1)      # +808,885 params, blank = last
  ctc_logits = self.ctc(memory)                          # (B, S, V+1), once per batch
  ctc = F.ctc_loss(ctc_logits.log_softmax(-1).transpose(0, 1), ctc_targets,
                   mem_lens, tgt_lens, blank=vocab_size, zero_infinity=True)
  loss = ce + 0.3 * ctc
  ```
- **Expected.** −10 … −25 pt train CER, plus a decisive read: CTC converging while CE stalls means the
  bottleneck is the decoder's routing, not the encoder's representation.
- **Cost.** +5% (head once per batch) = **$0.54** for 20 ep.
- **Risk.** CTC needs `S ≥ 2L+1`; median S=320 vs median L=18 is fine, but factor-16 lines (367 of
  105,868) can violate it — assert and fall back to CE-only for those batches.
- **Falsifier.** 20 ep at weight 0.3; under 3 pt → the encoder already discriminates and the decoder is
  the whole story → jump to R3/R6.

### R3 — Deepen the decoder *without* losing the Netra warm start
- **Hypothesis.** M2: two post-LN layers cannot route 320-2048 memory tokens onto output positions while
  also holding the Khmer LM.
- **Where.** `decoder.py:93-112` plus a 7-line init after `load_decoder_weights` (`train.py:499-519`);
  `config.yaml:55` (`num_decoder_layers`).
- **Sketch.**
  ```
  # after load_decoder_weights(model, path, log): layers 2,3 are absent from Netra
  layers = model.decoder.decoder.layers        # 4 now
  src = [l.state_dict() for l in layers[:2]]
  for i in (2, 3):
      layers[i].load_state_dict(src[i - 2])    # stack the pretrained block, not random
  ```
- **Why not "widen the decoder".** `d_model`/`nhead` are single fields shared by encoder and decoder
  (`model.py:33-34` used at `:88-98`), so *any* width change breaks all 40 warm-start tensors
  (`train.py:513-515` aborts on mismatch). d512 gives a 10.82 M decoder starting from scratch — 6.55 M
  params of Khmer prior discarded to buy 4.27 M new ones. Duplicate-init keeps 100% of the prior and
  adds the depth for +4.73 M.
- **Expected.** −3 … −8 pt train CER; the greedy/TF gap should shrink more than TF alone.
- **Cost.** 1.28× = **$0.66** for 20 ep.
- **Risk.** The first steps are a 4-layer stack with two redundant pairs; symmetry is not a problem for a
  residual stack, but expect a slow first epoch.
- **Falsifier.** 20 ep; if greedy improves while TF does not, depth bought routing, not fitting — keep it
  and re-point the search at the encoder.

### R4 — Encoder depth + a 4× MLP (the standard small-ViT shape)
- **Hypothesis.** M3: 49% of the parameters at MLP ratio 2.67 is too thin for glyph discrimination.
- **Where.** `config.yaml:37-38` (`num_encoder_layers`, `dim_feedforward`), consumed at `model.py:87-93`
  → `encoder.py:48-58`.
- **Sketch.** `num_encoder_layers: 8` / `dim_feedforward: 2048` → 25,910,453 params (enc 17.35 M,
  +9.06 M; decoder untouched, warm start intact).
- **Expected.** −5 … −12 pt train CER if capacity-bound at all. Two knobs bundled deliberately: at 1.54×
  cost, separating them doubles the price for one bit of information, and there is no theory under which
  8L-ff1024 differs usefully from 6L-ff2048 here.
- **Cost.** 1.54× = **$0.79** for 20 ep; 8.2 GB is not a concern.
- **Risk.** None structural — config-only and warm-startable.
- **Falsifier.** Compare against R2's arm at 20 ep; under 5 pt and R6/R8 should never be funded.

### R5 — Patch 4 (finer tokens for the small-text majority)
- **Hypothesis.** M1 directly: 4× the pixels per token (~4.6 tokens/char) lets the encoder resolve
  subscripts that patch 8 collapses into one token.
- **Where.** `config.yaml:33` / `--patch-size 4` (`train.py:611-613,649-650`), consumed at
  `patchify.py:113-115` and `token_grid` (`patchify.py:34-40`).
- **Sketch.** `patch_size: 4` — nothing else; the token budget stays 2048.
- **Cost.** 112.6 M tokens/epoch (measured: 1064 tokens/line vs 525) = 2.02×, and attention per token
  rises with T (median 1105 vs 320) ⇒ **≈3.2×, $1.65 per 20 ep**. VRAM is *unchanged* at fixed
  `batch_tokens` — you buy fewer lines per step (median 29, split further to ~14 by `AttentionCappedBatches`,
  `train.py:183-215`, cap 2^27 at `:640-642`), not more memory.
- **Expected.** −10 … +5 pt. The four merge stages then serve far more lines (factor-1 share falls from
  90.6% to 65.7%), which also fixes the unused-parameter pathology.
- **Risk.** The smaller per-step batch can slow convergence independently of resolution — hence the
  equal-compute control in EXP-C, and the batch-size sanity run if patch 4 loses.
- **Falsifier.** EXP-C. The existing arms are *not* evidence: `runs/vast_patcharms` compared P8/P12/P16 at
  equal **epochs** (0.6405 / 0.6415 / 0.6549, 6 ep), where P16 consumed 47% of the control's tokens and
  still tied — and all three ran at cross-attn LR **7e-7** (near-frozen decoder) while still falling
  linearly. That bounds early-phase behaviour only.

### R6 — Widen the encoder to d512/8L with a 512→384 memory adapter *(only after a capacity slope)*
- **Hypothesis.** M3 at the scale that matters, if R4 shows a slope.
- **Where.** `model.py:33-34,87-103` (split `d_model` into encoder/decoder fields), `model.py:173` (adapt
  before the decoder), `config.yaml:35-38`, `config.py:62-73`.
- **Sketch.**
  ```
  # CrPuOCRConfig: enc_d_model=512, dec_d_model=384 (today a single shared d_model)
  self.encoder = NativeResEncoder(d_model=c.enc_d_model, ...)        # 25.22 M
  self.decoder = AutoregressiveDecoder(emb_dim=c.dec_d_model, ...)   # 6.55 M, warm start OK
  self.mem_proj = nn.Linear(c.enc_d_model, c.dec_d_model)            # 196,992 params
  # forward(): memory = self.mem_proj(memory)
  ```
- **Expected.** −5 … −15 pt train CER; 35,178,421 params at 2.09× cost.
- **Cost.** **$1.07** per 20 ep, ≈11.6 GB @32 k tokens/rank.
- **Risk.** An 11-line change across a dataclass and two call sites, plus a new random projection between
  a converged encoder and a pretrained decoder — that interface produced the earlier cross-attention
  runaway. Start `mem_proj` at the cross-attn LR, not the pixel LR.
- **Falsifier.** Do not run it unless R3+R4 together buy ≥10 pt at 1.5× params.

### R8–R10 (deferred; no budget)

| # | change | why it ranks last |
|---|---|---|
| R8 | encoder d768/6L (`config.yaml:35`) — 62.0 M, 3.68× | 4× R4's money for the same hypothesis; only if R4's slope is near-linear in params |
| R9 | height-adaptive merge: `(2,2)` stride-2 stage in `patchify.py:119-129` when `h_tok > 32` | the tail it targets (p95 = 33 rows) is 0.01% truncated — real but tiny |
| R10 | widen the *decoder* to d512 | discards all 40 warm-start tensors; revisit only if R7's CTC converges while CE stalls |

---

## 4. Recommended sequence — exactly three experiments

All judged on **train** TF CER over the same 1,200 lines as the diagnostic. Run §1.4 first (free): if it
says M1 is a source artefact, delete EXP-C and give its $2.02 to R7.

### EXP-A — "Is it the optimisation?" (R2, 20 ep, 1.05 h)
Isolates dropout + decoder LR + effective batch at baseline capacity (0 new parameters). Control: a
matched 20 ep baseline re-run at today's settings ($0.51) — required, because MIX_QK50's 50 epochs are not
comparable to 20 and the metric is new. **Cost $1.02.**
- **Kills:** if train CER moves <3 pt and train loss stays ≈1.2, M4 is dead and every remaining dollar goes
  to representation/capacity. If it moves ≥8 pt, all later arms are judged against this control.
- **Reads out:** the first true train-CER-vs-epoch curve. Its shape (still falling vs flat) decides whether
  20 epochs resolves anything for EXP-B and EXP-C.

### EXP-B — "Is it capacity?" (R4 + R3 vs EXP-A's control, 20 ep each)
Isolates encoder width/depth (1.54× params) and decoder depth (1.28×) as two arms against one control —
the only pair of knobs that can explain "fits 100 lines, not 105k". **Cost $1.45.**
- **Kills:** if neither arm beats the control by ≥5 pt at equal epochs, capacity is not the constraint: R6,
  R8 and R10 are cancelled and the rest of the budget goes to EXP-C plus R7.
- **Asymmetry to watch:** R3 helping greedy but not TF ⇒ routing-limited; R4 helping TF but not greedy ⇒
  representation-limited. That split is worth more than the CER delta, because it selects whether R5 or R7
  comes next.

### EXP-C — "Is it resolution?" (patch 8 × 30 ep vs patch 4 × 15 ep)
Equal *compute* (1.67 G vs 1.69 G tokens), not equal epochs — the mistake the patch arms made. 30 baseline
epochs ≈ $0.77; 15 patch-4 epochs ≈ $1.23. **Cost $2.02.**
- **Kills:** patch 4 must beat 30-epoch patch 8 by **>5 pt** in-band train CER to justify 3.2× the per-epoch
  cost. Matching it means resolution is not the binding constraint, and M1 is downgraded to "true but not
  the budget item".
- **Confound to hold fixed:** patch 4 shrinks the per-step batch to 14-29 lines. If it loses, run 5 epochs at
  `--batch-tokens 8192 --max-images 16` ($0.16) to confirm the loss is resolution-driven, not batch-driven.

**Totals.** $1.02 + $1.45 + $2.02 = **$4.49**, leaving **$5.51** — enough for R7 (CTC, $0.54 at 20 ep), a
40-epoch confirmation of the winning mechanism (~$1.10), and one 3.2×-cost long run ($2.00) if EXP-C
succeeds. R1 rides the free local rig (2.3 h) at no dollar cost.

---

## 5. DO NOT BOTHER

| idea | one line of evidence |
|---|---|
| More synthetic data volume | 91% of the Khmer corpus is already synthetic and the synthetic sources fit worst (55.4-62.4%) while train CER sits at 50% — the model cannot consume what it has |
| Freeze the decoder (or run it at ~1e-7 as the patch arms did) | `runs/vast_patcharms/*.log` ran at cross-attn 7e-7 and stalled at 64-65% TF after 6 epochs; cross-attention is the one component that must adapt (`training-log.md:106-125`) |
| Patch 16 as an accuracy lever | P16 0.6549 vs P8 0.6405 at equal epochs — 1.55× faster, slightly worse; a speed knob that worsens the 8 px/char problem |
| More attention heads at fixed d | `nhead` is shared by encoder and decoder (`model.py:33-34` → `:88-98`): changing it breaks all 40 warm-start tensors for zero net parameters |
| Label smoothing / weight decay / more regularisation | train loss is 1.2 nats over 2,101 classes — under-confident, not over-confident; both levers push the wrong way |
| A 3-layer conv stem as the capacity fix | `runs/STEM3_15EP_local` (17.66 M) 0.7119 at epoch 10 vs `runs/DROP15_15EP_local` (16.85 M) 0.7290 — 1.7 pt for +5% params, inside noise, both confounded by 15% token dropout |
| Returning to resize/chunking | coeng survival is the one place this architecture wins (85.9% vs 13.7% for the chunked model); don't trade the only measured advantage to fix fitting |
| Bigger position tables (`pos_max_h` 64 → 256) | median line is 8 token rows and p95 is 33; `F.interpolate` (`pos.py:42-47`) already covers 291-row tails — 811 k params of budget, not a limit |
| A longer schedule as the primary fix | 42.4k steps and 5.3 M line-exposures are past where a 17 M model should reach double-digit train CER; the chunked model hit 24% greedy at 66k steps |
