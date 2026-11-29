# Khmer handwriting labelling guide — student notebooks

Purpose: produce line-level training data for a handwriting recogniser (HTR) from
scanned student notebooks. The rules below exist because every one of them, if left
ambiguous, forces a later re-labelling pass over the whole corpus.

## 1. The unit

**One box = one visual line**, as the student wrote it. Never merge two visual lines
into one box, even when the second is a short continuation.

**Do not split one line into two boxes** at a long word gap.

## 2. Box geometry (this is where Khmer differs from Latin)

Khmer stacks vertically: a cluster can be 2.5-3x the height of its base letter, with
coeng subscripts hanging below and above-vowels rising above.

| rule | detail |
|---|---|
| **top edge** | include the tallest above-vowel of *this* line (bantoc, sra-e, etc.) |
| **bottom edge** | include the lowest coeng subscript of *this* line |
| **overlap with neighbours** | **allowed and expected** — adjacent boxes may share 30-40% of their height. Never shrink a box to avoid overlap |
| **ownership** | a subscript belongs to the line of the **base letter it attaches to**, regardless of whose vertical band it visually occupies |
| **width** | from first ink to last ink of the line; do not include the ruled margin |

Rationale: a non-overlapping tiling always clips somebody's coeng. Overlapping boxes
are how IAM and Kraken-trained corpora are built. What must never be ambiguous is the
*label*, not the pixels.

## 3. Text conventions

| situation | convention |
|---|---|
| struck-through text | **omit it entirely**; do not reproduce it, do not place a marker |
| insertions with a caret | put the text where the caret points, not where the ink sits |
| unclear / illegible word | `⟨?⟩` — a real, filterable token. Never guess silently |
| blank or ruled-only line | **skip it**; do not create an empty box |
| page numbers, dates, margins, teacher's marks | separate field (`marginalia`); never mixed into line text |
| spelling | transcribe **exactly as written**, errors included — this is a recogniser, not a corrector |
| Khmer coeng/subscripts | full Unicode; if the student omitted a coeng, leave it omitted |
| Latin words inside Khmer text | transcribe as written, same box (the tokenizer already handles mixed script) |
| numerals | keep Khmer digits as Khmer digits; do not convert |
| math | one convention, applied everywhere: LaTeX in a `math` field, never mixed into prose text |
| unclear handwriting style vs error | if a fluent reader would read it, transcribe it; only use `⟨?⟩` when genuinely undecidable |

## 4. Quality control

- **Double-transcribe a random 5%** of lines, independently.
- Report disagreement rate. **Above 3% means the conventions are ambiguous** — fix the
  guide before labelling more, not after.
- Re-check 10 pages at the end of the first 50, and again at 200, for drift.

## 5. Throughput expectations

| situation | rate |
|---|---|
| boxes already drawn, fluent reader | 10-20 lines/min |
| drawing boxes yourself | roughly half that |
| Khmer Unicode typing | the real bottleneck: ~8-15 wpm |

A 40-line page is therefore 2-4 minutes of pure transcription. Budget 200 pages at
**7-13 hours**, and treat typing speed — not eyesight — as the constraint.

## 6. What the export must contain per line

| field | why |
|---|---|
| `image` (page) | page-level training stays possible without re-labelling |
| `x, y, w, h` (page pixels) | crops, plus the page-zone embedding later |
| `text` | the transcription |
| `page_id`, `line_idx` | ordering, deduplication, QA sampling |
| `flags` | `unclear`, `marginalia`, `math` — so subsets can be filtered without re-reading |

Storing page coordinates costs nothing during labelling and is the only thing that
cannot be reconstructed afterwards.

## 7. Do not do these

- Do not white-out neighbouring lines inside a crop (see section 2 — the recogniser
  must learn to ignore bleed, because inference will have bleed).
- Do not resize, binarise, or JPEG-compress the source page. Thin pencil strokes do
  not survive it.
- Do not correct the student's spelling "for consistency".
- Do not label a page you cannot read fluently without marking it `unclear` at page
  level — otherwise you poison the training set with guesses.
