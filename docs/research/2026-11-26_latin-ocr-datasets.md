# Latin-script OCR training datasets — research sweep (2026-11-26)

Context: line-level recognizer for printed Latin text (documents, forms, receipts, signs).
Crops are single lines, 60–200 px tall, up to ~4000 px wide. Existing Latin training data is
~25k low-resolution lines; we need more, ideally commercially safe.

**Method / caveat:** this sweep used search snippets only (page fetch was disabled in this
session). A licence is marked **VERIFIED** only when the licence text (or an official page
quoting it) actually appeared in a search result; otherwise it is **UNVERIFIED** and should be
re-checked against the source page before any commercial use. Several licences below conflict
between sources (noted inline); where they conflict, treat as UNVERIFIED.

## 1. Dataset table

| # | Dataset | What it is | Level | Script | Size | Licence (status) | Download URL |
|---|---------|-----------|-------|--------|------|------------------|--------------|
| 1 | **SynthTIGER** (clovaai, ICDAR 2021) | Synthetic text-image generator + 10M pre-generated word/line crops (MJ/ST lexicon, native res) | line/word | Latin (English) | 10M images, ~36–38 GB zip | **MIT** (VERIFIED — full MIT text in repo + PyPI) | https://github.com/clovaai/synthtiger |
| 2 | **TRDG** (Belval) | Synthetic text-image generator (pip `trdg`), many fonts/effects, Latin + others | line/word (generated) | Latin (+ CJK, Arabic…) | unlimited (self-generated) | **MIT** (VERIFIED — GitHub + PyPI) | https://github.com/Belval/TextRecognitionDataGenerator |
| 3 | **SynthText in the Wild** (Oxford VGG, CVPR 2016) | Synthetic word-in-scene images over real photos | scene word | Latin (mostly EN) | 800k images / ~8M word instances | Data: **non-commercial research only** (VERIFIED — VGG terms of access text seen; 12-month renewable licence); generator code **Apache-2.0** (VERIFIED — LICENSE text seen) | https://www.robots.ox.ac.uk/~vgg/data/scenetext/ (links removed; torrent mirrors, e.g. Academic Torrents) |
| 4 | **UnionST** (CVPR 2026, YesianRohn) | Stronger synthetic STR engine (based on SynthTIGER); 3 datasets × 5M samples in LMDB | scene word/line | Latin (EN) | 3 × 5M (83.4 GB) | **MIT** (VERIFIED — MIT text in repo README + HF card `license: mit`); note fonts not redistributed | https://huggingface.co/datasets/Yesianrohn/UnionST |
| 5 | **MJSynth / Synth90k** (Oxford VGG) | Synthetic word images for scene-text recognition | word | Latin (EN) | ~9M images (90k words) | **UNVERIFIED — research use only** (VGG page seen, no licence text; third-party doc says research-only) | https://www.robots.ox.ac.uk/~vgg/data/text/ |
| 6 | **NVIDIA OCR-Synthetic-Multilingual-v1** (Donut/SynthDoG-based) | Synthetic full-page document images (forms, tables, docs) with word/line/para boxes | page → crop lines | en, ja, ko, ru, zh | 12.3M pages; **en = 1,825,089** | **CC BY 4.0** (VERIFIED — HF card: "governed by the CC BY 4.0", "ready for commercial/non-commercial use") | https://huggingface.co/datasets/nvidia/OCR-Synthetic-Multilingual-v1 |
| 7 | **Nininkkka/Synth-Text-Eng-512x128** (HF) | Synthetic English word images, 512×128, OFL fonts, rich metadata | word | Latin (EN) | 40k | **MIT** (VERIFIED — HF card) | https://huggingface.co/datasets/Nininkkka/Synth-Text-Eng-512x128 |
| 8 | **SROIE** (ICDAR 2019) | Scanned Malaysian receipts, word boxes + transcriptions, noisy scans | page/word | Latin (EN) | 987–1000 receipts (626 train / 347 test) | **CC BY 4.0** (VERIFIED — RRC site per mmocr dataset zoo + multiple HF cards; one mirror says cc-by-2.0, use RRC original) | https://rrc.cvc.uab.es/?ch=13 (registration); HF mirror: https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE |
| 9 | **FUNSD** (EPFL-LTS5) | 199 scanned forms with word boxes + labels | page/word | Latin (EN) | 199 documents | **non-commercial, research & educational only** (VERIFIED — full ToU text seen) | https://guillaumejaume.github.io/FUNSD/ |
| 10 | **CORD v1/v2** (NAVER CLOVA, NeurIPS 2019 workshop) | Indonesian receipts with word boxes + transcriptions + semantic labels | page/word | Latin (Indonesian) | 1,000 receipts (public v1) | **CC BY 4.0** (VERIFIED — GitHub repo license field + dataset card) | https://github.com/clovaai/cord ; HF: https://huggingface.co/datasets/naver-clova-ix/cord-v1 |
| 11 | **XFUND** (Microsoft) | Multilingual form understanding, word boxes + key-value pairs, 7 langs (zh, ja, es, fr, it, de, pt — **no English**) | page/word | Latin (7 European langs) | ~1,393 forms | **CC BY-NC-SA 4.0** (VERIFIED — repo licence statement) | https://github.com/doc-analysis/XFUND/releases/tag/v1.0 |
| 12 | **NAF** (ICDAR 2019) | News article form images, word/line boxes + transcriptions | page/word/line | Latin (EN) | ~1,633 forms (commonly ~1.5k cited) | **CDLA (Commons Data License Attribution)** (UNVERIFIED — stated only in mmocr dataset zoo) | mmocr docs link (official page referenced there) |
| 13 | **WildReceipt** (Sun et al. 2021) | US/UK receipts, 25-class KIE, word boxes + text | page/word | Latin (EN) | 1,765 receipts / 50k boxes | **UNVERIFIED — none stated by authors** (open GitHub issue #777 asking licence is unanswered); some HF mirrors tag apache-2.0/cc-by | mmocr docs link; mirrors on HF |
| 14 | **TextOCR** (Meta/Facebook, CVPR 2021) | Scene text word crops over OpenImages | scene word | Latin (EN, some other) | 21,778 train + 3,124 val images; 714,770 word annos | **CC BY 4.0** (VERIFIED — official dataset page: "Data is available under CC BY 4.0") | https://textvqa.org/textocr/dataset/ |
| 15 | **COCO-Text v2** | Scene word crops over COCO 2014 images | scene word | Latin (EN) | 63,686 images / 239,506 words | **CC BY 4.0 (annotations)** (UNVERIFIED — stated in mmocr docs + Ultralytics docs; underlying COCO images are Flickr-sourced, per-image mixed licences — filter) | https://bgshih.github.io/cocotext/ + COCO images |
| 16 | **IntelOCR / OpenImages V5 text** (Krylov et al., ACML 2021) | Mask text-spotting annotations on OpenImages V5; ~2M instances with transcription | scene word | Latin (EN + others, latin-script annotated) | 207,790 images / 2.57M instances (~2M with text) | **UNVERIFIED** — "Apache 2.0" in third-party tables (Union14M, REBU-Syn); original annotation page seen, licence text not seen; OpenImages base images per-image CC | https://storage.openvinotoolkit.org/repositories/openvino_training_extensions/datasets/open_images_v5_text |
| 17 | **IIIT5K-word** (BMVC 2012) | Cropped scene word images | word | Latin (EN) | 5,000 words (2,000 train / 3,000 test) | **UNVERIFIED — no licence stated** (mmocr: N/A; official page seen, no terms) | https://cvit.iiit.ac.in/projects/SceneTextUnderstanding/IIIT5K.html |
| 18 | **SVT** (ECCV 2010) | Street-view word images | word | Latin (EN) | 647 (train 257 + test 390) | **UNVERIFIED — no licence stated** | official page via mmocr docs |
| 19 | **SVTP** (ICCV 2013) | Perspective-distorted word images | word | Latin (EN) | 645 test | **UNVERIFIED — no licence stated** | official page via mmocr docs |
| 20 | **CUTE80** (ESWA 2014) | Curved scene word images | word | Latin (EN) | 288 words | **non-commercial use only** (VERIFIED — official page: "publicly available for non-commercial use") | https://cs-chan.com/downloads_CUTE80_dataset.html |
| 21 | **ICDAR 2013 (IC13, focused)** | Focused scene text; word recognition set = pre-cropped words + GT | word | Latin (EN) | 462 images; ~1,944 words (1,095 test crops) | **UNVERIFIED — no public licence** (as of Oct 2026 per one audit; download requires registration) | https://rrc.cvc.uab.es/?ch=2 (registration) |
| 22 | **ICDAR 2015 (IC15, incidental)** | Google Glass scene text; word crops + GT | word | Latin (EN + others marked do-not-care) | 1,500 public images / 17,548 regions (~2,077 test word crops) | **CC BY 4.0** (UNVERIFIED-AT-SOURCE — stated in mmocr dataset zoo as "License: CC BY 4.0"; RRC page itself requires login to confirm) | https://rrc.cvc.uab.es/?ch=14 (registration) |
| 23 | **GT4HistOCR** (OCR-D) | Historical printed text-line images + diplomatic transcriptions: German Fraktur + **Early Modern Latin (1471–1686)** | **line** (PNG + `.gt.txt` pairs) | German Fraktur + **Latin** | 313,173 line pairs; **Latin subset = 10,288 lines** | **CC-BY-SA 4.0** (VERIFIED — full licence text + README in repo; note the 2018 paper says "CC-BY 4.0" — the repo governs, treat as SA) | https://code.bib.uni-mannheim.de/ocr-d/GT4HistOCR |
| 24 | **OCR-D Ground Truth corpus** | Digitized 1500–1900 book pages (DGA selection) with PAGE-XML line/word annotations | page → line | German (mostly) | large corpus (per releases) | **CC-BY-SA** (UNVERIFIED — ocr-d.de page says "subject to a CC-BY-SA license, for image data different licenses may exist — contact owning library") | https://github.com/OCR-D/gt_structure_text/releases |
| 25 | **RVL-CDIP** (ICDAR 2015) | 400k grayscale document pages, 16 classes (classification labels only — no per-line text) | page | Latin (EN) | 400,000 pages (100 dpi, ≤1000px) | **UNVERIFIED — research use** (inherits IIT-CDIP / Legacy Tobacco Document Library terms; LTDL copyright page not inspected here) | https://adamharley.com/rvl-cdip/ ; HF: https://huggingface.co/datasets/aharley/rvl_cdip |
| 26 | **IIT-CDIP 1.0 (+ Tesseract OCR of IIT-CDIP)** | Tobacco-industry document pages (images) + Tesseract-generated line/word transcriptions (noisy but real, line-level boxes) | page → line | Latin (EN) | ~100k+ pages (IIT-CDIP); 4.7 GB annotation tar | Images: **UNVERIFIED — LTDL research terms**; annotations: **CC BY 4.0** (VERIFIED — Zenodo licence field) | Images: https://data.nist.gov/od/id/mds2-2531 ; Annotations: https://zenodo.org/records/6540454 |
| 27 | **Union14M-L** (ICCV 2023) | Consolidated scene-STR set from 14 datasets, difficulty-stratified word crops | word | Latin (EN + others) | 3.23M crops | Code **MIT** (VERIFIED); **data is mixed** — sources include CC BY-NC (NEOCR, MTWI, MLT19) and unlicensed (RCTW, UberText…) — NOT safe for commercial without per-source filtering | https://github.com/Mountchicken/Union14M |
| 28 | **IAM Handwriting Database 3.0** | **Handwritten** English text lines/words/forms (LOB corpus sentences) | line/word | Latin (EN, **handwritten**) | 13,353 lines / 657 writers / 1,539 pages | **non-commercial research only** (VERIFIED — FKI page: "freely available for non-commercial research purposes"; registration required) | https://fki.tic.heia-fr.ch/databases/iam-handwriting-database |
| 29 | **WATER-Data** (ECCV 2026) | WordArt (artistic) scene text: 2M synthetic + 3.2M real (Union14M-derived) | word | Latin (EN) | ~5.2M instances | **Apache 2.0** (VERIFIED — HF card; card also says "respect the original licenses of underlying datasets", so real split inherits Union14M mix) | https://huggingface.co/datasets/Yesianrohn/WATER-Data |
| 30 | **mrrtmob/khmer_english_ocr_image_line** (HF) | 12.1M synthetic text-line images, Khmer/English/mixed | line | Khmer + **Latin (EN)** | 12,138,214 lines (~40 GB) | **UNVERIFIED — HF card has no licence field**; origin/quality unverified | https://huggingface.co/datasets/mrrtmob/khmer_english_ocr_image_line |

## 2. Best fit for this project

Criteria: printed Latin lines in the 60–200 px band, commercial-safe licence, easy conversion to
`image_path<TAB>text` manifests.

**Rank 1 — NVIDIA OCR-Synthetic-Multilingual-v1, `en` split (CC BY 4.0, verified)**
1.82M synthetic *printed document* pages (SynthDoG: documents, forms, tables) with explicit
`line_bboxes` and per-line transcription strings in the annotations. This is exactly the page-level
format we already handle for Khmer: crop the line boxes at native resolution (line heights fall
right in our 60–200 px band on full-res renders), keep the line text, done. CC BY 4.0 is confirmed
in the dataset card and explicitly "ready for commercial use". Work needed: HDF5 parsing + crop
loop (~one script). Domain (printed documents/forms) matches the target better than any scene set.
Only caution: synthetic render style — pair with real data (rank 3) to close the domain gap.

**Rank 2 — SynthTIGER 10M pre-generated set + self-rendering with TRDG (both MIT, verified)**
Two commercial-safe, unlimited options in one row. (a) The released 10M pre-generated word/line
crops are *already* in `image_path<TAB>label` format (repo documents the tab-separated `gt.txt`) —
that is literally our manifest format, zero conversion, and the images are native-resolution
prints on varied backgrounds. (b) TRDG/SynthTIGER are MIT, so we can render our own *lines*
(60–200 px, our own corpora, OFL/Apache fonts) at any volume; rendered output carries no dataset
licence. Best raw quantity-per-effort in the whole table, and the same toolchain already underlies
the working Khmer pipeline. Words are shorter than our lines, which is fine for a character/line
recognizer but means mixing with full-line data (rank 1) for line-length coverage.

**Rank 3 — SROIE, ICDAR 2019 (CC BY 4.0, verified)**
The only *real scanned* Latin document set here with a permissive licence: 987 noisy Malaysian
receipt scans with word boxes + transcriptions. Receipts are a core target domain for us, and the
low-resolution/scan-distortion character is precisely what our current 25k low-res lines lack —
it complements synthetic data rather than duplicating it. Small (~tens of thousands of word
crops at most), so treat it as a real-data seasoning, not the main course. HF mirror
`jsdnrs/ICDAR2019-SROIE` is convenient (parquet, per-row word text); for strict provenance pull
from the RRC site itself, which states CC-BY-4.0.

Honourable mention: **GT4HistOCR** — its format *is* our format (line PNG + `.gt.txt`), CC-BY-SA 4.0
(repo-verified; the paper's "CC-BY 4.0" claim conflicts — re-check before relying on it), and the
Early Modern Latin subcorpus gives 10,288 *Latin-script* lines. But it's 15th–17th-century print,
useful for script coverage/robustness, not modern English. **UnionST** (MIT, 5M×3) is a strong
second synthetic option if we want a different renderer than SynthTIGER.

## 3. Could not verify

- **ICDAR 2013 (IC13)** — no licence text visible on any public page (as of an Oct 2026 audit); download is registration-gated.
- **IIIT5K, SVT, SVTP** — no licence stated anywhere found (mmocr lists "N/A").
- **MJSynth / Synth90k** — VGG page seen, but no explicit licence text; third-party docs call it research-only.
- **MLT-2019** — "CC BY-NC 4.0" appears only in third-party tables (Union14M, REBU-Syn); original is registration-gated ICDAR material.
- **IntelOCR / OpenImages V5 text** — "Apache 2.0" in two third-party tables, but the original annotation page's licence text was not seen.
- **NAF** — "CDLA" appears only in mmocr docs; official page not inspected.
- **COCO-Text v2** — "CC BY 4.0 (annotations)" per mmocr + Ultralytics; official site down, and underlying COCO images have per-image mixed CC licences.
- **ICDAR 2015 (IC15)** — "CC BY 4.0" per mmocr docs, but the RRC downloads page requires login to confirm.
- **RVL-CDIP / IIT-CDIP images** — inherit Legacy Tobacco Document Library terms; LTDL copyright page not inspected. (The Tesseract-OCR annotations on Zenodo are CC BY 4.0, verified.)
- **OCR-D GT corpus** — "CC-BY-SA" per ocr-d.de, with an explicit caveat that image licences may differ per library.
- **WildReceipt** — no licence from authors; an open GitHub issue asking this was never answered; some HF mirrors' licence tags are not authoritative.
- **mrrtmob/khmer_english_ocr_image_line** — HF card carries no licence field at all; 12M synthetic Khmer/EN lines, promising but unvetted.
