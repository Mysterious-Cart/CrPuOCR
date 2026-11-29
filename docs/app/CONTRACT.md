# CrPuOCR Web App — build contract

Two processes, one contract. Python owns PDF handling and inference; Blazor owns the UI.
Nothing is embedded: the model weights are a separate file on disk.

```
CrPuOCR/
  app/
    models/crpucocr.pth          weights, separate file (loaded, never imported)
    python/                      FastAPI service (backend for ML + PDF)
      main.py                    routes
      segmenter.py               PDF -> pages -> line boxes
      recognizer.py              CrPuOCR model wrapper
      config.py                  weights path, device, DPI, thresholds
      requirements.txt
      data/<doc_id>/             per-document artifacts (pages, lines, meta.json)
    web/CrPuOCR.Web/             Blazor Web App, .NET 10, Interactive Server
```

## Model weights

`config.py` reads, in order: env `CRPUOCR_WEIGHTS`, then `app/models/crpucocr.pth`.
Startup fails loudly if the file is missing or the state dict does not match.
The weight file is git-ignored and copied in, never checked in.

## Segmentation contract

Render each PDF page with PyMuPDF at `DPI=300`, grayscale, into a numpy array.

1. **Binarize** with Otsu (`cv2.threshold` or a numpy implementation; no cv2 dependency
   required if absent).
2. **Rows**: horizontal projection (count of ink pixels per row). A row is "ink" if the
   count exceeds `max(2, 0.5% of width)`. Group consecutive ink rows into bands,
   merging bands separated by gaps smaller than `line_gap_frac * median_text_height`.
3. **Columns**: for each band, vertical projection; split where a gap exceeds
   `column_gap_frac * width` (default 0.04) so a two-column document does not become
   one nonsense line.
4. **Crops**: pad each box by `pad_px` (default 4) and clamp to the page. Crops are
   saved at native resolution — no resizing, no fixed height. The model sees exactly
   what it was trained on.
5. Drop boxes with height < 8 px or width < 8 px, and boxes taller than 15% of the page
   (those are usually figures or table rules, not text lines).

Every crop records `bbox = [x, y, w, h]` in page pixel coordinates at the render DPI.

## HTTP API (service on 127.0.0.1:8400)

All JSON unless stated. Errors: `{"detail": "..."}` with 4xx/5xx.

| method | path | body | returns |
|---|---|---|---|
| GET | `/health` | — | `{"status":"ok","device":"cpu","weights":"...","model_ready":true}` |
| POST | `/api/documents` | multipart `file` = PDF | `DocumentSummary` (below) |
| POST | `/api/documents/{doc_id}/recognize` | optional `{"line_ids":[...]}` | `RecognizeResult` |
| GET | `/api/documents/{doc_id}` | — | `DocumentSummary` |
| GET | `/api/documents/{doc_id}/page/{index}.png` | — | PNG |
| GET | `/api/documents/{doc_id}/line/{line_id}.png` | — | PNG |
| DELETE | `/api/documents/{doc_id}` | — | `{"deleted":true}` |

```jsonc
// DocumentSummary
{
  "doc_id": "8f3a…",
  "filename": "report.pdf",
  "dpi": 300,
  "page_count": 3,
  "pages": [
    {
      "index": 0,
      "width": 2480, "height": 3508,
      "page_url": "/api/documents/8f3a…/page/0.png",
      "lines": [
        {"id": "p0_l0", "bbox": [120, 340, 1800, 42],
         "crop_url": "/api/documents/8f3a…/line/p0_l0.png", "text": null}
      ]
    }
  ]
}

// RecognizeResult
{
  "doc_id": "8f3a…",
  "pages": [{"index": 0,
             "lines": [{"id": "p0_l0", "text": "…", "confidence": 0.93}],
             "text": "…\n…"}],
  "text": "full document text"
}
```

`text` in `DocumentSummary` is `null` until `/recognize` has run; the recognizer caches
the result in `meta.json` so a second call is instant.

## Blazor app (.NET 10)

- Template: `dotnet new blazor` (Interactive Server render mode), project `CrPuOCR.Web`.
- `BaseAddress` of the Python service comes from `appsettings.json` →
  `CrPuOcr` `ApiBaseUrl` (default `http://127.0.0.1:8400`).
- One page (`/`): drag-drop or pick a PDF → upload → page list on the left, selected
  page rendered on the right with line boxes overlaid (absolutely positioned divs scaled
  from page pixel coords to displayed size), a "Recognise" button, and a text panel with
  copy + download `.txt`.
- Show per-line text in a tooltip or side list on hover; low-confidence lines (<0.5)
  highlighted amber.
- Basic states: uploading, segmenting, recognising, error banner with the service's
  `detail` message.

## Definition of done

1. `python app/python/main.py` (or uvicorn) serves `/health` with `model_ready: true`
   and real weights loaded from `app/models/crpucocr.pth`.
2. Uploading a real PDF returns pages with a plausible line count (not 0, not one box
   per page) — verified on a Khmer document.
3. `/recognize` returns Khmer text per line.
4. `dotnet run` in `app/web/CrPuOCR.Web` serves a page that does the whole flow.
5. `verify.md` records the actual commands run and their output.

## Non-negotiables

- Weights in a separate file; no `torch.save` payloads inside the repo other than that file.
- No resizing of line crops anywhere in the pipeline.
- No network calls from the Blazor app other than to the configured API base.
- Python service has its own venv (`uv venv app/python/.venv`), never another project's.
