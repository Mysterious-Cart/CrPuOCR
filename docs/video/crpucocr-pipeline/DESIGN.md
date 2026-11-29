# DESIGN — CrPuOCR pipeline explainer

## Style Prompt

Technical, quiet, precise. The subject is a scanner pipeline, so the frame should
feel like a measurement instrument, not a product ad: near-black ground, the line
crops presented as paper artefacts, everything else carried by typography and a
single accent pair. Motion is mechanical and confident — grids slide, tokens
collapse in half, nothing bounces.

## Colors

| role | hex | use |
|---|---|---|
| ground | `#0E1013` | page background |
| surface | `#171A1F` | cards, panels |
| paper | `#F4EFE6` | the line-crop card only (the document is the one warm object) |
| ink | `#F2F4F7` | primary text |
| muted | `#8A9199` | labels, captions, units |
| token (amber) | `#E5A13C` | patch/token counts, the active patch |
| position (teal) | `#3FC1A8` | positional embedding scenes and axes |
| negative (red) | `#D4553F` | the crossed-out Netra steps (resize, chunk) |

## Typography

- Display + body: `system-ui, "Segoe UI", Inter, sans-serif`
- Numerals and code: `"Cascadia Mono", Consolas, monospace`, `tabular-nums`
- Headlines 64–84 px, body 24–28 px, data labels ≥ 18 px. Never below 18 px.

## Motion

- Entrances: `power3.out` for panels, `expo.out` for the big readouts, `power2.out`
  for stagger groups. Three distinct eases per scene.
- Scene changes are covered by a full-frame curtain wipe (a single clip on its own
  track), so no cut is ever visible.
- The patch grid sweeps left→right once, at reading speed. The merge scene animates
  every second column closing — width only, height never moves.

## What NOT to Do

- No gradients on the dark ground (H.264 banding) — solid fill plus one soft radial glow.
- No drop shadows, no rounded-corner excess (8 px max), no glassmorphism.
- No colouring the line crop — it is grayscale source data and must stay so.
- No invented numbers: every figure in the film is read from `assets/meta.json`.
- No emoji, no arrows-as-decoration, no stock-photo iconography.
