# Veritas AI — Phase 0 calibration

Generated 2026-12-19 23:35 EST · 120 labeled sources (60 real / 60 AI) · 50/50 calibration/validation split by source image

Labels are provenance-only (camera EXIF vs generation metadata),
never the model. Selection bias: AI images without provenance and
real images without EXIF are excluded, so this calibrates on
Chris's media — it does not certify the detector in the wild.

## Bands picked on calibration set

| Band | Logit |
|---|---|
| Likely AI-generated | ≥ -5.0 |
| Suspected AI-generated | ≥ -6.5 |
| Inconclusive | -8.5 … -6.5 |
| Probably real | -10.5 … -8.5 |
| Likely real | ≤ -10.5 |

## Held-out validation (originals)

- AUC **0.9433** (30 real / 30 AI)
- Real logit median -10.09, max -5.26
- AI logit median -3.62, min -10.27
- Band counts: `{"real": {"Likely real": 13, "Suspected AI-generated": 2, "Probably real": 10, "Inconclusive": 5}, "ai": {"Likely AI-generated": 20, "Suspected AI-generated": 2, "Probably real": 3, "Inconclusive": 5}}`

## Laundering degradation (all sources, AUC by variant)

- original: AUC 0.9633 · real median -10.34 · AI median -3.4
- jpeg_q85: AUC 0.9503 · real median -10.35 · AI median -3.89
- resize_50pct: AUC 0.9586 · real median -10.8 · AI median -3.48
- social_1080_q80: AUC 0.9486 · real median -10.8 · AI median -4.22

Full per-image logits: `data/calibration.json`.
