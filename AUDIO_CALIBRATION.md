# Veritas AI — audio calibration

Generated 2026-12-20 20:23 EST in 397.6s. Sources: {'real_clean': 8, 'real_dub': 40, 'ai_xtts': 37}.

## Median spoof probability by class

- real_clean/calibration: n=4, median 0.0015, range 0.0..0.4701
- real_clean/validation: n=4, median 0.1474, range 0.0..0.5296
- real_dub/calibration: n=20, median 0.9935, range 0.4764..1.0
- real_dub/validation: n=20, median 0.9461, range 0.3096..1.0
- ai_xtts/calibration: n=19, median 1.0, range 0.5841..1.0
- ai_xtts/validation: n=18, median 1.0, range 0.8792..1.0

## AUC (AI vs real)

- ai_vs_real_clean/calibration: 1.0
- ai_vs_real_clean/validation: 1.0
- ai_vs_real_dub/calibration: 0.9053
- ai_vs_real_dub/validation: 0.8681
- ai_vs_real_dub/mp3_64k: 0.8597
- ai_vs_real_dub/opus_24k: 0.8264

## Bands

```json
{
 "likely_synthetic": 0.99,
 "suspected": 0.65,
 "inconclusive_low": 0.35,
 "likely_real": 0.15
}
```
Dub overlap breaks band ordering: False

## Band rationale

Likely threshold raised 0.85->0.99: validation dub FP 13/20 at 0.85 vs 9/20 at 0.99, AI TP 18/18 vs 17/18. No threshold separates studio dub from XTTS (dub median 0.99, AI 1.0; AUC 0.87 validation) - Likely synthetic is only defensible outside studio/dubbed speech. Likely-real 0.15 kept: no AI below 0.58, but FLEURS clean speech reached 0.53, so real-side abstention is wide by design.
