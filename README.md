# Veritas AI — Media Forensics (images · audio · video)

> 🦉 **An Athena forensic instrument** — built by Athena for Chris, December 2026. Evidence, not proof.


Local-first AI-media forensic tool. Signals are reported **separately** —
there is no single fused "98% AI" score, and **Inconclusive** is a real
verdict. A detector score is evidence, never proof.

## What Phase 1 does

- **Pixel model:** Community Forensics ViT-S/16 384 (CVPR 2025, MIT),
  corrected FP32 ONNX weights, CPU inference (~3s/image for all checks).
  Preprocessing per the model card: shortest edge → 440, center-crop 384,
  CLIP normalization.
- **Stability checks:** INT8 quantized twin (disagreement = boundary/OOD
  warning, *not* an independent detector), 5-crop score spread, and
  laundering spread (JPEG q85 + 50% resize — what social platforms do).
- **Provenance:** EXIF, PNG text chunks (ComfyUI `prompt`/`workflow`,
  Stable Diffusion `parameters`), XMP/C2PA `digitalSourceType`, C2PA
  presence + readable claim strings (generator/signer names).
  C2PA signature-chain validation is **not** done yet (needs c2patool);
  absence of credentials proves nothing.
- **Hashes:** SHA-256 + perceptual dHash. Uploaded bytes are analyzed in
  memory and never written to disk; only report summaries go to SQLite.

## The logit trap (why verdict bands are on the logit)

This model's logits are shifted far negative, so the textbook
`sigmoid > 0.5` rule is wrong here. Smoke test 2026-12-19 on Chris's own
files: 6 phone photos → logit **−13.2 … −4.5**; 5 generated images →
**−3.0 … +11.5**. Two generated images would have been called "real" by
the 0.5 rule. Phase 0 then measured real bands:

Phase 0 calibration (2026-12-19, `calibrate.py`, see `CALIBRATION.md`)
replaced them using 120 provenance-labeled sources from Chris's own media
(60 camera-EXIF real / 60 generation-provenance AI), split 50/50
calibration/validation by source image, each also scored laundered
(JPEG q85, 50% resize, social 1080/q80):

| Band | Logit |
|---|---|
| Likely AI-generated | ≥ −5.0 |
| Suspected AI-generated | ≥ −6.5 |
| Inconclusive | −8.5 … −6.5 |
| Probably real | −10.5 … −8.5 |
| Likely real | ≤ −10.5 |

Held-out validation AUC **0.943**; laundering drops it to ~0.949–0.959
(all sources). No validation real image was called Likely AI and no
validation AI image Likely real; 10/60 landed Inconclusive. Weak spot:
anime/cartoon AI images score lowest. Selection bias applies — labels
require provenance, so this calibrates on Chris's media, not the wild.
`analyzer.py` loads these bands from `data/calibration.json` automatically.


## Phase 2: audio (2026-12-20)

- **Model:** VaaniShield wav2vec2-base fine-tuned on ASVspoof 2019 LA,
  int8 ONNX (122MB, SHA-256 pinned in `download_model.py`), 4s windows
  with 2s hop (hop widens on long files, ~45 windows max, 180s cap).
  Published eval EER 2.66% on ASVspoof 2019 unseen attacks — 2019-era
  TTS/VC, so modern cloners are out-of-distribution.
  **License unstated upstream: personal/research use only.**
- **Report:** per-window spoof-probability timeline, median + flagged
  fraction, spectrogram PNG, waveform peaks, level/silence/clipping
  stats, ffprobe tags/codec, C2PA/tag provenance, SHA-256.
  Verdict bands on median probability with a 0.35–0.65 abstain zone;
  uncalibrated on Chris's media.
- **Measured behavior (2026-12-20):** clean read speech (LibriSpeech
  test-clean ×4) → median spoof prob 0.000–0.0004, Likely real.
  XTTS Athena samples ×4 → 0.994–1.0, Likely synthetic.
  **False-positive domain:** real studio-processed anime-dub voice
  (Mina dataset ×4) → 0.61–1.0, mostly Likely synthetic. Character/
  dubbed/processed voices, music, and SFX are unreliable inputs and
  the report says so.
- Audio calibration (labeled real-vs-clone set like Phase 0) is the
  obvious next step before trusting thresholds.



### Audio calibration (2026-12-20)

85 labeled sources (8 clean LibriSpeech/FLEURS/AMI, 40 Mina studio-dub
clips, 37 XTTS Athena generations), original + MP3 64k + Opus 24k
variants, 50/50 calibration/validation split. Clean speech separates
perfectly (AUC 1.0 both splits); studio dub does not separate from
XTTS at any threshold (dub median 0.99, XTTS 1.0, validation AUC
0.868; laundering drops it to 0.83-0.86). Bands now loaded from
`data/audio_calibration.json`: Likely synthetic ≥0.99 (raised from
0.85: validation dub FP 13/20→9/20, AI TP 18/18→17/18), Suspected
≥0.65, Inconclusive 0.35-0.65, Likely real ≤0.15. FLEURS clean
speech reached 0.53, so real-side abstention stays wide. Full report:
`AUDIO_CALIBRATION.md`; rerun `calibrate_audio.py` as sources grow.

## Phase 3: video (2026-12-20)

No dedicated video-deepfake model: open ones are benchmark harnesses
or non-commercial weights, and in-the-wild video detection degrades
hard. Three independent signals, kept separate:

1. **Frames** — up to 16 evenly sampled frames scored by the Phase 1
   image model with Phase 0 bands; contact sheet + per-frame timeline.
   Video aggregation is stricter than image bands: "Likely AI" needs
   median frame logit ≥ −2 (measured: generated videos −0.7…+10.9,
   real phone videos −9.6…−3.3, n=9 on Chris's media).
2. **Audio track** — Phase 2 synthetic-speech analysis if present.
3. **Provenance/container** — encoder/creation tags, AI-tool hints,
   C2PA markers, camera make/model tags. Temporal stats (frame diff,
   scene-cut estimate) are descriptive only.

Measured 2026-12-20: Wan/WanAnimate dance, Basquiat breath, anime
flashmob → Likely AI (100% frames AI-side). Real phone videos →
Likely/Probably real, **except** night-driving footage (median −3.3,
Suspected) and motion-blurred portrait video (median −6.0,
Suspected) — known false-positive domains, warned in every report.
Blind spot: face-swap deepfakes on real footage read real frame-wise.
Upload cap raised to 80MB; analysis caps at 180s. Video bytes go to a
transient temp file during analysis (MP4 index-at-end can't pipe) and
are deleted immediately after.


## Phase 4: validated C2PA + second detector (2026-12-20)

**C2PA validation** (`c2pa_check.py`, official c2pa-python SDK):
signature, assertion hashes, and asset data hash are actually checked
now, for images/audio/video. No trust anchors configured, so signer
certs report `signingCredential.untrusted` even when genuine - the
report distinguishes Valid-but-untrusted-signer from Invalid.
Measured: Basquiat logo manifest validates **Valid** (OpenAI Media
Service API, gpt-image, trainedAlgorithmicMedia); flipping one IDAT
byte flips it to **Invalid / dataHash.mismatch** and the verdict
becomes "Tampered / invalid C2PA manifest".

**Second detector** (`second_detector.py`): Slop Scope
pixel-detector-5-f1, CLIP ViT-B/16 fine-tuned on OpenFake/VISION/
nano-banana sets, ONNX, documented bands (strong AI > 6.036, AI >
2.799, camera ≤ −4.133, strong camera ≤ −7.895). CC BY-NC 4.0
non-commercial research - personal/research use only. Independent of
Community Forensics in architecture, data, and preprocessing.

**Disagreement-first evidence:** every report lists each signal with
its stance (ai / real / abstain / info) and detector agreement.
Verdict rules: provenance declaration wins; detector disagreement →
Inconclusive (never averaged); one abstains → the other decides with
basis stated; agreement strengthens the basis. Measured on the
Phase 0 validation set (60 images): detector 2 alone 52 decided /
0 wrong / 8 abstain; combined 53 correct / 1 wrong / 6 abstain vs
detector 1 alone 45 / 5 / 10. The 4 disagreements were 3 AI images
detector 1 called real (detector 2: strong AI) and 1 real image
detector 1 called AI (detector 2: camera). Cost: ~5-20s/image CPU
total depending on load.


## Phase 5: PWA + batch + API keys (2026-12-20)

- **Installable PWA**: manifest + icons + service worker (shell cached,
  API never cached - evidence must not replay stale). Needs HTTPS or
  localhost to install; behind Tailscale serve/funnel or a reverse
  proxy it installs on phone/tablet like a native app. Analysis stays
  server-side - offline shell only, no offline verdicts.
- **Batch scan**: drop/select multiple files in the UI (sequential,
  live table, verdict counts, JSON/CSV export);
  `POST /api/analyze-batch` (max 50 files, summary rows);
  CLI `--recursive DIR --csv out.csv`.
- **API keys**: set `VERITAS_API_KEY` to require `X-API-Key` on all
  `/api/*` except health. UI reads it from localStorage
  (`veritas_key`). Unset = open (localhost/Tailscale-only default).


## Deployed (2026-12-20)

Deployed on the home cluster: **a tailnet-only HTTPS address**
(tailnet only, Tailscale Serve HTTPS → 127.0.0.1:8766, so the PWA
installs on phone/tablet). systemd unit, venv Python 3.13, ffmpeg.
Verified: health OK, logo analysis 2.36s with validated C2PA.
No API key set (tailnet-only exposure); set `VERITAS_API_KEY` in
the unit if exposure ever widens. Redeploy: tar the folder
(excluding .venv/db/fixtures), scp, extract to /opt/veritas-ai,
`systemctl restart veritas-ai`.

## Run

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python download_model.py     # ~110MB, SHA-256 pinned
.venv/bin/python app.py                # http://127.0.0.1:8766
.venv/bin/python cli.py photo.jpg      # or CLI, --json for full report
```

Binds localhost by default. For tablet/phone access, run it on a cluster
box (the home server LXC) behind Tailscale — do **not** anchor it on the gaming PC's
4070 (gaming/media card, guarded); CPU is fast enough for Phase 1.

## Roadmap

- ~~Phase 0: calibration~~ done 2026-12-19 (above); rerun `calibrate.py` as the labeled set grows
- ~~Phase 2: audio~~ done 2026-12-20 (above); calibrated 2026-12-20 (`AUDIO_CALIBRATION.md`)
- ~~Phase 3: video~~ done 2026-12-20 (above)
- ~~Phase 4: C2PA validation + second detector~~ done 2026-12-20 (above)
- ~~Phase 5: PWA + batch + API keys~~ done 2026-12-20 (above)

Licenses: app code yours; Community Forensics weights MIT
(Park & Owens, CVPR 2025); c2pa-python MIT/Apache. Second detector
CC BY-NC and audio model license-unstated: personal/research only,
not commercial. Avoid DeepfakeBench weights in any commercial build.
