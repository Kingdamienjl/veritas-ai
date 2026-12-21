"""Veritas AI Phase 2: synthetic-speech forensics.

Primary signal: VaaniShield wav2vec2-base fine-tuned on ASVspoof 2019 LA
(int8 ONNX, 4s windows). Its published eval EER is 2.66% on ASVspoof 2019
unseen attacks - but those are 2019-era TTS/VC systems. Newer cloners
(XTTS, ElevenLabs-class) are out-of-distribution; Deepfake-Eval-2024
found open audio detectors dropping ~48% AUC in the wild. So: segment
timeline + abstain band + provenance, same as images. Score != proof.
Music / SFX / non-speech is out of scope for this model.

Note: the VaaniShield repo states no license. Personal/research use
only until that's clarified; do not ship commercially on it.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import subprocess
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "voice_auth_classifier.int8.onnx")
SR = 16000
WIN = 4 * SR          # 4s windows (model's best-EER window)
HOP = 2 * SR
MAX_SECONDS = 180

_session = None


def _get_session():
    global _session
    if _session is None:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, (os.cpu_count() or 4) - 1)
        _session = ort.InferenceSession(
            MODEL, sess_options=opts, providers=["CPUExecutionProvider"])
    return _session


def _probe(data: bytes) -> dict:
    try:
        p = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_format", "-show_streams", "-"],
            input=data, capture_output=True, timeout=30)
        return json.loads(p.stdout or b"{}")
    except Exception:
        return {}


def _decode(data: bytes) -> np.ndarray:
    p = subprocess.run(
        ["ffmpeg", "-v", "quiet", "-i", "-", "-t", str(MAX_SECONDS),
         "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        input=data, capture_output=True, timeout=120)
    if p.returncode != 0 or not p.stdout:
        raise ValueError("ffmpeg could not decode this audio")
    return np.frombuffer(p.stdout, dtype=np.float32).copy()


def _windows(x: np.ndarray):
    if len(x) <= WIN:
        yield 0.0, np.pad(x, (0, WIN - len(x)))
        return
    # cap ~45 windows: widen hop on long files
    hop = HOP
    while (len(x) - WIN) // hop > 44:
        hop += SR
    starts = list(range(0, len(x) - WIN + 1, hop))
    if starts[-1] != len(x) - WIN:
        starts.append(len(x) - WIN)
    for s in starts:
        yield s / SR, x[s:s + WIN]


def _spectrogram_png(x: np.ndarray) -> str:
    """Log-magnitude STFT rendered as a small PNG (base64)."""
    n_fft, hop = 512, 256
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    frames = 1 + (len(x) - n_fft) // hop
    # cap width ~480 columns by striding frames
    stride = max(1, frames // 480)
    idx = np.arange(0, frames, stride)
    win = np.hanning(n_fft).astype(np.float32)
    spec = np.empty((n_fft // 2 + 1, len(idx)), dtype=np.float32)
    for j, i in enumerate(idx):
        seg = x[i * hop:i * hop + n_fft] * win
        spec[:, j] = np.abs(np.fft.rfft(seg))
    db = 20 * np.log10(spec + 1e-6)
    db = np.clip((db - db.max() + 80) / 80, 0, 1)  # 80dB range
    img_arr = (db[::-1] * 255).astype(np.uint8)
    img = Image.fromarray(img_arr, "L").resize(
        (min(560, img_arr.shape[1] * 2), 180), Image.BILINEAR)
    # simple inferno-ish tint
    lut_r = np.clip(np.linspace(0, 255, 256) * 1.4, 0, 255).astype(np.uint8)
    lut_g = np.clip((np.linspace(0, 255, 256) - 90) * 1.6, 0, 255).astype(np.uint8)
    lut_b = np.clip((np.linspace(0, 255, 256) - 170) * 2.2, 0, 255).astype(np.uint8)
    a = np.asarray(img)
    rgb = np.stack([lut_r[a], lut_g[a], lut_b[a]], axis=-1)
    buf = io.BytesIO()
    Image.fromarray(rgb).convert("P", palette=Image.ADAPTIVE, colors=64).save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


_bands_cache = None


def load_audio_bands():
    """Calibrated bands from data/audio_calibration.json if present."""
    global _bands_cache
    if _bands_cache is None:
        path = os.path.join(HERE, "data", "audio_calibration.json")
        try:
            cal = json.load(open(path))
            _bands_cache = (cal["bands"],
                            f"audio calibration {cal['generated']}, "
                            f"{cal['counts']}")
        except Exception:
            _bands_cache = ({"likely_synthetic": 0.85, "suspected": 0.65,
                             "inconclusive_low": 0.35,
                             "likely_real": 0.15},
                            "uncalibrated provisional bands")
    return _bands_cache


AI_TAG_HINTS = ["elevenlabs", "xtts", "coqui", "suno", "udio", "murf",
                "play.ht", "resemble", "descript", "trainedalgorithmic"]


def analyze_audio(data: bytes, filename: str = "upload") -> dict:
    t0 = time.time()
    probe = _probe(data)
    fmt = probe.get("format", {})
    tags = {k.lower(): str(v) for k, v in (fmt.get("tags") or {}).items()}
    streams = [s for s in probe.get("streams", [])
               if s.get("codec_type") == "audio"]
    stream = streams[0] if streams else {}

    x = _decode(data)
    duration = len(x) / SR
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    rms = float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
    silence_ratio = float(np.mean(np.abs(x) < 0.003)) if len(x) else 1.0
    clipped = float(np.mean(np.abs(x) > 0.999)) if len(x) else 0.0

    session = _get_session()
    in_name = session.get_inputs()[0].name
    segments = []
    batch, metas = [], []
    for start, seg in _windows(x):
        seg_rms = float(np.sqrt(np.mean(seg ** 2)))
        batch.append(seg)
        metas.append((start, seg_rms))
    probs = []
    for i in range(0, len(batch), 8):
        chunk = np.stack(batch[i:i + 8]).astype(np.float32)
        logits = np.asarray(session.run(None, {in_name: chunk})[0])
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs.extend((e[:, 1] / e.sum(axis=1)).tolist())
    for (start, seg_rms), p in zip(metas, probs):
        segments.append({
            "start_s": round(start, 1),
            "end_s": round(min(duration, start + 4), 1),
            "spoof_prob": round(float(p), 4),
            "rms": round(seg_rms, 4),
            "near_silence": seg_rms < 0.003,
        })
    voiced = [s for s in segments if not s["near_silence"]] or segments
    vprobs = [s["spoof_prob"] for s in voiced]
    median_p = float(np.median(vprobs))
    frac_flagged = float(np.mean([p > 0.5 for p in vprobs]))

    findings = []
    tag_text = " ".join(tags.values()).lower()
    for hint in AI_TAG_HINTS:
        if hint in tag_text:
            findings.append({
                "signal": f"AI tool named in audio tags: {hint}",
                "weight": "strong-ai",
                "detail": f"Tags: {tags}"})
            break
    if re.search(rb"trainedAlgorithmicMedia|urn:c2pa", data[:4_000_000]):
        findings.append({
            "signal": "C2PA / trainedAlgorithmicMedia marker present",
            "weight": "strong-ai",
            "detail": "Declared synthetic-media provenance in file "
                      "(signature not validated in Phase 2)."})
    if tags.get("encoder"):
        findings.append({
            "signal": f"Encoder tag: {tags['encoder']}",
            "weight": "weak",
            "detail": "Re-encode history hint only; editors and platforms "
                      "rewrite this routinely."})

    warnings = []
    if duration < 2:
        warnings.append("Under 2 seconds - very little evidence; "
                        "1s windows run ~10% EER even in-domain.")
    if silence_ratio > 0.5:
        warnings.append("Mostly silence - verdict rests on few voiced "
                        "windows.")
    if clipped > 0.001:
        warnings.append("Clipping detected - distortion can skew scores.")
    if stream.get("sample_rate") and int(stream["sample_rate"]) < 16000:
        warnings.append(f"Source sample rate {stream['sample_rate']}Hz "
                        "is below the model's 16kHz - upsampled, "
                        "high-frequency evidence already gone.")
    warnings.append("Speech model: music, SFX, and non-speech audio are "
                    "out of scope and can score arbitrarily.")
    warnings.append("Known false-positive domain (calibrated "
                    "2026-12-20, 85 sources): studio dub median spoof "
                    "prob 0.99 vs XTTS clones 1.0 - no threshold "
                    "separates them (AUC 0.87). Likely synthetic is "
                    "only defensible outside studio/dubbed speech; "
                    "clean speech separated perfectly (AUC 1.0).")

    from c2pa_check import validate_c2pa
    c2pa = validate_c2pa(data, filename)
    if c2pa.get("present") and c2pa.get("declared_ai"):
        findings.append({
            "signal": f"C2PA validated ({c2pa.get('validation_state')}): "
                      f"{c2pa.get('claim_generator')} declares "
                      "trainedAlgorithmicMedia",
            "weight": "strong-ai",
            "detail": f"Signer {c2pa.get('signer')}, signer trusted: "
                      f"{c2pa.get('signer_trusted')}."})
    elif c2pa.get("present") and c2pa.get("validation_state") == "Invalid":
        findings.append({
            "signal": "C2PA manifest present but INVALID "
                      f"({', '.join(c2pa.get('status_codes') or [])})",
            "weight": "tamper",
            "detail": "Altered after signing or transplanted manifest."})
    strong = any(f["weight"] == "strong-ai" for f in findings)
    if strong:
        verdict = {"label": "AI-generated (declared provenance)",
                   "basis": "Embedded declaration, independent of the "
                            "speech model."}
    elif median_p >= load_audio_bands()[0]["likely_synthetic"] \
            and frac_flagged >= 0.6:
        verdict = {"label": "Likely synthetic speech",
                   "basis": f"Median window spoof prob {median_p:.2f}, "
                            f"{frac_flagged:.0%} of voiced windows > 0.5. "
                            "Not proof."}
    elif median_p >= load_audio_bands()[0]["suspected"]:
        verdict = {"label": "Suspected synthetic speech",
                   "basis": f"Median window spoof prob {median_p:.2f}. "
                            "Not proof."}
    elif median_p > load_audio_bands()[0]["inconclusive_low"]:
        verdict = {"label": "Inconclusive",
                   "basis": f"Median window spoof prob {median_p:.2f} "
                            "inside the abstain band."}
    elif median_p > load_audio_bands()[0]["likely_real"]:
        verdict = {"label": "Probably real speech",
                   "basis": f"Median window spoof prob {median_p:.2f}. "
                            "Not proof - modern cloners are "
                            "out-of-distribution for this model."}
    else:
        verdict = {"label": "Likely real speech",
                   "basis": f"Median window spoof prob {median_p:.2f}. "
                            "Not proof - modern cloners are "
                            "out-of-distribution for this model."}

    # waveform peaks for UI (200 buckets)
    buckets = 200
    if len(x):
        idx = np.linspace(0, len(x), buckets + 1).astype(int)
        peaks = [round(float(np.max(np.abs(x[idx[i]:idx[i + 1]]))), 3)
                 if idx[i + 1] > idx[i] else 0.0 for i in range(buckets)]
    else:
        peaks = [0.0] * buckets

    return {
        "media_type": "audio",
        "filename": filename,
        "format": fmt.get("format_name"),
        "codec": stream.get("codec_name"),
        "sample_rate": stream.get("sample_rate"),
        "channels": stream.get("channels"),
        "duration_s": round(duration, 2),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "tags": tags,
        "level": {"peak": round(peak, 4), "rms": round(rms, 4),
                  "silence_ratio": round(silence_ratio, 3),
                  "clipped_ratio": round(clipped, 4)},
        "model": {
            "name": "VaaniShield wav2vec2-base int8 (ASVspoof 2019 LA)",
            "median_spoof_prob": round(median_p, 4),
            "mean_spoof_prob": round(float(np.mean(vprobs)), 4),
            "frac_windows_flagged": round(frac_flagged, 3),
            "note": "2019-era attacks in-domain; modern cloners are OOD. "
                    "Bands: " + load_audio_bands()[1] + ".",
        },
        "segments": segments,
        "provenance": {"findings": findings, "c2pa_validation": c2pa},
        "verdict": verdict,
        "warnings": warnings,
        "waveform_peaks": peaks,
        "spectrogram_png_b64": _spectrogram_png(x),
        "elapsed_s": round(time.time() - t0, 2),
    }
