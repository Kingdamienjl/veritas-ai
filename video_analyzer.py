"""Veritas AI Phase 3: video forensics.

No dedicated video-deepfake model (the open ones are benchmark harnesses
or non-commercial weights, and Deepfake-Eval-2024 measured ~50% AUC
degradation in the wild). Instead, three independent signals, kept
separate in the report:

1. Frames: up to 16 evenly sampled frames scored by the Phase 1 image
   model with Phase 0 calibrated bands. Generated video is, frame by
   frame, generated imagery - this is the strongest available signal.
2. Audio track: Phase 2 synthetic-speech analysis, if a track exists.
3. Provenance/container: encoder/creation tags, AI-tool hints, C2PA
   markers, phone make/model tags.

Temporal stats (logit spread, frame-diff, scene cuts) are descriptive
evidence, not a verdict input - edited real video cuts too.
Face-swap deepfakes on real footage are the known blind spot: frames
are mostly real photography, so frame scores can read real.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image

from analyzer import MODEL_FP32, _session, load_bands, score_batch

MAX_FRAMES = 16
MAX_SECONDS = 180

AI_TAG_HINTS = ["runway", "pika", "sora", "veo", "kling", "hailuo",
                "luma", "dream machine", "comfyui", "wan2", "animatediff",
                "stable video", "svd", "gen-3", "gen-4", "trainedalgorithmic"]


def _probe(data: bytes) -> dict:
    try:
        p = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_format", "-show_streams", "-"],
            input=data, capture_output=True, timeout=30)
        return json.loads(p.stdout or b"{}")
    except Exception:
        return {}


def _extract_frames(path: str, duration: float, n: int):
    """Evenly sample n frames as PIL images via one ffmpeg pass.

    Takes a file path, not stdin: MP4s with the moov atom at the end
    are unseekable over a pipe and ffmpeg extracts nothing.
    """
    fps = n / max(duration, 0.1)
    p = subprocess.run(
        ["ffmpeg", "-v", "quiet", "-i", path, "-t", str(MAX_SECONDS),
         "-vf", f"fps={fps:.6f},scale='min(960,iw)':-2",
         "-f", "image2pipe", "-vcodec", "png", "-"],
        capture_output=True, timeout=180)
    frames = []
    # split concatenated PNGs by signature
    blob = p.stdout
    starts = [m.start() for m in re.finditer(rb"\x89PNG\r\n\x1a\n", blob)]
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else len(blob)
        try:
            img = Image.open(io.BytesIO(blob[s:e])).convert("RGB")
            img.load()
            frames.append(img)
        except Exception:
            continue
    return frames[:n]


def _band_label(logit: float, bands: dict) -> str:
    if logit >= bands["likely_ai"]:
        return "Likely AI"
    if logit >= bands["suspected"]:
        return "Suspected AI"
    if logit > bands["inconclusive_low"]:
        return "Inconclusive"
    if logit > bands["likely_real"]:
        return "Probably real"
    return "Likely real"


def _contact_sheet(frames) -> str:
    if not frames:
        return ""
    cols = 4
    rows = (len(frames) + cols - 1) // cols
    tw, th = 240, 150
    sheet = Image.new("RGB", (cols * tw, rows * th), (20, 20, 20))
    for i, f in enumerate(frames):
        t = f.copy()
        t.thumbnail((tw, th))
        sheet.paste(t, ((i % cols) * tw + (tw - t.width) // 2,
                        (i // cols) * th + (th - t.height) // 2))
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=72)
    return base64.b64encode(buf.getvalue()).decode()


def analyze_video(data: bytes, filename: str = "upload") -> dict:
    t0 = time.time()
    probe = _probe(data)
    fmt = probe.get("format", {})
    tags = {k.lower(): str(v) for k, v in (fmt.get("tags") or {}).items()}
    streams = probe.get("streams", [])
    vstream = next((s for s in streams if s.get("codec_type") == "video"),
                   {})
    astream = next((s for s in streams if s.get("codec_type") == "audio"),
                   None)
    duration = float(fmt.get("duration") or vstream.get("duration") or 0)
    if not vstream:
        raise ValueError("no video stream found")
    if duration <= 0:
        duration = 10.0

    n = MAX_FRAMES if duration >= 8 else max(4, int(duration * 2))
    # transient temp file (deleted immediately after): pipe input
    # cannot seek, and most MP4s keep their index at the end
    tmp = tempfile.NamedTemporaryFile(suffix=".media", delete=False)
    try:
        tmp.write(data)
        tmp.close()
        frames = _extract_frames(tmp.name, min(duration, MAX_SECONDS), n)
        audio_wav = None
        if astream:
            p = subprocess.run(
                ["ffmpeg", "-v", "quiet", "-i", tmp.name,
                 "-t", str(MAX_SECONDS), "-vn", "-ac", "1", "-ar", "16000",
                 "-f", "wav", "-"], capture_output=True, timeout=120)
            if p.returncode == 0 and p.stdout:
                audio_wav = p.stdout
    finally:
        os.unlink(tmp.name)
    if not frames:
        raise ValueError("ffmpeg could not extract frames")

    bands, band_source = load_bands()
    results = score_batch(_session(MODEL_FP32), frames)
    frame_rows = []
    for i, (img, res) in enumerate(zip(frames, results)):
        frame_rows.append({
            "index": i,
            "time_s": round(duration * (i + 0.5) / len(frames), 1),
            "logit": res["logit"],
            "band": _band_label(res["logit"], bands),
            "width": img.width, "height": img.height,
        })
    logits = np.array([r["logit"] for r in frame_rows])
    median_logit = float(np.median(logits))
    band_counts = {}
    for r in frame_rows:
        band_counts[r["band"]] = band_counts.get(r["band"], 0) + 1
    frac_ai = float(np.mean(logits >= bands["suspected"]))
    frac_real = float(np.mean(logits <= bands["inconclusive_low"]))

    # temporal descriptive stats on downscaled grayscale
    grays = [np.asarray(f.convert("L").resize((160, 90)), dtype=np.float32)
             for f in frames]
    diffs = [float(np.mean(np.abs(grays[i + 1] - grays[i])))
             for i in range(len(grays) - 1)]
    scene_cuts = sum(1 for d in diffs if d > 28)

    findings = []
    tag_text = " ".join(tags.values()).lower()
    for hint in AI_TAG_HINTS:
        if hint in tag_text:
            findings.append({
                "signal": f"AI video tool named in container tags: {hint}",
                "weight": "strong-ai", "detail": f"Tags: {tags}"})
            break
    if re.search(rb"trainedAlgorithmicMedia|urn:c2pa", data[:8_000_000]):
        findings.append({
            "signal": "C2PA / trainedAlgorithmicMedia marker present",
            "weight": "strong-ai",
            "detail": "Declared synthetic-media provenance "
                      "(signature not validated)."})
    make = tags.get("com.apple.quicktime.make") or tags.get("make")
    model = tags.get("com.apple.quicktime.model") or tags.get("model")
    if make or model:
        findings.append({
            "signal": f"Camera make/model tags: {make} {model}",
            "weight": "weak-real",
            "detail": "Consistent with phone capture; tags are editable "
                      "and platforms strip them."})
    if tags.get("creation_time"):
        findings.append({
            "signal": f"Container creation_time: {tags['creation_time']}",
            "weight": "weak",
            "detail": "Editable; useful only against a claimed date."})
    if tags.get("encoder"):
        findings.append({
            "signal": f"Encoder tag: {tags['encoder']}",
            "weight": "weak",
            "detail": "Re-encode hint only."})

    audio_summary = None
    if astream:
        try:
            from audio_analyzer import analyze_audio
            ar = analyze_audio(audio_wav or data, filename)
            audio_summary = {
                "verdict": ar["verdict"],
                "median_spoof_prob": ar["model"]["median_spoof_prob"],
                "frac_windows_flagged": ar["model"]["frac_windows_flagged"],
                "segments": ar["segments"],
                "note": "Speech model; music/SFX/processed voices "
                        "unreliable - see Phase 2 warnings.",
            }
        except Exception as e:
            audio_summary = {"error": str(e)}

    warnings = [
        "Frame scores judge the imagery, not the motion: face-swap "
        "deepfakes on real footage can read real.",
        "Known false-positive domains (measured 2026-12-20 on Chris's "
        "videos): night driving footage and motion-blurred portrait "
        "phone video scored AI-side; generated videos scored far "
        "higher (median logit -0.7..+10.9 vs real -9.6..-3.3).",
        "Animation/cartoon video is a weak domain for the image model "
        "(Phase 0) - expect inconclusive or false-real frames.",
    ]
    if duration > MAX_SECONDS:
        warnings.append(f"Only first {MAX_SECONDS}s analyzed.")
    if vstream.get("width") and int(vstream["width"]) < 480:
        warnings.append("Low resolution source - frame evidence is thin.")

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
    median_band = _band_label(median_logit, bands)
    # Video aggregation is stricter than the image bands: measured
    # 2026-12-20, real phone videos reached median logit -3.3 (night
    # driving) while generated videos sat at -0.7..+10.9. "Likely"
    # therefore requires median >= -2, well above the image band.
    if strong:
        verdict = {"label": "AI-generated (declared provenance)",
                   "basis": "Embedded declaration, independent of "
                            "frame scores."}
    elif median_logit >= -2 and frac_ai >= 0.6:
        verdict = {"label": "Likely AI-generated video",
                   "basis": f"Median frame logit {median_logit:.2f}, "
                            f"{frac_ai:.0%} of frames AI-side. "
                            "Not proof."}
    elif median_logit >= bands["suspected"] and frac_ai >= 0.5:
        verdict = {"label": "Suspected AI-generated video",
                   "basis": f"Median frame logit {median_logit:.2f} "
                            f"({median_band} band), {frac_ai:.0%} of "
                            "frames AI-side. Real night/motion-blurred "
                            "video also lands here. Not proof."}
    elif frac_real >= 0.6 and frac_ai <= 0.2:
        verdict = {"label": "Likely real video",
                   "basis": f"{frac_real:.0%} of sampled frames in "
                            f"real-side bands, median logit "
                            f"{median_logit:.2f}. Not proof - face-swap "
                            "on real footage can read this way."}
    elif median_logit <= bands["inconclusive_low"] and frac_real >= 0.5:
        verdict = {"label": "Probably real video",
                   "basis": f"Median frame logit {median_logit:.2f}, "
                            f"{frac_real:.0%} of frames real-side."}
    else:
        verdict = {"label": "Inconclusive",
                   "basis": f"Frames split (median logit "
                            f"{median_logit:.2f}, {median_band}); "
                            f"band counts {band_counts}."}

    return {
        "media_type": "video",
        "filename": filename,
        "format": fmt.get("format_name"),
        "codec": vstream.get("codec_name"),
        "width": vstream.get("width"), "height": vstream.get("height"),
        "fps": vstream.get("avg_frame_rate"),
        "duration_s": round(duration, 2),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "tags": tags,
        "model": {
            "name": "Community Forensics ViT-S/16 384 per frame "
                    "(Phase 0 calibrated bands)",
            "median_logit": round(median_logit, 4),
            "logit_min": round(float(logits.min()), 4),
            "logit_max": round(float(logits.max()), 4),
            "logit_iqr": round(float(np.percentile(logits, 75)
                                     - np.percentile(logits, 25)), 4),
            "frac_frames_ai_side": round(frac_ai, 3),
            "frac_frames_real_side": round(frac_real, 3),
            "band_counts": band_counts,
            "bands": bands, "band_source": band_source,
        },
        "frames": frame_rows,
        "contact_sheet_jpg_b64": _contact_sheet(frames),
        "temporal": {
            "mean_frame_diff": round(float(np.mean(diffs)), 2) if diffs else 0,
            "max_frame_diff": round(max(diffs), 2) if diffs else 0,
            "scene_cuts_estimate": scene_cuts,
            "note": "Descriptive only; edited real video cuts too.",
        },
        "audio": audio_summary,
        "provenance": {"findings": findings, "c2pa_validation": c2pa},
        "verdict": verdict,
        "warnings": warnings,
        "elapsed_s": round(time.time() - t0, 2),
    }
