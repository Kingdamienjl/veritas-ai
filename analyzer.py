"""Veritas AI Phase 1: image forensics.

Signals, kept separate on purpose (no fake-precision fused score):
  1. Community Forensics ViT-S/16 384 (FP32 ONNX) - whole-image AI score
  2. Same model, INT8 quantized - stability check only, NOT an independent detector
  3. Crop spread (center + 4 corners) and laundering spread (JPEG q85, 50% resize)
  4. Provenance: EXIF, PNG text chunks, XMP DigitalSourceType, C2PA presence scan
  5. SHA-256 + perceptual dHash

The model score is a raw sigmoid of the logit. It is NOT a calibrated
probability. Verdict bands include an explicit inconclusive zone.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import time

import numpy as np
from PIL import Image, ExifTags, ImageFile

# tampered/truncated files must still reach C2PA validation
ImageFile.LOAD_TRUNCATED_IMAGES = True

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FP32 = os.path.join(HERE, "models", "model.onnx")
MODEL_INT8 = os.path.join(HERE, "models", "model_int8.onnx")

# CLIP normalization, per the corrected model card's ONNX example.
MEAN = np.array([0.4815, 0.4578, 0.4082], dtype=np.float32)
STD = np.array([0.2686, 0.2613, 0.2758], dtype=np.float32)

_sessions: dict[str, object] = {}


def _session(path: str):
    if path not in _sessions:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, (os.cpu_count() or 4) - 1)
        _sessions[path] = ort.InferenceSession(
            path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
    return _sessions[path]


def _preprocess(img: Image.Image, crop: str = "center") -> np.ndarray:
    """Shortest edge -> 440, crop 384x384, CLIP-normalize. Returns NCHW float32."""
    img = img.convert("RGB")
    w, h = img.size
    scale = 440 / min(w, h)
    img = img.resize((max(384, int(w * scale)), max(384, int(h * scale))),
                     Image.BICUBIC)
    W, H = img.size
    positions = {
        "center": ((W - 384) // 2, (H - 384) // 2),
        "top-left": (0, 0),
        "top-right": (W - 384, 0),
        "bottom-left": (0, H - 384),
        "bottom-right": (W - 384, H - 384),
    }
    left, top = positions[crop]
    img = img.crop((left, top, left + 384, top + 384))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return np.expand_dims(arr.transpose(2, 0, 1), 0).astype(np.float32)


def _score(session, img: Image.Image, crop: str = "center") -> dict:
    x = _preprocess(img, crop)
    name = session.get_inputs()[0].name
    logit = float(np.asarray(session.run(None, {name: x})[0]).ravel()[0])
    return {"logit": round(logit, 4),
            "score": round(1.0 / (1.0 + math.exp(-logit)), 4)}


def score_batch(session, imgs: list[Image.Image],
                crop: str = "center", batch: int = 16) -> list[dict]:
    """Score many images in batched forward passes (dynamic batch axis)."""
    name = session.get_inputs()[0].name
    out = []
    for i in range(0, len(imgs), batch):
        chunk = imgs[i:i + batch]
        x = np.concatenate([_preprocess(im, crop) for im in chunk], axis=0)
        logits = np.asarray(session.run(None, {name: x})[0]).ravel()
        for logit in logits:
            logit = float(logit)
            out.append({"logit": round(logit, 4),
                        "score": round(1.0 / (1.0 + math.exp(-logit)), 4)})
    return out


def _dhash(img: Image.Image) -> str:
    g = img.convert("L").resize((9, 8), Image.BICUBIC)
    px = np.asarray(g)
    bits = (px[:, 1:] > px[:, :-1]).ravel()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f"{val:016x}"


AI_SOFTWARE_HINTS = [
    "stable diffusion", "comfyui", "automatic1111", "midjourney", "dall-e",
    "dalle", "firefly", "imagen", "flux", "invokeai", "novelai", "leonardo",
    "ideogram", "gpt-image", "chatgpt", "gemini", "sora",
]


def _provenance(data: bytes, img: Image.Image) -> dict:
    findings: list[dict] = []
    exif_out: dict[str, str] = {}
    try:
        exif = img.getexif()
        for tag_id, value in exif.items():
            tag = ExifTags.TAGS.get(tag_id, str(tag_id))
            text = str(value)[:300]
            exif_out[tag] = text
    except Exception:
        pass

    text_chunks: dict[str, str] = {}
    for k, v in (img.info or {}).items():
        if isinstance(v, (str, bytes)):
            text = v.decode("utf-8", "replace") if isinstance(v, bytes) else v
            if text.strip():
                text_chunks[str(k)] = text[:2000]

    haystack = " ".join(
        list(exif_out.values()) + list(text_chunks.values())
    ).lower()

    # PNG generation parameters are strong provenance when present.
    if "prompt" in text_chunks or "workflow" in text_chunks:
        findings.append({
            "signal": "ComfyUI workflow/prompt embedded in PNG",
            "weight": "strong-ai",
            "detail": "PNG text chunks 'prompt'/'workflow' present - this file "
                      "came out of a ComfyUI graph (or was re-saved with one).",
        })
    if "parameters" in text_chunks:
        findings.append({
            "signal": "Stable Diffusion generation parameters embedded",
            "weight": "strong-ai",
            "detail": text_chunks["parameters"][:300],
        })
    for hint in AI_SOFTWARE_HINTS:
        if hint in haystack:
            findings.append({
                "signal": f"AI tool named in metadata: {hint}",
                "weight": "strong-ai",
                "detail": "Found in EXIF/text metadata.",
            })
            break

    # DigitalSourceType (IPTC) - in XMP or inside a C2PA actions assertion.
    xmp_match = re.search(
        rb"digitalSourceType.{0,160}?(trainedAlgorithmicMedia|"
        rb"compositeWithTrainedAlgorithmicMedia|algorithmicMedia|"
        rb"digitalCapture|compositeSynthetic)",
        data, re.IGNORECASE | re.DOTALL,
    )
    digital_source = xmp_match.group(1).decode() if xmp_match else None
    if digital_source:
        is_ai = "lgorithmic" in digital_source or "ynthetic" in digital_source
        findings.append({
            "signal": f"XMP DigitalSourceType: {digital_source}",
            "weight": "strong-ai" if is_ai else "declared-capture",
            "detail": "Self-declared in XMP; trustworthy only as far as the "
                      "signer/editor chain, but a real provenance signal.",
        })

    # C2PA presence scan. Presence != validated; absence != AI.
    c2pa_present = bool(
        re.search(rb"(urn:c2pa|c2pa\.manifest|jumbf|c2pa_assertions)", data[: 4_000_000])
        or b"\x00c2pa" in data[:4_000_000]
    )
    if c2pa_present:
        # Pull readable claim strings out of the (CBOR) manifest: generator
        # name, software agent, signer. Presence + a named AI generator is
        # strong provenance even before signature validation.
        strings = [s.decode() for s in
                   re.findall(rb"[\x20-\x7e]{5,}", data[:2_000_000])]
        joined = " | ".join(strings)
        agents = sorted({m for m in re.findall(
            r"(OpenAI[^|]{0,40}|gpt-image[^|]{0,20}|Adobe[^|]{0,40}|"
            r"Google[^|]{0,40}|Microsoft[^|]{0,40})", joined)})
        detail = ("A C2PA/JUMBF structure was found. Phase 1 detects "
                  "presence and reads claim strings; it does not yet "
                  "validate the signature chain (that needs c2patool).")
        if agents:
            detail += " Named in manifest: " + "; ".join(
                a.strip() for a in agents[:4])
        findings.append({
            "signal": "C2PA content credentials present (unvalidated)",
            "weight": "provenance-present",
            "detail": detail,
        })

    camera_bits = [exif_out.get(k) for k in ("Make", "Model", "DateTimeOriginal")
                   if exif_out.get(k)]
    if camera_bits:
        findings.append({
            "signal": "Camera EXIF present",
            "weight": "weak-real",
            "detail": " / ".join(camera_bits) +
                      " (EXIF is editable - weak evidence either way).",
        })

    return {
        "exif": exif_out,
        "text_chunks": {k: v[:500] for k, v in text_chunks.items()},
        "digital_source_type": digital_source,
        "c2pa_present": c2pa_present,
        "findings": findings,
    }


def verdict_for(logit: float, provenance: dict) -> dict:
    """Bands are on the raw logit, not sigmoid(logit).

    Why: this model's logits are shifted far negative. In a smoke test on
    Chris's own files (6 phone photos, 5 generated images, 2026-12-19),
    real photos landed at logit -13.2..-4.5 while generated images landed
    at -3.0..+11.5 - so the textbook sigmoid>0.5 rule (logit>0) would have
    called two generated images 'real' with apparent confidence. These
    bands are PROVISIONAL and uncalibrated; Phase 0 replaces them with
    thresholds measured on a labeled local set.
    """
    strong_ai = any(f["weight"] == "strong-ai"
                    for f in provenance["findings"])
    if strong_ai:
        return {"label": "AI-generated (declared provenance)",
                "basis": "Embedded generation metadata / C2PA declaration, "
                         "independent of the pixel model. See "
                         "provenance.c2pa_validation for signature state."}
    bands, source = load_bands()
    if logit >= bands["likely_ai"]:
        return {"label": "Likely AI-generated",
                "basis": f"Logit {logit} ≥ {bands['likely_ai']} ({source}). "
                         "Not proof."}
    if logit >= bands["suspected"]:
        return {"label": "Suspected AI-generated",
                "basis": f"Logit {logit} ≥ {bands['suspected']} ({source}). "
                         "Not proof."}
    if logit > bands["inconclusive_low"]:
        return {"label": "Inconclusive",
                "basis": f"Logit {logit} inside the abstain band "
                         f"({bands['inconclusive_low']}…{bands['suspected']}, "
                         f"{source}) - generated artwork and logos land "
                         "here, and so can real images. This tool will not "
                         "call it either way."}
    if logit > bands["likely_real"]:
        return {"label": "Probably real",
                "basis": f"Logit {logit} below the inconclusive band "
                         f"({source}). Not proof."}
    return {"label": "Likely real",
            "basis": f"Logit {logit} ≤ {bands['likely_real']} ({source}). "
                     "Not proof - edited or partially manipulated media "
                     "can score here."}


_PROVISIONAL_BANDS = {"likely_ai": 2.0, "suspected": 0.0,
                      "inconclusive_low": -4.0, "likely_real": -7.0}
_bands_cache = None


def load_bands():
    """Phase 0 bands from data/calibration.json if present, else provisional."""
    global _bands_cache
    if _bands_cache is None:
        path = os.path.join(HERE, "data", "calibration.json")
        try:
            with open(path) as f:
                cal = json.load(f)
            _bands_cache = (cal["bands"],
                            f"Phase 0 calibration, {cal['n_sources']} "
                            f"labeled sources, {cal['generated']}")
        except Exception:
            _bands_cache = (_PROVISIONAL_BANDS,
                            "provisional uncalibrated bands")
    return _bands_cache


def _cf_side(logit):
    bands, _ = load_bands()
    if logit >= bands["suspected"]:
        return "ai"
    if logit <= bands["inconclusive_low"]:
        return "real"
    return "abstain"


def _sd_side(second):
    if not second or second.get("logit") is None:
        return "abstain"
    if second["band"] in ("AI", "strong AI"):
        return "ai"
    if "camera" in second["band"]:
        return "real"
    return "abstain"


def _evidence(logit, second, provenance):
    """Disagreement-first evidence list: every signal, its stance."""
    bands, source = load_bands()
    ev = [{
        "signal": "Community Forensics (detector 1)",
        "stance": _cf_side(logit),
        "detail": f"logit {logit} ({source})",
    }]
    if second:
        ev.append({
            "signal": "Slop Scope CLIP (detector 2, independent)",
            "stance": _sd_side(second),
            "detail": (f"logit {second['logit']}, band {second['band']}"
                       if second.get("logit") is not None
                       else second["band"]),
        })
    for f in provenance["findings"]:
        stance = ("ai" if f["weight"] == "strong-ai" else
                  "real" if f["weight"] == "weak-real" else "info")
        ev.append({"signal": f["signal"], "stance": stance,
                   "detail": f["detail"]})
    cf, sd = _cf_side(logit), _sd_side(second)
    if cf != "abstain" and sd != "abstain":
        agreement = "agree" if cf == sd else "DISAGREE"
    elif cf == "abstain" and sd == "abstain":
        agreement = "both abstain"
    else:
        agreement = "one abstains"
    return {"signals": ev, "detector_agreement": agreement}


def _synthesize(logit, second, provenance):
    """Verdict with disagreement handling (Phase 4).

    Measured on Phase 0 validation (60 images, 2026-12-20): detector 2
    alone decided 52/60 with 0 wrong; combined no-contradiction rule
    53 correct / 1 wrong / 6 abstain vs detector 1 alone 45/5/10.
    """
    base = verdict_for(logit, provenance)
    c2pa = provenance.get("c2pa_validation") or {}
    if c2pa.get("present") and c2pa.get("validation_state") == "Invalid":
        return {"label": "Tampered / invalid C2PA manifest",
                "basis": "A C2PA manifest is present but validation "
                         f"failed ({', '.join(c2pa.get('status_codes') or [])}). "
                         "The file was altered after signing or the "
                         "manifest was transplanted - provenance claims "
                         "in it cannot be trusted as-is."}
    if base["label"].startswith("AI-generated (declared"):
        return base
    cf, sd = _cf_side(logit), _sd_side(second)
    if cf != "abstain" and sd != "abstain" and cf != sd:
        return {"label": "Inconclusive (detectors disagree)",
                "basis": f"Detector 1 leans {cf} (logit {logit}), "
                         f"detector 2 leans {sd} "
                         f"(logit {second['logit']}, {second['band']}). "
                         "Disagreement is the finding - do not average "
                         "it away."}
    if cf == "abstain" and sd != "abstain":
        label = {"strong AI": "Likely AI-generated",
                 "AI": "Suspected AI-generated",
                 "camera": "Probably real",
                 "strong camera": "Likely real"}[second["band"]]
        return {"label": label,
                "basis": f"Detector 1 abstained (logit {logit} in "
                         f"inconclusive band); independent detector 2 "
                         f"says {second['band']} "
                         f"(logit {second['logit']}). Not proof."}
    if cf != "abstain" and sd == cf:
        base = dict(base)
        base["basis"] += (f" Independent detector 2 agrees "
                          f"({second['band']}, logit {second['logit']}).")
    return base


def analyze(data: bytes, filename: str = "upload") -> dict:
    t0 = time.time()
    img = Image.open(io.BytesIO(data))
    img.load()
    fmt, size, mode = img.format, img.size, img.mode

    fp32 = _session(MODEL_FP32)
    main = _score(fp32, img, "center")

    crops = {name: _score(fp32, img, name)["score"]
             for name in ("center", "top-left", "top-right",
                          "bottom-left", "bottom-right")}

    # Laundering stability: does the score survive what social platforms do?
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=85)
    jpeg_img = Image.open(io.BytesIO(buf.getvalue()))
    half = img.convert("RGB").resize(
        (max(64, size[0] // 2), max(64, size[1] // 2)), Image.BICUBIC)
    laundered = {
        "jpeg_q85": _score(fp32, jpeg_img)["score"],
        "resize_50pct": _score(fp32, half)["score"],
    }

    int8 = None
    if os.path.exists(MODEL_INT8):
        int8 = _score(_session(MODEL_INT8), img, "center")

    provenance = _provenance(data, img)
    # Phase 4: validated C2PA + independent second detector
    from c2pa_check import validate_c2pa
    c2pa = validate_c2pa(data, filename)
    provenance["c2pa_validation"] = c2pa
    if c2pa.get("present") and c2pa.get("validation_state") == "Invalid":
        provenance["findings"].append({
            "signal": "C2PA manifest present but INVALID "
                      f"({', '.join(c2pa.get('status_codes') or [])})",
            "weight": "tamper",
            "detail": "Manifest exists but signature/hash validation "
                      "failed - file was altered after signing or the "
                      "manifest was transplanted."})
    elif c2pa.get("present") and c2pa.get("declared_ai"):
        provenance["findings"].append({
            "signal": f"C2PA validated ({c2pa.get('validation_state')}): "
                      f"{c2pa.get('claim_generator')} declares "
                      "trainedAlgorithmicMedia",
            "weight": "strong-ai",
            "detail": f"Signer {c2pa.get('signer')} "
                      f"({c2pa.get('issuer')}), signed "
                      f"{c2pa.get('signed_at')}; signer trusted: "
                      f"{c2pa.get('signer_trusted')}."})
    try:
        from second_detector import score_image
        second = score_image(img)
    except Exception:
        second = None
    spread = round(max(crops.values()) - min(crops.values()), 4)
    launder_spread = round(
        max([main["score"], *laundered.values()])
        - min([main["score"], *laundered.values()]), 4)

    warnings = []
    if min(size) < 384:
        warnings.append(
            f"Image is {size[0]}x{size[1]} - below the model's 384px crop; "
            "it was upscaled, which weakens the signal.")
    if spread > 0.4:
        warnings.append(
            "Crop scores disagree widely - possible partial manipulation, "
            "or the subject sits outside the center crop.")
    if launder_spread > 0.4:
        warnings.append(
            "Score is unstable under JPEG/resize - treat the headline "
            "score as unreliable for this file.")
    if int8 and abs(int8["score"] - main["score"]) > 0.25:
        warnings.append(
            "FP32 vs INT8 disagree - input is near the decision boundary "
            "or out-of-distribution for this model.")

    return {
        "filename": filename,
        "format": fmt,
        "width": size[0],
        "height": size[1],
        "mode": mode,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "dhash": _dhash(img),
        "model": {
            "name": "Community Forensics ViT-S/16 384 (FP32 ONNX)",
            "score": main["score"],
            "logit": main["logit"],
            "note": "Raw sigmoid score, not a calibrated probability.",
        },
        "stability": {
            "int8_score": int8["score"] if int8 else None,
            "crop_scores": crops,
            "crop_spread": spread,
            "laundered_scores": laundered,
            "launder_spread": launder_spread,
        },
        "provenance": provenance,
        "second_detector": second,
        "evidence": _evidence(main["logit"], second, provenance),
        "verdict": _synthesize(main["logit"], second, provenance),
        "warnings": warnings,
        "elapsed_s": round(time.time() - t0, 2),
    }
