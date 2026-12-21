"""Second independent image detector: Slop Scope pixel-detector-5-f1.

CLIP ViT-B/16 fine-tuned end-to-end (OpenFake + VISION phone photos +
nano-banana/Rapidata sets), single logit, ONNX. Independent of
Community Forensics in architecture, training data, and preprocessing -
which is the point: disagreement between the two is evidence.

License: CC BY-NC 4.0 (non-commercial research), carried from OpenFake.
Personal/research use only, same constraint as the Phase 2 audio model.

Preprocessing and decision bands are exactly as documented on the model
card (GPTchatly/slope-scope): the view pipeline is brittle to resizer
changes, so it is reproduced verbatim. Bands: strong AI > 6.036,
AI > 2.799, camera <= -4.133, strong camera <= -7.895, else no band.
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "pixel-detector-5-f1.onnx")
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


def _view(img: Image.Image):
    """Training view pipeline from the model card, verbatim."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P"
                                      and "transparency" in img.info):
        rgba = img.convert("RGBA")
        img = Image.alpha_composite(
            Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
    img = img.convert("RGB")
    w, h = img.size
    if min(w, h) < 256:
        return None
    s = 320 / max(w, h) if max(w, h) > 320 else 1.0
    W, H = max(1, round(w * s)), max(1, round(h * s))
    W2, H2 = (W, H // 16 * 16) if W >= H else (W // 16 * 16, H)
    if min(W2, H2) < 16:
        return None
    if (W, H) != img.size:
        img = img.resize((W, H), Image.LANCZOS)
    left, top = (W - W2) // 2, (H - H2) // 2
    img = img.crop((left, top, left + W2, top + H2))
    s = 224 / min(W2, H2)
    W3, H3 = max(224, round(W2 * s)), max(224, round(H2 * s))
    img = img.resize((W3, H3), Image.BICUBIC)
    left, top = (W3 - 224) // 2, (H3 - 224) // 2
    return np.asarray(img.crop((left, top, left + 224, top + 224)),
                      dtype=np.uint8)


def band_for(logit: float) -> str:
    if logit > 6.036:
        return "strong AI"
    if logit > 2.799:
        return "AI"
    if logit <= -7.895:
        return "strong camera"
    if logit <= -4.133:
        return "camera"
    return "no band"


def score_image(img: Image.Image) -> dict | None:
    if not os.path.exists(MODEL):
        return None
    v = _view(img)
    if v is None:
        return {"logit": None, "band": "no score (<256px)"}
    x = v.astype(np.float32).transpose(2, 0, 1)[None]
    logit = float(_get_session().run(["logit"], {"view": x})[0][0])
    return {"logit": round(logit, 4), "band": band_for(logit),
            "model": "Slop Scope pixel-detector-5-f1 (CLIP ViT-B/16, "
                     "CC BY-NC research)"}
