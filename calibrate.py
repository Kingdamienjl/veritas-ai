"""Phase 0 calibration harness.

Labels come from provenance ONLY, never from the model being calibrated:
  real = camera EXIF (Make+Model) and no AI provenance markers
  ai   = ComfyUI prompt/workflow, SD parameters, or C2PA/XMP
         trainedAlgorithmicMedia, and no camera EXIF
Anything ambiguous is excluded. That creates selection bias (AI images
without provenance and real images without EXIF are missing), which the
report states plainly - this calibrates on Chris's media, it does not
certify the detector for the wild.

Each source image is scored as: original, JPEG q85, 50% resize, and a
'social' variant (max width 1080, JPEG q80). Sources are split 50/50
into calibration / validation; variants stay with their source so the
validation set is genuinely held out. Bands are picked on calibration,
then measured untouched on validation.

Usage: .venv/bin/python calibrate.py [--cap 80] [--seed 42]
Writes data/calibration.json and CALIBRATION.md
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import os
import random
import re
import statistics
import time

from PIL import Image, ExifTags

from analyzer import MODEL_FP32, _session, score_batch

ROOTS = [
    os.path.expanduser("~/workspace/user/files"),
    os.path.expanduser("~/workspace/user/media_library"),
    os.path.expanduser("~/workspace/imagine_media"),
]
EXTS = (".jpg", ".jpeg", ".png", ".webp")


def label_of(path: str) -> str | None:
    try:
        if os.path.getsize(path) < 20_000:
            return None
        with open(path, "rb") as f:
            head = f.read(2_000_000)
        img = Image.open(path)
        info = {str(k).lower() for k in (img.info or {})}
        exif = {ExifTags.TAGS.get(k, k): str(v)
                for k, v in img.getexif().items()}
        if min(img.size) < 256:
            return None
    except Exception:
        return None
    is_ai = bool(info & {"prompt", "workflow", "parameters"}) or bool(
        re.search(rb"trainedAlgorithmicMedia|"
                  rb"compositeWithTrainedAlgorithmicMedia", head))
    is_real = bool(exif.get("Make") and exif.get("Model"))
    if is_ai and not is_real:
        return "ai"
    if is_real and not is_ai:
        return "real"
    return None


def collect(cap: int, seed: int) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {"real": [], "ai": []}
    seen: set[str] = set()
    for root in ROOTS:
        for path in sorted(glob.glob(root + "/**/*", recursive=True)):
            if not path.lower().endswith(EXTS) or not os.path.isfile(path):
                continue
            lab = label_of(path)
            if not lab:
                continue
            digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            found[lab].append(path)
    rng = random.Random(seed)
    for lab in found:
        rng.shuffle(found[lab])
        found[lab] = found[lab][:cap]
    return found


def variants(img: Image.Image) -> dict[str, Image.Image]:
    rgb = img.convert("RGB")
    out = {"original": rgb}
    buf = io.BytesIO(); rgb.save(buf, "JPEG", quality=85)
    out["jpeg_q85"] = Image.open(io.BytesIO(buf.getvalue()))
    out["resize_50pct"] = rgb.resize(
        (max(64, rgb.width // 2), max(64, rgb.height // 2)), Image.BICUBIC)
    social = rgb
    if rgb.width > 1080:
        social = rgb.resize((1080, int(rgb.height * 1080 / rgb.width)),
                            Image.BICUBIC)
    buf = io.BytesIO(); social.save(buf, "JPEG", quality=80)
    out["social_1080_q80"] = Image.open(io.BytesIO(buf.getvalue()))
    return out


def auc(real: list[float], ai: list[float]) -> float:
    wins = ties = 0
    for a in ai:
        for r in real:
            if a > r:
                wins += 1
            elif a == r:
                ties += 1
    return (wins + 0.5 * ties) / (len(real) * len(ai))


def rates(real, ai, t):
    fpr = sum(1 for r in real if r >= t) / len(real)
    tpr = sum(1 for a in ai if a >= t) / len(ai)
    return fpr, tpr


def pick_bands(real, ai):
    """Forensic band rule on a 0.5-logit grid, calibration logits only.

    v1 maximized Youden's J and produced a 0.5-wide inconclusive band -
    far too confident for a forensic tool (validation: 3/30 real called
    suspected-or-worse, 3/30 AI called likely real). v2 trades coverage
    for accuracy:
      likely_ai  : smallest grid threshold with ZERO calibration FPs
      suspected  : smallest grid threshold with FPR <= 5%
      inconclusive_low : 0.5 below the lowest calibration AI logit
                   (rounded down to grid) - everything above it that
                   isn't suspected is abstained on
      likely_real: calibration real median, rounded to grid
    """
    import math
    grid = [x / 2 for x in range(-40, 41)]
    likely_ai = next(t for t in grid if rates(real, ai, t)[0] == 0)
    suspected = next(t for t in grid if rates(real, ai, t)[0] <= 0.05)
    inc_low = math.floor(min(ai) * 2) / 2 - 0.5
    likely_real = round(statistics.median(real) * 2) / 2
    suspected = min(suspected, likely_ai - 0.5)
    inc_low = min(inc_low, suspected - 0.5)
    likely_real = min(likely_real, inc_low - 0.5)
    return {"likely_ai": likely_ai, "suspected": suspected,
            "inconclusive_low": inc_low, "likely_real": likely_real}


def band_of(logit, bands):
    if logit >= bands["likely_ai"]:
        return "Likely AI-generated"
    if logit >= bands["suspected"]:
        return "Suspected AI-generated"
    if logit > bands["inconclusive_low"]:
        return "Inconclusive"
    if logit > bands["likely_real"]:
        return "Probably real"
    return "Likely real"


def summarize(rows, bands):
    out = {}
    for variant in ("original", "jpeg_q85", "resize_50pct",
                    "social_1080_q80"):
        real = [r["logits"][variant] for r in rows if r["label"] == "real"]
        ai = [r["logits"][variant] for r in rows if r["label"] == "ai"]
        if not real or not ai:
            continue
        conf = {}
        for r in rows:
            b = band_of(r["logits"][variant], bands)
            conf.setdefault(r["label"], {}).setdefault(b, 0)
            conf[r["label"]][b] += 1
        out[variant] = {
            "n_real": len(real), "n_ai": len(ai),
            "auc": round(auc(real, ai), 4),
            "real_logit_median": round(statistics.median(real), 2),
            "ai_logit_median": round(statistics.median(ai), 2),
            "real_logit_max": round(max(real), 2),
            "ai_logit_min": round(min(ai), 2),
            "band_counts": conf,
        }
    return out


def write_report(result):
    rows, bands = result['rows'], result['bands']
    v = result["validation"]["original"]
    lines = [
        "# Veritas AI — Phase 0 calibration",
        "",
        f"Generated {result['generated']} · {len(rows)} labeled sources "
        f"({sum(1 for r in rows if r['label']=='real')} real / "
        f"{sum(1 for r in rows if r['label']=='ai')} AI) · "
        f"50/50 calibration/validation split by source image",
        "",
        "Labels are provenance-only (camera EXIF vs generation metadata),",
        "never the model. Selection bias: AI images without provenance and",
        "real images without EXIF are excluded, so this calibrates on",
        "Chris's media — it does not certify the detector in the wild.",
        "",
        "## Bands picked on calibration set",
        "",
        "| Band | Logit |", "|---|---|",
        f"| Likely AI-generated | ≥ {bands['likely_ai']} |",
        f"| Suspected AI-generated | ≥ {bands['suspected']} |",
        f"| Inconclusive | {bands['inconclusive_low']} … {bands['suspected']} |",
        f"| Probably real | {bands['likely_real']} … {bands['inconclusive_low']} |",
        f"| Likely real | ≤ {bands['likely_real']} |",
        "",
        "## Held-out validation (originals)",
        "",
        f"- AUC **{v['auc']}** ({v['n_real']} real / {v['n_ai']} AI)",
        f"- Real logit median {v['real_logit_median']}, max {v['real_logit_max']}",
        f"- AI logit median {v['ai_logit_median']}, min {v['ai_logit_min']}",
        f"- Band counts: `{json.dumps(v['band_counts'])}`",
        "",
        "## Laundering degradation (all sources, AUC by variant)",
        "",
    ]
    for variant, s in result["all"].items():
        lines.append(f"- {variant}: AUC {s['auc']} · real median "
                     f"{s['real_logit_median']} · AI median "
                     f"{s['ai_logit_median']}")
    lines += ["", "Full per-image logits: `data/calibration.json`."]
    with open("CALIBRATION.md", "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rebands", action="store_true",
                    help="recompute bands/summaries from existing "
                         "data/calibration.json rows, no rescoring")
    args = ap.parse_args()
    t0 = time.time()

    if args.rebands:
        prev = json.load(open("data/calibration.json"))
        rows = prev["rows"]
        calib = [r for r in rows if r["split"] == "calibration"]
        valid = [r for r in rows if r["split"] == "validation"]
        bands = pick_bands(
            [r["logits"]["original"] for r in calib
             if r["label"] == "real"],
            [r["logits"]["original"] for r in calib
             if r["label"] == "ai"])
        prev.update({"bands": bands,
                     "calibration": summarize(calib, bands),
                     "validation": summarize(valid, bands),
                     "all": summarize(rows, bands)})
        with open("data/calibration.json", "w") as f:
            json.dump(prev, f, indent=2)
        write_report(prev)
        v = prev["validation"]["original"]
        print(json.dumps({"bands": bands, "validation_original": v},
                         indent=2))
        return

    found = collect(args.cap, args.seed)
    print("labeled sources:", {k: len(v) for k, v in found.items()},
          flush=True)
    session = _session(MODEL_FP32)
    queue = []
    for lab, paths in found.items():
        for i, path in enumerate(paths):
            queue.append({"path": path, "label": lab,
                          "split": "calibration" if i % 2 == 0
                          else "validation", "logits": {}})
    rows = []
    for start in range(0, len(queue), 20):
        chunk = queue[start:start + 20]
        per_variant: dict[str, list] = {}
        kept = []
        for row in chunk:
            try:
                img = Image.open(row["path"]); img.load()
                vs = variants(img)
            except Exception as e:
                print("skip", row["path"], e); continue
            kept.append(row)
            for name, v in vs.items():
                per_variant.setdefault(name, []).append(v)
        for name, imgs in per_variant.items():
            for row, res in zip(kept, score_batch(session, imgs)):
                row["logits"][name] = res["logit"]
        rows.extend(kept)
        print(f"  {len(rows)}/{len(queue)} scored, "
              f"{time.time()-t0:.0f}s", flush=True)

    calib = [r for r in rows if r["split"] == "calibration"]
    valid = [r for r in rows if r["split"] == "validation"]
    bands = pick_bands(
        [r["logits"]["original"] for r in calib if r["label"] == "real"],
        [r["logits"]["original"] for r in calib if r["label"] == "ai"])
    result = {
        "generated": time.strftime("%Y-%m-%d %H:%M %Z"),
        "seed": args.seed, "cap_per_class": args.cap,
        "label_rule": "real=camera EXIF, ai=generation provenance; "
                      "ambiguous excluded (selection bias noted)",
        "n_sources": len(rows),
        "bands": bands,
        "calibration": summarize(calib, bands),
        "validation": summarize(valid, bands),
        "all": summarize(rows, bands),
        "rows": rows,
        "elapsed_s": round(time.time() - t0, 1),
    }
    os.makedirs("data", exist_ok=True)
    with open("data/calibration.json", "w") as f:
        json.dump(result, f, indent=2)

    write_report(result)
    print(json.dumps({"bands": bands, "validation_original": v,
                      "all_auc": {k: s["auc"] for k, s in
                                  result["all"].items()},
                      "elapsed_s": result["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()
