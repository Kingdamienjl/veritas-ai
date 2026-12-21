"""CLI: .venv/bin/python cli.py file [more...] [--json]
       .venv/bin/python cli.py --recursive DIR [--csv out.csv] [--json]
Batch: directories are scanned recursively for media files; --csv
writes a summary (filename, media_type, verdict, agreement, sha256).
"""
import csv
import json
import os
import sys

from analyzer import analyze
from audio_analyzer import analyze_audio
from video_analyzer import analyze_video

AUDIO_EXTS = ('.wav', '.mp3', '.flac', '.ogg', '.opus', '.m4a', '.aac')
VIDEO_EXTS = ('.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v')
IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.webp', '.gif', '.bmp')
MEDIA_EXTS = IMAGE_EXTS + AUDIO_EXTS + VIDEO_EXTS


def analyze_path(p):
    data = open(p, "rb").read()
    name = os.path.basename(p)
    if p.lower().endswith(VIDEO_EXTS):
        return analyze_video(data, name)
    if p.lower().endswith(AUDIO_EXTS):
        return analyze_audio(data, name)
    r = analyze(data, name)
    r.setdefault("media_type", "image")
    return r


if __name__ == "__main__":
    args = sys.argv[1:]
    as_json = "--json" in args
    recursive = "--recursive" in args
    csv_out = None
    if "--csv" in args:
        csv_out = args[args.index("--csv") + 1]
        args = [a for a in args if a != "--csv" and a != csv_out]
    paths = [a for a in args if not a.startswith("--")]
    if not paths:
        sys.exit(__doc__)
    files = []
    for p in paths:
        if os.path.isdir(p):
            for root, _dirs, names in os.walk(p):
                for n in sorted(names):
                    if n.lower().endswith(MEDIA_EXTS):
                        files.append(os.path.join(root, n))
                if not recursive:
                    break
        else:
            files.append(p)
    rows = []
    for p in files:
        try:
            r = analyze_path(p)
        except Exception as e:
            print(f"{os.path.basename(p)}: ERROR {e}")
            rows.append({"filename": os.path.basename(p),
                         "media_type": "", "verdict": "ERROR",
                         "agreement": "", "sha256": "", "basis": str(e)})
            continue
        rows.append({
            "filename": r["filename"],
            "media_type": r.get("media_type", "image"),
            "verdict": r["verdict"]["label"],
            "agreement": (r.get("evidence") or {}).get(
                "detector_agreement", ""),
            "sha256": r["sha256"],
            "basis": r["verdict"]["basis"],
        })
        if as_json:
            print(json.dumps(r, indent=2))
        elif r.get("media_type") == "video":
            print(f"{r['filename']}: {r['verdict']['label']} "
                  f"(median frame logit {r['model']['median_logit']}, "
                  f"{r['model']['frac_frames_ai_side']:.0%} frames "
                  f"AI-side, {r['duration_s']}s video, {r['elapsed_s']}s)")
            if r.get("audio") and r["audio"].get("verdict"):
                print(f"  audio track: {r['audio']['verdict']['label']} "
                      f"(median spoof prob "
                      f"{r['audio']['median_spoof_prob']})")
        elif r.get("media_type") == "audio":
            print(f"{r['filename']}: {r['verdict']['label']} "
                  f"(median spoof prob {r['model']['median_spoof_prob']}, "
                  f"{r['duration_s']}s audio, {r['elapsed_s']}s)")
        else:
            print(f"{r['filename']}: {r['verdict']['label']} "
                  f"(logit {r['model']['logit']}, "
                  f"score {r['model']['score']}, {r['elapsed_s']}s)")
        if not as_json:
            for f in r["provenance"]["findings"]:
                print(f"  provenance: {f['signal']}")
            for w in r["warnings"]:
                print(f"  warning: {w}")
    if csv_out:
        with open(csv_out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())
                               if rows else ["filename"])
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {len(rows)} rows to {csv_out}")
    if len(rows) > 1:
        from collections import Counter
        print("batch:", dict(Counter(r["verdict"] for r in rows)))
