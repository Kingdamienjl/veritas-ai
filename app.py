"""Veritas AI server (Phases 1-5). Stdlib only (plus analyzer deps).

Run:  .venv/bin/python app.py [--host 0.0.0.0] [--port 8766]
Bind localhost by default; put it behind Tailscale / a reverse proxy
before exposing it anywhere. Uploaded image bytes are analyzed in memory
and never written to disk; only the report summary goes to SQLite.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sqlite3
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from analyzer import analyze
from audio_analyzer import analyze_audio
from video_analyzer import analyze_video

AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac")
VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(HERE, "data", "veritas.db")
MAX_BYTES = 80 * 1024 * 1024
# Optional API key: set VERITAS_API_KEY to require X-API-Key on /api/*
# (health stays open). Unset = open, for localhost/Tailscale-only use.
API_KEY = os.environ.get("VERITAS_API_KEY", "")
STATIC = {
    "/manifest.webmanifest": ("static/manifest.webmanifest",
                              "application/manifest+json"),
    "/sw.js": ("static/sw.js", "text/javascript"),
    "/icons/icon-192.png": ("static/icons/icon-192.png", "image/png"),
    "/icons/icon-512.png": ("static/icons/icon-512.png", "image/png"),
}


def db():
    os.makedirs(os.path.dirname(DB), exist_ok=True)
    conn = sqlite3.connect(DB)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS reports(
             id INTEGER PRIMARY KEY, ts REAL, filename TEXT, sha256 TEXT,
             dhash TEXT, width INT, height INT, logit REAL, score REAL,
             verdict TEXT, report_json TEXT)""")
    cols = [r[1] for r in conn.execute("PRAGMA table_info(reports)")]
    if "media_type" not in cols:
        conn.execute("ALTER TABLE reports ADD COLUMN media_type TEXT "
                     "DEFAULT 'image'")
    return conn


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quiet
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self):
        return (not API_KEY
                or self.headers.get("X-API-Key") == API_KEY)

    def do_GET(self):
        if self.path in STATIC:
            rel, ctype = STATIC[self.path]
            with open(os.path.join(HERE, rel), "rb") as f:
                return self._send(200, f.read(), ctype)
        if self.path.startswith("/api/") and self.path != "/api/health" \
                and not self._authorized():
            return self._send(401, {"error": "bad or missing X-API-Key"})
        if self.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "static", "index.html"), "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if self.path == "/api/bands":
            from analyzer import load_bands
            bands, source = load_bands()
            return self._send(200, {"bands": bands, "source": source})
        if self.path == "/api/health":
            from analyzer import MODEL_FP32
            return self._send(200, {
                "ok": True,
                "model_present": os.path.exists(MODEL_FP32),
                "phase": 5,
                "api_key_required": bool(API_KEY),
            })
        if self.path == "/api/history":
            conn = db()
            rows = conn.execute(
                "SELECT id,ts,filename,width,height,logit,score,verdict,media_type "
                "FROM reports ORDER BY id DESC LIMIT 50").fetchall()
            conn.close()
            keys = ["id", "ts", "filename", "width", "height",
                    "logit", "score", "verdict", "media_type"]
            return self._send(200, [dict(zip(keys, r)) for r in rows])
        return self._send(404, {"error": "not found"})

    def _analyze_and_store(self, data, fname):
        if fname.lower().endswith(VIDEO_EXTS):
            report = analyze_video(data, fname)
        elif fname.lower().endswith(AUDIO_EXTS):
            report = analyze_audio(data, fname)
        else:
            report = analyze(data, fname)
            report.setdefault("media_type", "image")
        conn = db()
        conn.execute(
            "INSERT INTO reports(ts,filename,sha256,dhash,width,height,"
            "logit,score,verdict,report_json,media_type) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (time.time(), report["filename"], report["sha256"],
             report.get("dhash"), report.get("width"), report.get("height"),
             report["model"].get("logit",
                                 report["model"].get("median_logit")),
             report["model"].get("score",
                                 report["model"].get("median_spoof_prob")),
             report["verdict"]["label"],
             json.dumps({k: v for k, v in report.items()
                         if k not in ("spectrogram_png_b64",
                                      "contact_sheet_jpg_b64")}),
             report.get("media_type", "image")))
        conn.commit()
        conn.close()
        return report

    def do_POST(self):
        if not self._authorized():
            return self._send(401, {"error": "bad or missing X-API-Key"})
        if self.path == "/api/analyze-batch":
            length = int(self.headers.get("Content-Length") or 0)
            try:
                payload = json.loads(self.rfile.read(length))
                files = payload["files"][:50]
            except Exception as e:
                return self._send(400, {"error": f"bad batch: {e}"})
            results = []
            for item in files:
                fname = item.get("filename", "upload")
                try:
                    data = base64.b64decode(item["data_b64"])
                    if len(data) > MAX_BYTES:
                        raise ValueError("file too large (80MB max)")
                    r = self._analyze_and_store(data, fname)
                    results.append({
                        "filename": fname,
                        "media_type": r.get("media_type", "image"),
                        "verdict": r["verdict"]["label"],
                        "basis": r["verdict"]["basis"],
                        "sha256": r["sha256"],
                        "detector_agreement":
                            (r.get("evidence") or {}).get(
                                "detector_agreement"),
                    })
                except Exception as e:
                    results.append({"filename": fname,
                                    "error": str(e)})
            return self._send(200, {"count": len(results),
                                    "results": results})
        if self.path != "/api/analyze":
            return self._send(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BYTES * 1.4:  # base64 overhead
            return self._send(413, {"error": "file too large (80MB max)"})
        try:
            payload = json.loads(self.rfile.read(length))
            data = base64.b64decode(payload["data_b64"])
            if len(data) > MAX_BYTES:
                return self._send(413, {"error": "file too large (80MB max)"})
            fname = payload.get("filename", "upload")
            report = self._analyze_and_store(data, fname)
        except Exception as e:
            return self._send(400, {"error": f"could not analyze: {e}"})
        return self._send(200, report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    args = ap.parse_args()
    print(f"Veritas AI on http://{args.host}:{args.port}")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
