#!/usr/bin/env python3
"""Lightweight HTTP server for the offline review tool.

Serves the review bundle and handles /save so review_decisions.json
is written to disk. No GPU required.

Usage:
    python labeling_server/review_server_cpu.py --run <review_bundle_dir> [--port 8000]

Then open http://localhost:8000 in a browser.
"""
import argparse
import json
import mimetypes
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

BUNDLE = None  # set in main()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(fmt % args)

    def do_GET(self):
        path = self.path.lstrip("/") or "index.html"
        f = BUNDLE / path
        if not f.exists() or not f.is_file():
            self.send_error(404, str(path))
            return
        mime, _ = mimetypes.guess_type(str(f))
        data = f.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)

        if self.path == "/save":
            try:
                payload = json.loads(body)
                out = BUNDLE.parent / "review_decisions.json"
                out.write_text(json.dumps(payload, indent=2))
                self._json({"ok": True, "path": str(out)})
            except Exception as e:
                self._json({"ok": False, "error": str(e)})

        elif self.path == "/track":
            # SAM tracking not available (no GPU)
            self._json({"error": "SAM tracking unavailable (CPU-only server)"})

        else:
            self.send_error(404, self.path)

    def _json(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    global BUNDLE
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="Review bundle dir (contains review/index.html).")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    run = Path(args.run).resolve()
    BUNDLE = run / "review"
    if not (BUNDLE / "index.html").exists():
        raise SystemExit(f"index.html not found in {BUNDLE}\nRun build_mcity_review.py first.")

    print(f"Serving {BUNDLE}")
    print(f"Open http://localhost:{args.port} in your browser")
    print(f"Decisions will be saved to {run / 'review_decisions.json'}")
    HTTPServer(("", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
