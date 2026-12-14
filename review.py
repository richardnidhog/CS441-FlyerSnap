"""Run FlyerSnap's local review interface from the repository root."""
import argparse
import base64
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import threading
from urllib.parse import urlsplit
import webbrowser

from PIL import Image
from live_review import LivePredictor, OnlineError

ROOT = Path(__file__).resolve().parent
STATIC = {"/":"index.html", "/review.js":"review.js", "/review.css":"review.css",
          "/calendar.js":"calendar.js",
          "/sample.svg":"sample.svg", "/mark.svg":"mark.svg"}
MIME = {".html":"text/html", ".js":"text/javascript", ".css":"text/css", ".svg":"image/svg+xml"}
LIMIT = 20 * 1024 * 1024


def inspect_image(data):
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"PNG", "JPEG", "HEIF", "HEIC", "WEBP"}:
                raise ValueError()
            if image.width * image.height > 50_000_000:
                raise ValueError()
    except (OSError, Image.DecompressionBombError, ValueError, SyntaxError) as exc:
        raise ValueError("Choose a readable JPEG, PNG, HEIC or WebP image up to 50 megapixels.") from exc


def read_flyer(predictor, data, capture, use_vlm=False):
    inspect_image(data)
    try:
        if use_vlm:
            prediction, preview, streams = predictor.scan(BytesIO(data), use_vlm=True)
        else:
            prediction, preview, streams = predictor.scan(BytesIO(data), capture)
    except (OSError, ValueError, SyntaxError) as exc:
        raise ValueError("This image could not be read. Try another file or a fresh photo.") from exc
    return dict(prediction=prediction, preview=base64.b64encode(preview).decode("ascii"),
                lines={k: [box for box in boxes if box["conf"] >= .35 and box["text"].strip()]
                       for k, boxes in streams.items()})


class ReviewServer(ThreadingHTTPServer):
    def __init__(self, port, predictor):
        super().__init__(("127.0.0.1", port), ReviewHandler)
        self.predictor = predictor
        self.lock = threading.Lock()


class ReviewHandler(BaseHTTPRequestHandler):
    timeout = 30

    def respond(self, code, body, content_type="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode("utf8")
        self.send_response(code)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data: blob:; "
                         "style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; "
                         "base-uri 'none'; form-action 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def local(self):
        host = self.headers.get("Host")
        allowed = (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}")
        return host in allowed and self.headers.get("Origin", "http://" + host) == "http://" + host

    def do_GET(self):
        if not self.local():
            return self.respond(403, {"error":"Use the local FlyerSnap address."})
        name = STATIC.get(urlsplit(self.path).path)
        if not name:
            return self.respond(404, {"error":"Unknown page."})
        path = ROOT / "review_ui" / name
        self.respond(200, path.read_bytes(), MIME[path.suffix])

    def do_POST(self):
        if not self.local() or self.headers.get("X-FlyerSnap") != "scan":
            return self.respond(403, {"error":"Scan from the local FlyerSnap page."})
        if self.path != "/scan":
            return self.respond(404, {"error":"Unknown operation."})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            capture = self.headers.get("X-Capture-Date") or None
            if capture and date.fromisoformat(capture).isoformat() != capture:
                raise ValueError()
        except ValueError:
            return self.respond(400, {"error":"Check the image and capture date."})
        if not 0 < length <= LIMIT:
            return self.respond(413, {"error":"Choose a non-empty image of 20 MB or less."})
        data = self.rfile.read(length)
        if len(data) != length:
            return self.respond(400, {"error":"Incomplete image. Try again."})
        if not self.server.lock.acquire(timeout=25):
            return self.respond(503, {"error":"The scanner is still busy. Please retry in a moment."})
        try:
            use_vlm = self.headers.get("X-FlyerSnap-Mode") == "vlm"
            response = read_flyer(self.server.predictor, data, capture, use_vlm)
        except OnlineError:
            return self.respond(503, {"error":"Extraction failed. Check the server setup or try local OCR."})
        except ValueError as exc:
            return self.respond(400, {"error":str(exc)})
        except Exception:
            return self.respond(500, {"error":"Scanning failed. Check the model and English OCR setup."})
        finally:
            self.server.lock.release()
        self.respond(200, response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=4410)
    parser.add_argument("--run", type=Path, default=Path("runs/title01"))
    parser.add_argument("--open", action="store_true", help="Open the review page in the default browser")
    args = parser.parse_args()
    if not (args.run / "fusion.joblib").is_file():
        parser.error(f"Missing local model. Train with python stage4.py <new-directory> and use --run <new-directory>.")
    print("Loading FlyerSnap…", flush=True)
    predictor = LivePredictor(args.run)
    if "title_mode" not in predictor.fitted:
        parser.error("Choose a Stage 4 run with --run.")
    with ReviewServer(args.port, predictor) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"FlyerSnap is ready at {url}  Press Ctrl+C to stop.", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
