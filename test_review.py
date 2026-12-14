"""Local review API checks with in-memory images and no trained weights."""
import base64
from html.parser import HTMLParser
from http.client import HTTPConnection
from io import BytesIO
import json
import threading
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from predict import Predictor
from review import LIMIT, ReviewHandler, ReviewServer, STATIC, inspect_image


def picture(fmt="PNG"):
    stream = BytesIO()
    Image.new("RGB", (64, 48), "white").save(stream, fmt)
    return stream.getvalue()


class ReviewTests(unittest.TestCase):
    def test_image_formats(self):
        for fmt in ("PNG", "HEIF", "JPEG", "WEBP"):
            with self.subTest(fmt=fmt):
                inspect_image(picture(fmt))
        for data in (b"broken", picture("GIF")):
            with self.assertRaises(ValueError):
                inspect_image(data)

    def test_image_size(self):
        with patch("review.Image.open") as opened:
            image = opened.return_value.__enter__.return_value
            image.format, image.width, image.height = "PNG", 10000, 5001
            with self.assertRaises(ValueError):
                inspect_image(b"big")

    def test_scan_uses_override_and_returns_same_pixels(self):
        predictor = Predictor.__new__(Predictor)
        predictor.backend, predictor.fitted, predictor.rapid = "rapid", {}, Mock()
        with patch("prepare.ocr", return_value=[]) as ocr, patch("predict.predict", return_value=({}, 0.3)):
            result, preview, streams = predictor.scan(BytesIO(picture()), "2026-12-13")
        self.assertEqual(result["capture"], "2026-12-13")
        self.assertTrue(result["review_required"])
        self.assertEqual(streams, {"rapid": []})
        with Image.open(BytesIO(preview)) as photo:
            self.assertEqual(photo.format, "JPEG")
            self.assertFalse(photo.getexif())
            self.assertEqual(photo.tobytes(), ocr.call_args.args[0].tobytes())


class Markup(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.references = [], []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if tag == "use":
            self.references.append(attrs["href"][1:])


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ReviewServer(0, Mock())
        cls.addClassCleanup(cls.server.server_close)
        thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        thread.start()
        cls.addClassCleanup(cls.server.shutdown)

    def setUp(self):
        self.model = self.server.predictor = Mock()
        quiet = patch.object(ReviewHandler, "log_message")
        quiet.start()
        self.addCleanup(quiet.stop)

    def request(self, path="/scan", body=None, **headers):
        conn = HTTPConnection(*self.server.server_address, timeout=5)
        try:
            if body is not None:
                headers.setdefault("X-FlyerSnap", "scan")
            conn.request("GET" if body is None else "POST", path, body, headers)
            response = conn.getresponse()
            self.assertEqual(response.getheader("Cache-Control"), "no-store")
            return response.status, response.read()
        finally:
            conn.close()

    def test_page_and_assets(self):
        for url in STATIC:
            code, data = self.request(url)
            self.assertEqual(code, 200)
            self.assertTrue(data)
            if url == "/":
                page = Markup()
                page.feed(data.decode("utf8"))
                self.assertEqual(len(page.ids), len(set(page.ids)))
                self.assertNotIn("reset", page.ids)
                self.assertFalse(set(page.references) - set(page.ids))

    def test_only_local_review(self):
        self.assertEqual(self.request("/README.md")[0], 404)
        self.assertEqual(self.request("/", Host="other.test")[0], 403)
        self.assertEqual(self.request(body=b"x", Origin="https://other.test")[0], 403)
        self.assertEqual(self.request(body=b"x", **{"X-FlyerSnap": ""})[0], 403)
        self.assertEqual(self.request("/save", body=b"x")[0], 404)
        self.model.scan.assert_not_called()

    def test_bad_uploads(self):
        self.assertEqual(self.request(body=b"")[0], 413)
        self.assertEqual(self.request(body=b"x", **{"Content-Length": str(LIMIT+1)})[0], 413)
        self.assertEqual(self.request(body=b"bad image")[0], 400)
        self.assertEqual(self.request(body=picture(), **{"X-Capture-Date": "2026-02-29"})[0], 400)
        self.model.scan.assert_not_called()

    def test_prediction_and_evidence(self):
        raw = {"fields": {"date": "none"}, "status": "needs_selection", "review_required": True}
        line = dict(text="Room 114", conf=.9, x=.3, y=.4, w=.5, h=.05)
        preview = picture("JPEG")
        self.model.scan.return_value = raw, preview, {"rapid": [line, dict(line, conf=.1)], "tess": []}
        code, data = self.request(body=picture(), **{"X-Capture-Date": "2026-12-13"})
        self.assertEqual(code, 200)
        response = json.loads(data)
        self.assertEqual(response["prediction"], raw)
        self.assertEqual(response["lines"], {"rapid": [line], "tess": []})
        self.assertEqual(base64.b64decode(response["preview"]), preview)
        self.assertEqual(self.model.scan.call_args.args[1], "2026-12-13")

    def test_failure_message(self):
        self.model.scan.side_effect = RuntimeError("local model path")
        code, data = self.request(body=picture())
        self.assertEqual(code, 500)
        self.assertNotIn(b"local model path", data)
