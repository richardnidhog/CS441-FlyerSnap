"""Predict one local image from a trusted run directory."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from PIL import Image
import joblib
import prepare
import tess
from extractor import predict


class Predictor:

    def __init__(self, folder):
        manifest = json.loads((folder/"manifest.json").read_text(encoding="utf8"))
        self.backend = manifest["winner"]
        model = folder/(self.backend+".joblib")
        if prepare.key(model) != manifest["models"][self.backend]["sha256"]:
            raise ValueError("Model checksum mismatch")
        self.fitted = joblib.load(model)
        if self.backend in ("rapid", "fusion"):
            from rapidocr_onnxruntime import RapidOCR
            self.rapid = RapidOCR(intra_op_num_threads=4, inter_op_num_threads=1)

    def scan(self, source, capture=None):
        im, date = prepare.decode(source)
        buf = BytesIO()
        im.save(buf, format="JPEG", quality=92, exif=b"")
        image = Image.open(buf).convert("RGB")
        pair = {}
        if self.backend in ("rapid", "fusion"):
            pair["rapid"] = prepare.ocr(image, self.rapid)
        if self.backend in ("tess", "fusion"):
            with tess.engine() as api:
                pair["tess"] = tess.ocr(image, api)
        result = interpret(self.backend, self.fitted, pair, capture or date)
        return result, buf.getvalue(), pair


def interpret(backend, fitted, pair, capture):
    scope = {}
    if backend=="fusion":
        from refine import refined_predict
        if "event_classifier" in fitted:
            from event_scope import classify
            fields, probability, scope = classify(fitted,pair,capture)
            if "title_mode" in fitted:
                from headings import extract
                fields = extract(fitted, pair, fields)
        elif "roles" in fitted:
            from venue import venue_predict
            fields, probability = venue_predict(fitted,pair,capture)
        else:
            fields, probability = refined_predict(fitted,pair,capture)
    else:
        fields, probability = predict(fitted,pair[backend],capture)
    return {"fields":fields,"event_probability":probability,"review_required":True,
            "capture":capture, **scope}


def run(path, folder, capture=None):
    return Predictor(folder).scan(path, capture)[0]


if __name__=="__main__":
    from live_review import LivePredictor
    parser = argparse.ArgumentParser()
    parser.add_argument("image",type=Path)
    parser.add_argument("--run",type=Path,default=Path("runs/title01"))
    args = parser.parse_args()
    print(json.dumps(LivePredictor(args.run).scan(args.image)[0],indent=2))
