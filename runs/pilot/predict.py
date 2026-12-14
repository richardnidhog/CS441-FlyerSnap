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


def run(path, folder, capture=None):
    manifest = json.loads((folder/"manifest.json").read_text(encoding="utf8"))
    backend = manifest["winner"]
    model = folder/(backend+".joblib")
    if prepare.key(model)!=manifest["models"][backend]["sha256"]:
        raise ValueError("Model checksum mismatch")
    im, date = prepare.decode(path)
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=92, exif=b"")
    image = Image.open(buf).convert("RGB")
    if backend=="rapid":
        from rapidocr_onnxruntime import RapidOCR
        boxes = prepare.ocr(image,RapidOCR(intra_op_num_threads=4,inter_op_num_threads=1))
    else:
        with tess.engine() as api:
            boxes = tess.ocr(image,api)
    fields, probability = predict(joblib.load(model),boxes,capture or date)
    return {"fields":fields,"event_probability":probability,"review_required":True,"capture":capture or date}


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image",type=Path)
    parser.add_argument("--run",type=Path,default=Path("runs/pilot"))
    parser.add_argument("--capture",help="Override EXIF with YYYY-MM-DD")
    args = parser.parse_args()
    print(json.dumps(run(args.image,args.run,args.capture),indent=2))
