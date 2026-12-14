"""Local sparse-text Tesseract backend."""
import csv
import json
from PIL import Image
from prepare import WORK, key
from progress import log

TESS = WORK / "tess-v1"


def engine():
    from tesserocr import PyTessBaseAPI, PSM
    if key(WORK/"eng.traineddata") != "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2":
        raise ValueError("Check English OCR model hash")
    return PyTessBaseAPI(path=str(WORK.resolve()), lang="eng", psm=PSM.SPARSE_TEXT)


def ocr(img, api):
    from tesserocr import RIL, iterate_level
    api.SetImage(img)
    api.Recognize()
    lines = []
    it = api.GetIterator()
    if it:
        for line in iterate_level(it, RIL.TEXTLINE):
            box = line.BoundingBox(RIL.TEXTLINE)
            if not box:
                continue
            text = (line.GetUTF8Text(RIL.TEXTLINE) or "").strip()
            if text:
                x, y, r, b = box
                lines.append(dict(text=text, conf=line.Confidence(RIL.TEXTLINE)/100,
                                  x=x/img.width, y=y/img.height, w=(r-x)/img.width, h=(b-y)/img.height))
    return lines


if __name__ == "__main__":
    TESS.mkdir(exist_ok=True)
    with engine() as api, (WORK/"inventory.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            path = TESS / (row["sha256"] + ".json")
            if not path.exists():
                lines = ocr(Image.open(WORK/"preview"/(path.stem+".jpg")), api)
                path.with_suffix(".tmp").write_text(json.dumps(lines), encoding="utf8")
                path.with_suffix(".tmp").replace(path)
    log("M3 Tesseract OCR cache ready in work/tess-v1.")
