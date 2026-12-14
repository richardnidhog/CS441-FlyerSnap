"""Incremental image inventory, review sheets and OCR. Run from project root."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
import pillow_heif
from progress import log

pillow_heif.register_heif_opener()
WORK = Path("work")
CACHE = WORK / "rapid-v1"
EXTS = {".heic", ".heif", ".png", ".jpg", ".jpeg", ".webp"}


def key(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def decode(path):
    with Image.open(path) as source:
        exif = source.getexif()
        date = exif.get_ifd(34665).get(36867, "") or exif.get(306, "")
        image = ImageOps.exif_transpose(source).convert("RGB")
    image.thumbnail((1800, 1800))
    return image, date[:10].replace(":", "-")


def inventory():
    WORK.mkdir(exist_ok=True)
    (WORK / "preview").mkdir(exist_ok=True)
    rows, seen = [], {}
    files = sorted(p for p in Path("Data").rglob("*") if p.suffix.lower() in EXTS and p.is_file())
    for i, path in enumerate(files):
        digest = key(path)
        if i % 9 == 0:
            sheet = Image.new("RGB", (1500, 2010), "white")
        thumb = WORK / "preview" / (digest + ".jpg")
        meta = thumb.with_suffix(".txt")
        if not thumb.exists() or not meta.exists():
            im, date = decode(path)
            im.save(thumb, quality=92, exif=b"")
            meta.write_text(date)
        img = Image.open(thumb)
        img.thumbnail((496, 646))
        x, y = i % 3 * 500, i % 9 // 3 * 670
        sheet.paste(img, (x, y + 23))
        ImageDraw.Draw(sheet).text((x, y), f"{i+1}  {path.name}   {meta.read_text()}", fill="black", font_size=19)
        if i % 9 == 8 or i == len(files)-1:
            sheet.save(WORK / f"sheet{i//9+1}.jpg", quality=91)
        rows.append([path.as_posix(), digest, meta.read_text(), seen.get(digest, "")])
        seen.setdefault(digest, path.as_posix())
    with (WORK / "inventory.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "sha256", "capture", "duplicate_of"])
        writer.writerows(rows)
    log(f"M1 inventory complete. {len(rows)} images decoded, {len(seen)} unique hashes. See work/inventory.csv.")


def ocr(img, engine):
    import numpy as np
    width, height = img.size
    boxes, _ = engine(np.asarray(img)[:, :, ::-1].copy())
    lines = []
    for pts, text, score in boxes or []:
        x, y = np.array(pts).T
        lines.append(dict(text=text, conf=float(score), x=float(x.min()/width),
                          y=float(y.min()/height), w=float(np.ptp(x)/width), h=float(np.ptp(y)/height)))
    return lines


def extract():
    from rapidocr_onnxruntime import RapidOCR
    engine = RapidOCR(intra_op_num_threads=4, inter_op_num_threads=1)
    CACHE.mkdir(exist_ok=True, parents=True)
    rows = list(csv.DictReader((WORK/"inventory.csv").open(encoding="utf8")))
    for i, row in enumerate(rows):
        p = CACHE / (row["sha256"]+".json")
        if not p.exists():
            lines = ocr(Image.open(WORK/"preview"/(p.stem+".jpg")).convert("RGB"), engine)
            p.with_suffix(".tmp").write_text(json.dumps(lines, ensure_ascii=False), encoding="utf8")
            p.with_suffix(".tmp").replace(p)
        print(i+1, row["file"], flush=True)
    log(f"M3 OCR cache ready for {len(rows)} images in {CACHE.as_posix()}.")


if __name__ == "__main__":
    try:
        inventory()
        if "--ocr" in sys.argv:
            extract()
    except Exception as exc:
        log(f"Preparation failed. {exc}")
        raise
