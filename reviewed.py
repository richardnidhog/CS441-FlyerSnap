"""Apply the approved decisions without rewriting the historical experiments."""
import csv
from datetime import date
import hashlib
import io
import json
from pathlib import Path

from dataset import check, read_csv


def frozen_labels(path, ledger="label_corrections.json"):
    spec = json.loads(Path(ledger).read_text(encoding="utf8"))
    rows = read_csv(path)
    by_file = {r["file"]: r for r in rows}
    for fix in spec["corrections"]:
        row = by_file.get(fix["file"])
        if row is None:
            continue
        if row[fix["field"]] != fix["new"]:
            raise ValueError(f"Correction not applied: {fix['file']} {fix['field']}")
        row[fix["field"]] = fix["old"]
    for row in rows:
        if row["review"] != spec["review"]["to"]:
            raise ValueError(f"Unreviewed row: {row['file']}")
        row["review"] = spec["review"]["from"]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    digest = hashlib.sha256(buf.getvalue().encode("utf8")).hexdigest()
    if digest != spec["frozen"][Path(path).name]:
        raise ValueError(f"Ledger does not rebuild the frozen {path}")
    return rows


def apply_reviews(rows, reviews=None):
    if reviews is None:
        reviews = json.loads(Path("event_reviews.json").read_text(encoding="utf8"))
    pending = {item["sha256"]: item for item in reviews}
    if len(pending) != len(reviews):
        raise ValueError("Duplicate review")
    result = []
    for original in rows:
        row = original.copy()
        item = pending.pop(row["sha256"], None)
        if item is not None:
            if row["file"] != item["file"] or row["split"] != "train":
                raise ValueError("Review outside approved training data")
            if "end_date" in item and date.fromisoformat(item["end_date"]) < date.fromisoformat(item["date"]):
                raise ValueError("Reversed event dates")
            row.update({k: item[k] for k in ("kind", "title", "location", "start_time", "note")})
            row.update(date=item["poster_date"], review="verified", event_details=item)
        result.append(row)
    if pending:
        raise ValueError("Missing reviewed image or original hash changed")
    check([r for r in result if r["split"] != "exclude"])
    return result


def development():
    return [r for r in apply_reviews(read_csv("annotations.csv") + read_csv("batch02.csv"))
            if r["split"] in ("train", "val")]


def focus(row, boxes):
    bounds = row.get("event_details", {}).get("training_y_range")
    if not bounds:
        return boxes
    low, high = bounds
    return [b for b in boxes if low <= b["y"] + b["h"] / 2 < high]
