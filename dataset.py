"""Validate labels, prevent split overlap and score predictions."""
import csv
import json
import re
from collections import Counter
from datetime import date
from pathlib import Path

FIELDS = ("title", "date", "start_time", "location", "free")
CRITICAL = ("date", "start_time", "location")
NONE = "none"


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(rows):
    groups, hashes = {}, set()
    for r in rows:
        try:
            if r["sha256"] in hashes or not r["group"] or not re.fullmatch("[a-f0-9]{64}", r["sha256"]):
                raise ValueError("duplicate image or invalid group/hash")
            hashes.add(r["sha256"])
            if groups.setdefault(r["group"], r["split"]) != r["split"]:
                raise ValueError("event leakage")
            if r["split"] not in ("train", "val", "test") or r["kind"] not in ("event", "recurring", "multiple", "other"):
                raise ValueError("invalid split or kind")
            if r["review"] not in ("provisional", "verified") or any(not r[k].strip() for k in FIELDS):
                raise ValueError("unlabelled row")
            for d in (r["date"], r["capture"] or NONE):
                if d != NONE and date.fromisoformat(d).isoformat() != d:
                    raise ValueError("invalid date")
            if not re.fullmatch(r"none|(?:[01]\d|2[0-3]):[0-5]\d", r["start_time"]) or r["free"] not in ("yes","no",NONE):
                raise ValueError("invalid time or admission")
        except (KeyError, ValueError, AttributeError) as exc:
            raise ValueError(f"{r.get('file')}: {exc}") from exc


def dataset(labels="annotations.csv"):
    rows = read_csv(labels)
    check(rows)
    inv = {r["file"]:r for r in read_csv("work/inventory.csv")}
    for r in rows:
        if r["file"] not in inv or inv[r["file"]]["sha256"] != r["sha256"]:
            raise ValueError(f"Stale inventory or changed image {r['file']}")
    return rows


def pending():
    rows = read_csv("annotations.csv")
    inventory = read_csv("work/inventory.csv")
    known = {r["sha256"] for r in rows}
    if Path("batch02.csv").exists():
        known.update(r["sha256"] for r in read_csv("batch02.csv"))
    with open("work/pending.csv", "w", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction="ignore")
        out.writeheader()
        for r in inventory:
            if r["sha256"] not in known and not r["duplicate_of"]:
                out.writerow(r)


def lines(r, backend):
    name = r["sha256"] + ".json"
    return json.loads((Path("work") / (backend+"-v1") / name).read_text(encoding="utf8"))


def tokens(s):
    return re.findall(r"[^\W_]+", s.casefold().replace("&", " and "))


def f1(a, b):
    x, y = Counter(tokens(a)), Counter(tokens(b))
    return 2*sum((x & y).values()) / max(1, x.total()+y.total())


def score(r, pred):
    good = {k: (tokens(r[k]) == tokens(pred[k]) if k in ("title","location") else r[k] == pred[k]) for k in FIELDS}
    possible = all(r[k] != NONE for k in CRITICAL)
    return {**good, "all_five":all(good.values()), "eligible":possible,
            "ready":possible and all(good[k] for k in CRITICAL),
            "title_f1":f1(r["title"], pred["title"]), "location_f1":f1(r["location"], pred["location"])}


if __name__ == "__main__":
    pending()
    rows = dataset()
    print("Initial manifest:",Counter((r["split"],r["kind"]) for r in rows))
    if Path("batch02.csv").exists():
        second = read_csv("batch02.csv")
        check(rows+[r for r in second if r["split"]!="exclude"])
        print("Batch 02:",Counter((r["split"],r["kind"]) for r in second))
    print("Unlabelled unique images:", len(read_csv("work/pending.csv")))
