"""Check the two image manifests and compare blind development transcriptions."""
import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

from dataset import CRITICAL, FIELDS, NONE, check, read_csv
from reviewed import apply_reviews

IDENTITY = ("file", "sha256", "capture")
LABELS = ("kind", *FIELDS)
COLUMNS = (*IDENTITY, *LABELS, "reviewer", "note")


def validate(rows, inventory):
    active = [r for r in rows if r["split"] != "exclude"]
    check(active)
    groups = {r["group"] for r in active}
    for row in active:
        if row["kind"] in ("multiple", "other") and any(row[k] != NONE for k in FIELDS):
            raise ValueError("Unexpected single-event fields on " + row["file"])
    indexed = {i["file"]: i for i in inventory}
    if (len(indexed) != len(inventory) or len(rows) != len(indexed)
            or {r["file"] for r in rows} != set(indexed)
            or len({r["sha256"] for r in rows}) != len(rows)):
        raise ValueError("Expected one manifest row per unique inventoried image")
    for r in rows:
        if r["split"] == "exclude":
            if r["kind"] not in ("duplicate", "conflict") or not r["note"].strip():
                raise ValueError("Missing exclusion decision for " + r["file"])
            if (r["kind"] == "duplicate") != (r["group"] in groups):
                raise ValueError("Check excluded event group for " + r["file"])
        if any(indexed[r["file"]][k] != r[k] for k in IDENTITY):
            raise ValueError("Stale inventory for " + r["file"])
        with Path(r["file"]).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != r["sha256"]:
                raise ValueError("Changed image " + r["file"])
    return [r for r in active if r["split"] in ("train", "val")]


def priorities(dev):
    for row in dev:
        siblings = [r for r in dev if r["group"] == row["group"]]
        reasons = ["group varies in " + k for k in LABELS
                   if any(r[k] != row[k] for r in siblings)]
        if row["kind"] == "event":
            reasons.extend("missing " + k for k in CRITICAL if row[k] == NONE)
            if row["free"] != NONE:
                reasons.append("explicit admission")
            if row["note"].strip():
                reasons.append("annotation note")
        if reasons:
            yield dict(file=row["file"], reasons=" | ".join(reasons))


def worksheet(dev):
    return [{k: r[k] if k in IDENTITY else "" for k in COLUMNS} for r in dev]


def compare(dev, entries):
    expected = {r["sha256"]: r for r in dev}
    if Counter(r["sha256"] for r in entries) != Counter(expected.keys()):
        raise ValueError("Worksheet must retain each development image exactly once")
    differences = []
    reviewed = 0
    for e in entries:
        old = expected[e["sha256"]]
        if any(old[k] != e[k] for k in IDENTITY):
            raise ValueError("Changed worksheet identity for " + old["file"])
        if not any(e[k].strip() for k in (*LABELS, "reviewer", "note")):
            continue
        if any(not e[k].strip() for k in (*LABELS, "reviewer")):
            raise ValueError("Incomplete review for " + old["file"])
        check([{**old, **{k: e[k] for k in LABELS}}])
        if e["kind"] in ("multiple", "other") and any(e[k] != NONE for k in FIELDS):
            raise ValueError("Unexpected single-event fields on " + old["file"])
        reviewed += 1
        for k in LABELS:
            if old[k] != e[k]:
                differences.append(dict(file=old["file"], sha256=old["sha256"], field=k,
                                        original=old[k], proposed=e[k],
                                        reviewer=e["reviewer"], note=e["note"]))
    return reviewed, differences


def save(path, columns, records):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New review folder under work/")
    parser.add_argument("--original", action="store_true", help="Replay a pre-adjudication audit")
    parser.add_argument("--compare", action="store_true", help="Compare a completed or partial worksheet")
    args = parser.parse_args()
    folder = args.directory.resolve()
    if Path("work").resolve() not in folder.parents:
        parser.error("Keep review files under work/")
    rows = read_csv("annotations.csv") + read_csv("batch02.csv")
    if not args.original:
        rows = apply_reviews(rows)
    dev = validate(rows, read_csv("work/inventory.csv"))
    sheet = folder / "blind.csv"
    if args.compare:
        count, diffs = compare(dev, read_csv(sheet))
        output = folder / f"differences-{count}.csv"
        if output.exists():
            parser.error("Comparison already exists. Use a new folder to preserve the earlier review.")
        save(output, ("file", "sha256", "field", "original", "proposed", "reviewer", "note"), diffs)
        print(f"{count}/{len(dev)} transcribed, {len(diffs)} field differences. See {output}")
        return
    folder.mkdir(parents=True, exist_ok=False)
    save(sheet, COLUMNS, worksheet(dev))
    flags = list(priorities(dev))
    save(folder / "priorities.csv", ("file", "reasons"), flags)
    print(f"{len(rows)} originals checked, {len(dev)} development rows, {len(flags)} priorities.")
    print("Give the reviewer only blind.csv and the originals. Keep priorities.csv separate.")


if __name__ == "__main__":
    main()
