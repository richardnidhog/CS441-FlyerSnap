"""Append reviewed images without reassigning existing splits. Dry run by default."""
import argparse
import csv
import os
from pathlib import Path

from dataset import read_csv, dataset, check
from prepare import key, WORK
from progress import log


def merge(current, additions, inventory):
    if not additions:
        raise ValueError("No new labels supplied")
    known = {r["file"]:r["sha256"] for r in inventory}
    for r in additions:
        if set(r)!=set(current[0]) or known.get(r["file"])!=r["sha256"]:
            raise ValueError(f"Header, filename or hash mismatch for {r.get('file')}")
        if r["split"] not in ("train","val"):
            raise ValueError("New data goes to train or val. Keep an independent final test separately.")
        if r["review"]!="verified":
            raise ValueError("Verify new labels against the source image first")
    combined = current+additions
    check(combined)
    return combined


def append(batch, apply):
    path = Path("annotations.csv")
    old_hash = key(path)
    additions = read_csv(batch)
    if Path("batch02.csv").exists():
        reserved = read_csv("batch02.csv")
        if ({r["sha256"] for r in additions} & {r["sha256"] for r in reserved} or
                {r["group"] for r in additions} & {r["group"] for r in reserved}):
            raise ValueError("Batch 02 hashes and groups are already assigned")
    combined = merge(dataset(),additions,read_csv(WORK/"inventory.csv"))
    for r in additions:
        if key(Path(r["file"]))!=r["sha256"]:
            raise ValueError(f"Source changed for {r['file']}")
    if not apply:
        print(f"Validated {len(additions)} additional images, no files changed.")
        return
    backup = WORK / f"labels-{old_hash}.csv"
    if not backup.exists():
        backup.write_bytes(path.read_bytes())
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(combined[0]))
        writer.writeheader()
        writer.writerows(combined)
    if key(path)!=old_hash or key(backup)!=old_hash:
        raise ValueError("Annotation file changed concurrently or backup invalid")
    os.replace(tmp,path)
    log(f"M6 imported {len(additions)} verified images. Total {len(combined)}. Previous annotations at {backup.as_posix()}. Retraining pending.")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batch",type=Path)
    parser.add_argument("--apply",action="store_true")
    args = parser.parse_args()
    try:
        append(args.batch,args.apply)
    except Exception as exc:
        if args.apply:
            log(f"M6 import stopped. {exc}")
        raise
