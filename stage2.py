"""Compare venue changes on reviewed development images. Never score test rows."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import joblib
from sklearn.model_selection import StratifiedGroupKFold

from batch02 import pairs, stream
from dataset import NONE, score
from experiment import fingerprints, write
from extractor import train
from prepare import key
from progress import log
from refine import fit_venues, refined_predict
from reviewed import development, focus
from venue import ROOM, fit_roles, repair, training_roles

VARIANTS = {"layout": (False, False), "layout_sponsors": (True, False),
            "layout_rooms": (False, True), "combined": (True, True)}


def room_ids(s):
    return {part for name in ROOM.findall(s.upper()) for part in name.split("/")}


def counts(row, fields):
    marks = score(row, fields)
    gold = room_ids(row["location"])
    got = room_ids(fields["location"])
    return Counter(events=1, date=int(marks["date"]), start=int(marks["start_time"]),
                   venue=int(marks["location"]), ready=int(marks["ready"]),
                   explicit_room=int(bool(gold)), missed_room=int(bool(gold-got)),
                   extra_room=int(bool(got-gold)), invented_venue=int(
                       row["location"] == NONE and fields["location"] != NONE))


def fit(data, roles, settings):
    models = {b: train(stream(data, b), settings[b]["C"]) for b in ("rapid", "tess")}
    return dict(models["rapid"], other_model=models["tess"], venues=fit_venues(data),
                roles=fit_roles(data, roles))


def compare(model, examples):
    results = {name: Counter() for name in ("baseline", *VARIANTS)}
    for row, pair in examples:
        if row["split"] not in ("train", "val"):
            raise ValueError("Only development rows may be scored")
        if row["kind"] != "event":
            continue
        fields, _ = refined_predict(model, pair, row["capture"])
        results["baseline"].update(counts(row, fields))
        for name, options in VARIANTS.items():
            loc = repair(model, pair, fields["location"], *options)
            results[name].update(counts(row, dict(fields, location=loc)))
    return results


def promote(val, folds):
    for scores in (val, folds):
        control, candidate = scores["baseline"], scores["combined"]
        if any(candidate[k] < control[k] for k in ("date", "start", "venue", "ready")):
            return False
        if any(candidate[k] > control[k] for k in ("missed_room", "extra_room", "invented_venue")):
            return False
    return all(val["combined"][k] > val["baseline"][k] for k in ("venue", "ready"))


def run(out):
    rows = development()
    if any(key(Path(r["file"])) != r["sha256"] for r in rows):
        raise ValueError("Development image changed")
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    train_pairs = pairs(train_rows)
    roles = training_roles(train_pairs)
    data = [(r, {k: focus(r, boxes) for k, boxes in pair.items()}) for r, pair in train_pairs]
    val_data = pairs(val_rows)
    baseline = Path("runs/batch02/manifest.json")
    settings = json.loads(baseline.read_text(encoding="utf8"))["models"]
    state = fingerprints(rows)
    for filename in ("batch02.csv", "batch02.py", "event_reviews.json", "reviewed.py",
                     "venue_spans.csv", "refine.py", "venue.py", "stage2.py"):
        state["files"][filename] = key(Path(filename))
    state["files"][baseline.as_posix()] = hashlib.sha256(
        baseline.read_text(encoding="utf8").encode("utf8")).hexdigest()
    out.mkdir(parents=True, exist_ok=False)
    log(f"M4 {out.as_posix()} comparing venue variants on {len(data)} training and {len(val_data)} validation images.")
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=441)
    groups = [r["group"] for r, _ in data]
    target = [int(r["kind"] == "event") for r, _ in data]
    cv, total = [], {k: Counter() for k in ("baseline", *VARIANTS)}
    for left, right in folds.split(data, target, groups):
        if {groups[i] for i in left} & {groups[i] for i in right}:
            raise ValueError("Group overlap")
        model = fit([data[i] for i in left], roles, settings)
        scores = compare(model, [data[i] for i in right])
        cv.append(scores)
        for name in scores:
            total[name].update(scores[name])
    model = fit(data, roles, settings)
    val = compare(model, val_data)
    accepted = promote(val, total)
    if not accepted:
        del model["roles"]
    binary = out / "fusion.joblib"
    joblib.dump(model, binary)
    manifest = dict(inputs=state, winner="fusion", selected="combined" if accepted else "baseline",
                    models={"fusion": {"sha256": key(binary)}}, folds=cv, grouped=total, validation=val,
                    roles=Counter(role for labels in roles.values() for role in labels),
                    images={"train": len(data), "val": len(val_data)},
                    seed=441, regularization={b: settings[b]["C"] for b in ("rapid", "tess")})
    write(out / "manifest.json", manifest)
    for label, metrics in (("grouped", total), ("validation", val)):
        print(label, json.dumps(metrics))
    log(f"M4 {out.as_posix()} selected {manifest['selected']}. Validation exact venue "
        f"{val['baseline']['venue']} to {val['combined']['venue']}, ready "
        f"{val['baseline']['ready']} to {val['combined']['ready']} of {val['baseline']['events']}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
