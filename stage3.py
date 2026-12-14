"""Evaluate event detection with nested group splits and separate admission counts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import joblib
from sklearn.model_selection import StratifiedGroupKFold

from batch02 import pairs
from dataset import NONE, score
from event_scope import admission, decision, evidence, event_fields, train_classifier
from experiment import fingerprints, write
from prepare import key
from progress import log
from reviewed import development, focus
from stage2 import fit, training_roles
from venue import venue_predict

THRESHOLDS = tuple(i / 100 for i in range(20, 81, 5))


def splits(records):
    if any(r["split"] != "train" for r, _ in records):
        raise ValueError("Only training records may enter calibration")
    groups = [r["group"] for r, _ in records]
    target = [int(r["kind"] == "event") for r, _ in records]
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=441)
    for left, right in folds.split(records, target, groups):
        if {groups[i] for i in left} & {groups[i] for i in right}:
            raise ValueError("Group overlap")
        yield left, right


def subset(items, indices):
    return [items[i] for i in indices]


def tune(records):
    predictions = []
    for left, right in splits(records):
        model = train_classifier(subset(records, left))
        unseen = subset(records, right)
        probabilities = model.predict_proba([x for _, x in unseen])[:, 1]
        predictions.extend((r["kind"] == "event", x, p) for (r, x), p in zip(unseen, probabilities))
    positives = sum(y for y, _, _ in predictions)
    negatives = len(predictions) - positives
    trials = []
    for threshold in THRESHOLDS:
        fp = fn = 0
        for y, x, p in predictions:
            detected = decision(x, p, threshold)[0] == "single_event"
            fp += int(detected and not y)
            fn += int(y and not detected)
        trials.append(dict(threshold=threshold, fp=fp, fn=fn))

    def cost(t):
        return (t["fp"] * positives + t["fn"] * negatives, t["fn"], abs(t["threshold"] - .5))
    return min(trials, key=cost)["threshold"], trials


def evaluate(model, examples, split):
    if split not in ("train", "val") or any(r["split"] != split for r, _ in examples):
        raise ValueError("Development rows only")
    totals = {k: Counter(tp=0, tn=0, fp=0, fn=0, gated_ready=0, ready=0,
                         yes_total=0, no_total=0, none_total=0, yes_correct=0, no_correct=0, none_correct=0)
              for k in ("baseline", "candidate")}
    reasons = Counter()
    for row, pair in examples:
        original, old_p = venue_predict(model, pair, row["capture"])
        revised = event_fields(model, pair, row["capture"], original)
        x = evidence(pair, row["capture"])
        p = model["event_classifier"].predict_proba([x])[0, 1]
        status, reason = decision(x, p, model["threshold"])
        reasons[reason] += 1
        event = row["kind"] == "event"
        for name, detected in (("baseline", old_p >= .5), ("candidate", status == "single_event")):
            c = totals[name]
            c[("t" if event == detected else "f") + ("p" if detected else "n")] += 1
            if not event:
                c[row["kind"]] += 1
                c[row["kind"] + "_fp"] += int(detected)
                continue
            fields = original if name == "baseline" else revised
            marks = score(row, fields)
            for field in ("date", "start_time", "location", "title"):
                c[field] += int(marks[field])
            ready = marks["ready"]
            c["ready"] += int(ready)
            c["gated_ready"] += int(detected and ready)
            label = row["free"]
            value = fields["free"] if name == "baseline" else admission(pair, fields["free"])
            c[label + "_total"] += 1
            c[label + "_correct"] += int(label == value)
            if label == NONE and any(term in row["note"].lower() for term in
                                     ("conditional", "students only", "suggested donation")):
                c["conditional_total"] += 1
                c["conditional_correct"] += int(value == NONE)
    return dict(**totals, reasons=reasons)


def promote(grouped, validation):
    for summary in (grouped, validation):
        old, new = summary["baseline"], summary["candidate"]
        if new["fp"] > old["fp"] or new["fn"] > old["fn"]:
            return False
        if any(new[k] < old[k] for k in ("gated_ready", "ready", "date", "start_time", "location", "title")):
            return False
    return validation["candidate"]["fp"] < validation["baseline"]["fp"]


def keep_admission(grouped, validation):
    gain = 0
    for summary in (grouped, validation):
        for label in ("yes", "no", "none", "conditional"):
            metric = label + "_correct"
            delta = summary["candidate"].get(metric, 0) - summary["baseline"].get(metric, 0)
            if delta < 0:
                return False
            if label in ("yes", "no"):
                gain += delta
    return gain > 0


def run(out):
    rows = development()
    if any(key(Path(r["file"])) != r["sha256"] for r in rows):
        raise ValueError("Development image changed")
    raw = pairs([r for r in rows if r["split"] == "train"])
    roles = training_roles(raw)
    train = [(r, {k: focus(r, boxes) for k, boxes in pair.items()}) for r, pair in raw]
    validation = pairs([r for r in rows if r["split"] == "val"])
    state = fingerprints(rows)
    prior = Path("runs/venue01/manifest.json")
    previous = json.loads(prior.read_text(encoding="utf8"))
    if previous["selected"] != "combined" or previous["inputs"]["ocr"] != state["ocr"]:
        raise ValueError("Expected the Stage 2 combined baseline and matching OCR")
    for filename in previous["inputs"]["files"]:
        digest = hashlib.sha256(Path(filename).read_text(encoding="utf8").encode()).hexdigest()
        if filename != "predict.py" and digest != previous["inputs"]["files"][filename]:
            raise ValueError("Changed baseline input " + filename)
        state["files"][filename] = digest
    for path in (prior, Path("event_scope.py"), Path("stage3.py")):
        state["files"][path.as_posix()] = hashlib.sha256(path.read_text(encoding="utf8").encode()).hexdigest()
    settings = {b: {"C": c} for b, c in previous["regularization"].items()}
    out.mkdir(parents=True, exist_ok=False)
    log(f"M4 {out.as_posix()} nested grouped calibration on {len(train)} training images.")
    records = [(r, evidence(pair, r["capture"])) for r, pair in train]

    def fit_scope(data, features):
        threshold, trials = tune(features)
        model = fit(data, roles, settings)
        model.update(event_classifier=train_classifier(features), threshold=threshold)
        return model, trials

    folds = []
    grouped = {k: Counter() for k in ("baseline", "candidate", "reasons")}
    for left, right in splits(records):
        model, _ = fit_scope(subset(train, left), subset(records, left))
        stats = evaluate(model, subset(train, right), "train")
        folds.append(dict(threshold=model["threshold"], **stats))
        for k in grouped:
            grouped[k].update(stats[k])
    model, trials = fit_scope(train, records)
    val = evaluate(model, validation, "val")
    enabled = promote(grouped, val)
    model["use_admission"] = keep_admission(grouped, val)
    model["use_scope"] = enabled
    path = out / "fusion.joblib"
    joblib.dump(model, path)
    report = dict(inputs=state, seed=441, images=dict(train=len(train), val=len(validation)),
                  winner="fusion", models={"fusion": {"sha256": key(path)}},
                  use_scope=enabled, use_admission=model["use_admission"],
                  threshold=model["threshold"], training_trials=trials,
                  folds=folds, grouped=grouped, validation=val)
    write(out / "manifest.json", report)
    for k in ("use_scope", "use_admission", "threshold", "grouped", "validation"):
        print(k, report[k])
    a, b = val["baseline"], val["candidate"]
    log(f"M4 {out.as_posix()} scope selected {enabled}, admission selected {model['use_admission']}. "
        f"Validation false positives {a['fp']} to {b['fp']}, missed events {a['fn']} to {b['fn']}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
