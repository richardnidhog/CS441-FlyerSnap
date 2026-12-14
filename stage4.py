"""Refit Stage 3 and evaluate an isolated title change on development groups."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import joblib

from batch02 import pairs
from dataset import score
from event_scope import classify, evidence, train_classifier
from experiment import fingerprints, write
from headings import extract, fit_titles
from prepare import key
from progress import log
from reviewed import development, focus
from stage2 import fit, training_roles
from stage3 import splits, subset, tune

MODES = ("baseline", "ranked", "complete", "context")
PROTECTED = ("date", "start_time", "location", "free", "ready", "gated_ready", "scope_correct")


def inputs(rows):
    if any(r["split"] not in ("train", "val") for r in rows):
        raise ValueError("Only development images allowed")
    if any(key(Path(r["file"])) != r["sha256"] for r in rows):
        raise ValueError("Development image changed")
    state = fingerprints(rows)
    prior = Path("runs/scope01/manifest.json")
    report = json.loads(prior.read_text(encoding="utf8"))
    if state["ocr"] != report["inputs"]["ocr"]:
        raise ValueError("Stage 3 OCR changed")
    for name, expected in report["inputs"]["files"].items():
        digest = hashlib.sha256(Path(name).read_text(encoding="utf8").encode()).hexdigest()
        if name != "predict.py" and digest != expected:
            raise ValueError("Stage 3 input changed: " + name)
        state["files"][name] = digest
    for name in (prior.as_posix(), "headings.py", "stage4.py"):
        state["files"][name] = hashlib.sha256(Path(name).read_text(encoding="utf8").encode()).hexdigest()
    return state, report


def build(data, roles, settings, prior, expected_threshold):
    records = [(r, evidence(pair, r["capture"])) for r, pair in data]
    threshold, _ = tune(records)
    if threshold != expected_threshold:
        raise ValueError("Stage 3 threshold not reproduced")
    model = fit(data, roles, settings)
    model.update(event_classifier=train_classifier(records), threshold=threshold,
                 use_scope=prior["use_scope"], use_admission=prior["use_admission"],
                 titles=fit_titles(data))
    return model


def compare(model, examples, split):
    if split not in ("train", "val") or any(r["split"] != split for r, _ in examples):
        raise ValueError("Development partitions only")
    totals = {name: Counter(gained=0, lost=0) for name in MODES}
    for row, pair in examples:
        original, _, scope = classify(model, pair, row["capture"])
        event = row["kind"] == "event"
        for mode in MODES:
            result = extract(dict(model, title_mode=mode), pair, original)
            if result != dict(original, title=result["title"]):
                raise ValueError("Heading pass changed a protected field")
            counts = totals[mode]
            counts["images"] += 1
            counts["scope_correct"] += int(scope["predicted_event"] == event)
            if not event:
                continue
            marks = score(row, result)
            counts["events"] += 1
            for field in ("title", "date", "start_time", "location", "free", "ready", "all_five"):
                counts[field] += int(marks[field])
            counts["gated_ready"] += int(marks["ready"] and scope["predicted_event"])
            counts["title_f1_sum"] += marks["title_f1"]
            if mode == "baseline":
                old = marks["title"]
            else:
                counts["gained"] += int(marks["title"] and not old)
                counts["lost"] += int(old and not marks["title"])
    return totals


def summarise(totals):
    return {name: dict(stats, title_f1=stats["title_f1_sum"]/stats["events"])
            for name, stats in totals.items()}


def check_reference(stats, prior):
    baseline = stats["baseline"]
    reference = prior["candidate"]
    expected = {k: reference[k] for k in ("title", "date", "start_time", "location", "ready", "gated_ready")}
    expected["scope_correct"] = reference["tp"] + reference["tn"]
    expected["free"] = sum(reference.get(k+"_correct", 0) for k in ("yes", "no", "none"))
    if any(baseline[k] != v for k, v in expected.items()):
        raise ValueError("Stage 3 counts not reproduced")


def choose(grouped, validation):
    def acceptable(mode):
        for stats in (grouped, validation):
            new, old = stats[mode], stats["baseline"]
            if any(new[k] != old[k] for k in PROTECTED):
                return False
            if new["title"] <= old["title"] or new["title_f1"] < old["title_f1"]:
                return False
        return True

    def rank(mode):
        return (validation[mode]["title"], validation[mode]["title_f1"],
                grouped[mode]["title"], grouped[mode]["title_f1"])
    return max((m for m in MODES[1:] if acceptable(m)), key=rank, default="baseline")


def run(out):
    rows = development()
    state, prior = inputs(rows)
    raw = pairs([r for r in rows if r["split"] == "train"])
    roles = training_roles(raw)
    train = [(r, {k: focus(r, boxes) for k, boxes in pair.items()}) for r, pair in raw]
    val = pairs([r for r in rows if r["split"] == "val"])
    reg = json.loads(Path("runs/venue01/manifest.json").read_text(encoding="utf8"))["regularization"]
    settings = {b: {"C": c} for b, c in reg.items()}
    out.mkdir(parents=True, exist_ok=False)
    log(f"M4 {out.as_posix()} comparing title rankers in five training folds and validation.")
    totals = {name: Counter() for name in MODES}
    folds = []
    for i, (left, right) in enumerate(splits(train)):
        ref = prior["folds"][i]
        model = build(subset(train, left), roles, settings, prior, ref["threshold"])
        stats = compare(model, subset(train, right), "train")
        check_reference(stats, ref)
        folds.append(summarise(stats))
        for name in MODES:
            totals[name].update(stats[name])
    grouped = summarise(totals)
    model = build(train, roles, settings, prior, prior["threshold"])
    validation = summarise(compare(model, val, "val"))
    check_reference(validation, prior["validation"])
    selected = choose(grouped, validation)
    model["title_mode"] = selected
    path = out / "fusion.joblib"
    joblib.dump(model, path)
    report = dict(inputs=state, seed=441, winner="fusion", models={"fusion": {"sha256":key(path)}},
                  selected=selected, spans=model["titles"]["spans"], folds=folds,
                  grouped=grouped, validation=validation)
    write(out / "manifest.json", report)
    for name, stats in (("grouped", grouped), ("validation", validation)):
        for mode, counts in stats.items():
            print(name, mode, counts["title"], round(counts["title_f1"], 4),
                  "all five", counts["all_five"], "gains/losses", counts["gained"], counts["lost"])
    log(f"M4 {out.as_posix()} selected {selected}. Exact titles "
        f"{grouped[selected]['title']}/{grouped[selected]['events']} grouped and "
        f"{validation[selected]['title']}/{validation[selected]['events']} validation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
