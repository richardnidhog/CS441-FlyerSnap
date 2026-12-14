"""Fit with train labels, select on val, then run a separate frozen test."""
import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import joblib
from dataset import FIELDS, dataset, lines, score
from extractor import train, predict
from prepare import key
from progress import log

CODE = ["dataset.py","extractor.py","experiment.py","prepare.py","tess.py","requirements.txt","predict.py",
        "test_pipeline.py","crosscheck.py","progress.py"]


def write(path, data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf8")


def fingerprints(rows):
    return {"files":{p:key(Path(p)) for p in CODE+["annotations.csv"]},
            "ocr":{b:hashlib.sha256("".join(key(Path("work")/(b+"-v1")/(r["sha256"]+".json")) for r in rows).encode()).hexdigest() for b in ["rapid","tess"]}}


def evaluate(model, examples, predictor=predict):
    results, metrics = [], []
    cm = Counter(dict(tp=0,tn=0,fp=0,fn=0))
    for row, boxes in examples:
        prediction, prob = predictor(model,boxes,row["capture"])
        event = row["kind"]=="event"
        positive = prob>=.5
        cm[("t" if positive==event else "f")+("p" if positive else "n")]+=1
        result = dict(file=row["file"],group=row["group"],kind=row["kind"],prediction=prediction,
                      event_probability=prob, predicted_event=positive)
        if event:
            actual = {k:row[k] for k in FIELDS}
            marks = score(actual,prediction)
            marks["gated_ready"] = marks["ready"] and positive
            metrics.append(marks)
            result.update(actual=actual, scores=marks)
        results.append(result)
    if not metrics:
        raise ValueError("Need at least one single-event example")
    counts = {k:sum(m[k] for m in metrics) for k in metrics[0]}
    counts["events"] = len(metrics)
    counts["scope"] = dict(cm)
    return counts,results


def rank(counts):
    return (counts["ready"], counts["all_five"], counts["date"]+counts["start_time"]+counts["location"],
            counts["title_f1"]+counts["location_f1"],counts["scope"]["tp"]+counts["scope"]["tn"])


def summary(s):
    n = s["events"]
    return (f"{s['ready']}/{n} ready, {s['all_five']}/{n} all five, "
            f"date {s['date']}/{n}, start {s['start_time']}/{n}, location {s['location']}/{n}, "
            f"title F1 {s['title_f1']/n:.3f}, location F1 {s['location_f1']/n:.3f}. "
            f"Scope TP {s['scope']['tp']}, TN {s['scope']['tn']}, FP {s['scope']['fp']}, FN {s['scope']['fn']}.")


def fit(rows, out):
    out.mkdir(parents=True,exist_ok=False)
    log(f"M4 fitting {out.as_posix()}. {dict(Counter(r['split'] for r in rows))}.")
    for p in CODE+["annotations.csv"]:
        shutil.copyfile(p, out/p)
    manifest = fingerprints(rows)
    comparisons = {}
    for backend in ("tess","rapid"):
        splits = {s:[(r,lines(r,backend)) for r in rows if r["split"]==s] for s in ("train","val")}
        trials = []
        for c in (.1,1.,10.):
            model = train(splits["train"],c)
            counts, results = evaluate(model,splits["val"])
            trials.append((counts,c,model,results))
            print(backend,c,summary(counts),flush=True)
        best,c,model,results = max(trials,key=lambda t:rank(t[0]))
        filename = out/(backend+".joblib")
        joblib.dump(model,filename)
        comparisons[backend] = dict(C=c,support=model["support"],validation=best,
                                    trials={str(t[1]):t[0] for t in trials},sha256=key(filename))
        write(out/(backend+"-val.json"),results)
    winner = max(comparisons,key=lambda b:rank(comparisons[b]["validation"]))
    manifest.update(models=comparisons, winner=winner)
    write(out/"manifest.json",manifest)
    log(f"M4 {out.as_posix()} frozen. Validation selected {winner} C={comparisons[winner]['C']}. "+summary(comparisons[winner]["validation"]))


def test(rows,out):
    manifest = json.loads((out/"manifest.json").read_text(encoding="utf8"))
    if (out/"test.json").exists():
        raise ValueError("Already scored. Review test.json or create a new run.")
    if any(manifest[k]!=v for k,v in fingerprints(rows).items()):
        raise ValueError("Source, labels or OCR changed after fitting")
    report = {"selected_on_validation":manifest["winner"]}
    for backend, settings in manifest["models"].items():
        path = out/(backend+".joblib")
        if key(path)!=settings["sha256"]:
            raise ValueError("Model changed")
        model = joblib.load(path)
        counts,results = evaluate(model,[(r,lines(r,backend)) for r in rows if r["split"]=="test"])
        report[backend] = counts
        write(out/(backend+"-test.json"),results)
    write(out/"test.json",report)
    for backend in manifest["models"]:
        log(f"M5 {out.as_posix()} held-out {backend}. "+summary(report[backend]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["fit","test"])
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    try:
        (fit if args.action=="fit" else test)(dataset(),args.run)
    except Exception as e:
        log(f"{args.action} {args.run} stopped. {e}")
        raise
