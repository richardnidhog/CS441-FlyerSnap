"""Compare the frozen pilot and retraining on the same new events."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

import joblib
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedGroupKFold

from dataset import check, dataset, read_csv, lines
from experiment import evaluate, rank, summary, write, fingerprints
from extractor import train, predict
from prepare import key
from progress import log
from refine import fit_venues, refined_predict

PILOT = Path("runs/pilot")
ENGINES = ("tess","rapid")


def partitions(first, second):
    kept=[r for r in second if r["split"]!="exclude"]
    if any(r["kind"] not in ("duplicate","conflict") for r in second if r["split"]=="exclude"):
        raise ValueError("unrecognised exclusion")
    check(first+kept)
    if {r["group"] for r in first} & {r["group"] for r in kept}:
        raise ValueError("repeated event across batches")
    dev=[r for r in first if r["split"]!="test"]+kept
    result={k:[r for r in dev if r["split"]==k] for k in ("train","val","test")}
    groups=[r["group"] for r in result["test"]]
    if len(groups)!=len(set(groups)):
        raise ValueError("Use one test row per event")
    return result


def load_data():
    first=dataset()
    second=read_csv("batch02.csv")
    subset=[r for r in read_csv("work/inventory.csv") if r["file"].startswith("Data/batch02/")]
    if Counter(r["file"] for r in subset)!=Counter(r["file"] for r in second):
        raise ValueError("Batch 02 inventory differs from the reviewed manifest")
    for r in first+second:
        if key(Path(r["file"]))!=r["sha256"]:
            raise ValueError("Image hash mismatch: "+r["file"])
    return partitions(first,second)


def inputs(rows):
    state=fingerprints([r for part in rows.values() for r in part])
    for name in ("batch02.csv","batch02.py","refine.py","runs/pilot/manifest.json"):
        state["files"][name]=key(Path(name))
    return state


def pairs(rows):
    return [(r,{b:lines(r,b) for b in ENGINES}) for r in rows]


def stream(data,b):
    return [(r,p[b]) for r,p in data]


def score_model(model, backend, data):
    if backend=="fusion":
        return evaluate(model,data,refined_predict)
    return evaluate(model,stream(data,backend))


def fit(rows,out):
    out.mkdir(parents=True,exist_ok=False)
    manifest={"inputs":inputs(rows),"models":{},"counts":{k:len(v) for k,v in rows.items()}}
    log(f"M7 fitting {out.as_posix()} on {len(rows['train'])} rows with {len(rows['val'])} validation rows.")
    training,validation=pairs(rows["train"]),pairs(rows["val"])
    models={}

    def save(b,c,model,counts,results,trials):
        path=out/(b+".joblib")
        joblib.dump(model,path)
        manifest["models"][b]=dict(C=c,sha256=key(path),validation=counts,trials=trials)
        models[b]=model
        write(out/(b+"-val.json"),results)
        print(b,c,summary(counts),flush=True)

    for b in ENGINES:
        trials={}
        for c in (.1,1.,10.):
            model=train(stream(training,b),c)
            counts,results=score_model(model,b,validation)
            trials[c]=(model,counts,results)
        best=max(trials,key=lambda c:rank(trials[c][1]))
        save(b,best,*trials[best],{str(c):t[1] for c,t in trials.items()})

    fusion=dict(models["rapid"],other_model=models["tess"],venues=fit_venues(training))
    save("fusion",1.,fusion,*score_model(fusion,"fusion",validation),{})
    manifest["winner"]=max(models,key=lambda b:rank(manifest["models"][b]["validation"]))
    write(out/"manifest.json",manifest)
    winner=manifest["winner"]
    log(f"M7 {out.as_posix()} validation selected {winner}. "+summary(manifest["models"][winner]["validation"]))


def paired(a,b):
    def mapping(items):
        events=[i for i in items if i["kind"]=="event"]
        d={i["group"]:i["scores"]["ready"] for i in events}
        if len(events)!=len(d) or not events:
            raise ValueError("Need distinct test events")
        return d
    x,y=mapping(a),mapping(b)
    if x.keys()!=y.keys():
        raise ValueError("Mismatched event sets")
    wins=sum(y[k] and not x[k] for k in x)
    losses=sum(x[k] and not y[k] for k in x)
    return dict(n=len(x),both=sum(x[k] and y[k] for k in x),only_first=losses,only_second=wins,
                neither=sum(not x[k] and not y[k] for k in x),
                delta_pp=100*(wins-losses)/len(x),
                p=binomtest(wins,wins+losses,.5).pvalue if wins+losses else None)


def by_source(results):
    groups={}
    for source in ("team_photos","internet","combined"):
        a=[v["scores"] for v in results if v["kind"]=="event" and
           (source=="combined" or "/"+source+"/" in v["file"])]
        if a:
            groups[source]={"n":len(a),**{k:mean(m[k] for m in a) if k.endswith("_f1")
                                          else sum(m[k] for m in a) for k in a[0]}}
    return groups


def load_model(path,b,settings):
    f=path/(b+".joblib")
    if key(f)!=settings["sha256"]:
        raise ValueError("Model differs from frozen manifest")
    return joblib.load(f)


def cross_validate(rows,out):
    manifest=json.loads((out/"manifest.json").read_text())
    if manifest["inputs"]!=inputs(rows):
        raise ValueError("Inputs changed after fitting")
    data=pairs(rows["train"])
    groups=[r["group"] for r,_ in data]
    target=[int(r["kind"]=="event") for r,_ in data]
    folds=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=441)
    scores=[]
    for left,right in folds.split(data,target,groups):
        assert not ({groups[i] for i in left} & {groups[i] for i in right})
        training=[data[i] for i in left]
        validation=[data[i] for i in right]
        models={b:train(stream(training,b),manifest["models"][b]["C"]) for b in ENGINES}
        models["fusion"]=dict(models["rapid"],other_model=models["tess"],venues=fit_venues(training))
        scores.append({b:score_model(m,b,validation)[0] for b,m in models.items()})
    write(out/"cv.json",scores)
    total=sum(f["rapid"]["events"] for f in scores)
    ready={b:sum(f[b]["ready"] for f in scores) for b in scores[0]}
    log(f"M7 training-only grouped folds. Calendar-ready counts among {total} events: {ready}.")


def pilot_model(b,settings):
    if (PILOT/(b+".joblib")).exists():
        return load_model(PILOT,b,settings)
    manifest=json.loads((PILOT/"manifest.json").read_text())
    old=read_csv(PILOT/"annotations.csv")
    if fingerprints(old)["ocr"][b]!=manifest["ocr"][b]:
        raise ValueError("Cannot reproduce pilot OCR")
    return train([(r,lines(r,b)) for r in old if r["split"]=="train"],settings["C"])


def test(rows,out):
    if (out/"test.json").exists():
        raise ValueError("This run is already scored")
    manifest=json.loads((out/"manifest.json").read_text())
    if manifest["inputs"]!=inputs(rows):
        raise ValueError("Inputs changed after fitting")
    pilot=json.loads((PILOT/"manifest.json").read_text())
    data=pairs(rows["test"])
    results={}
    report={"selected":manifest["winner"],"models":{}}
    for label,path,run in (("pilot",PILOT,pilot),("new",out,manifest)):
        for b,settings in run["models"].items():
            model=pilot_model(b,settings) if label=="pilot" else load_model(path,b,settings)
            counts,records=score_model(model,b,data)
            name=label+"_"+b
            results[name]=records
            report["models"][name]={**by_source(records),"scope":counts["scope"]}
            write(out/(name+"-test.json"),records)
            print(name,summary(counts),flush=True)
    a="pilot_"+pilot["winner"]
    b="new_"+manifest["winner"]
    report["primary"]=dict(first=a,second=b,**paired(results[a],results[b]))
    report["ocr_comparison"]=paired(results["new_tess"],results["new_rapid"])
    write(out/"test.json",report)
    print(report["primary"])
    log(f"M7 paired assessment {out.as_posix()}. {a} vs {b}. "+str(report["primary"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["fit","cv","test"])
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    try:
        {"fit":fit,"cv":cross_validate,"test":test}[args.action](load_data(),args.run)
    except Exception as exc:
        log(f"M7 {args.action} stopped. {exc}")
        raise
