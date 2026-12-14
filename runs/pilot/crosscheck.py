"""Training-only grouped diagnostic with frozen settings. Run before the pilot test."""
from pathlib import Path
import json
import sys
from sklearn.model_selection import StratifiedGroupKFold
from dataset import dataset, lines
from extractor import train
from experiment import evaluate, write, summary, fingerprints
from progress import log

if __name__=="__main__":
    out=Path(sys.argv[1])
    manifest=json.loads((out/"manifest.json").read_text(encoding="utf8"))
    rows=dataset()
    if any(manifest[k]!=v for k,v in fingerprints(rows).items()):
        raise ValueError("Run has changed")
    backend=manifest["winner"]
    examples=[(r,lines(r,backend)) for r in rows if r["split"]=="train"]
    groups=[r["group"] for r,_ in examples]
    event=[int(r["kind"]=="event") for r,_ in examples]
    folds=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=441)
    results=[]
    for a,b in folds.split(examples,event,groups):
        assert set(groups[i] for i in a).isdisjoint(groups[i] for i in b)
        model=train([examples[i] for i in a],manifest["models"][backend]["C"])
        counts, predictions=evaluate(model,[examples[i] for i in b])
        print(summary(counts))
        results.append({"counts":counts,"predictions":predictions})
    write(out/"grouped-cv.json",results)
    n=sum(f["counts"]["events"] for f in results)
    ready=sum(f["counts"]["ready"] for f in results)
    log(f"M4 {out.as_posix()} training-only five-fold group check. {ready}/{n} event images calendar-ready. Settings fixed from validation.")
