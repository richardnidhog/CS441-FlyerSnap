"""Read-only paired scoring of archived OCR predictions and optional cached VLM predictions."""
from pathlib import Path
from scipy.stats import binomtest
from batch02 import partitions
from dataset import FIELDS, score
from reviewed import frozen_labels
from vlm_zero_shot import ROOT, save, load

CORE = ("title", "date", "start_time", "location")
RELATIVE_ONLY = frozenset()
ARCHIVE = Path("runs/batch02")
BASELINE = "new_fusion"


def frozen_split(part):
    return partitions(frozen_labels("annotations.csv"), frozen_labels("batch02.csv"))[part]


def marks(row, result, relative=False):
    if result.get("parse_failed"):
        one = {k: False for k in (*CORE, "all_five", "ready")}
    else:
        one = score(row, result["prediction"])
        if "scores" in result and any(one[k] != result["scores"][k] for k in one):
            raise ValueError("Frozen score mismatch: " + row["file"])
    two = {k: one[k] for k in CORE}
    if relative:
        two["date"] = None
    elif not result.get("parse_failed"):
        md = result.get("month_day") or result["prediction"]["date"][-5:]
        two["date"] = row["date"][-5:] == md
    two["all_core"] = all(two.values())
    two["ready"] = two["all_core"] and all(row[k] != "none" for k in CORE)
    one["all_core"] = all(one[k] for k in CORE)
    return {v: {k: m[k] for k in (*CORE, "all_core", "ready")} for v, m in (("v1", one), ("v2", two))}


def evaluate(rows, records):
    by_file = {x["file"]: x for x in records}
    if len(records) != len(rows) or set(by_file) != {r["file"] for r in rows}:
        raise ValueError("Missing, extra or duplicate predictions")
    out = {}
    for row in rows:
        name = row["file"]
        p = by_file[name]
        if p["kind"] != row["kind"] or ("actual" in p and p["actual"] != {k:row[k] for k in FIELDS}):
            raise ValueError("Labels changed")
        if row["kind"] == "event":
            out[name] = marks(row, p, name in RELATIVE_ONLY)
    return out


def paired(a, b):
    if a.keys() != b.keys():
        raise ValueError("Unpaired inputs")
    wins = sum(a[k]["v2"]["ready"] and not b[k]["v2"]["ready"] for k in a)
    losses = sum(b[k]["v2"]["ready"] and not a[k]["v2"]["ready"] for k in a)
    return dict(vlm_only=wins, ocr_only=losses, n=len(a),
                p=binomtest(wins, wins+losses, .5).pvalue if wins+losses else 1.0)


def rate(values):
    data = [v for v in values if v is not None]
    return f"{sum(data)}/{len(data)} ({sum(data)/len(data):.1%})" if data else "0/0 (N/A)"


def tables(models):
    lines = ["| Model | Source | Title | Date | Start | Venue | All four | Ready |",
             "|---|---|---|---|---|---|---|---|"]
    for model, events in models.items():
        for source in ("All", "team_photos", "internet"):
            group = [m for f,m in events.items() if source == "All" or source in Path(f).parts]
            cells = [" / ".join(rate(m[v][k] for m in group) for v in ("v1","v2"))
                     for k in (*CORE, "all_core", "ready")]
            lines.append("| " + " | ".join([model, source, *cells]) + " |")
    return "\n".join(lines)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    for part in ("val", "test"):
        rows = frozen_split(part)
        models = {p.stem.rsplit("-",1)[0]:evaluate(rows, load(p))
                  for p in sorted(ARCHIVE.glob("*-"+part+".json"))}
        if part == "test" and len(models) != 5:
            raise ValueError("Expected all five archived models")
        if (ROOT/(part+".json")).exists():
            models["VLM"] = evaluate(rows, load(ROOT/(part+".json")))
        stats = {}
        if part == "test" and "VLM" in models:
            stats = paired(models["VLM"], models[BASELINE])
        save(ROOT/(part+"_scores.json"), dict(events=models, mcnemar=stats))
        events = [r for r in rows if r["kind"]=="event"]
        print(part, "relative-only", rate(r["file"] in RELATIVE_ONLY for r in events))
        print(tables(models))
        if stats:
            print(stats)


if __name__ == "__main__":
    main()
