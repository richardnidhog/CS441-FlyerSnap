"""Keep the running lab record in the technical handover."""
from datetime import datetime
from pathlib import Path
import os
import sys

DOC = Path(__file__).resolve().parent / "Doc/FlyerSnap-Technical-Handover.md"


def log(message):
    target = DOC if DOC.is_file() else DOC.parents[1] / "work" / "progress.log"
    target.parent.mkdir(exist_ok=True)
    with target.open("a", encoding="utf8") as f:
        f.write(f"\n- {datetime.now().astimezone().isoformat(timespec='seconds')} · {message}\n")
    print(message, flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit('Usage: python progress.py M1 "In progress" "Description and evidence"')
    _, milestone, state, *message = sys.argv
    if not DOC.is_file():
        log(f"{milestone} {state}. {' '.join(message)}")
        sys.exit(0)
    content = DOC.read_text(encoding="utf8")
    rows = content.splitlines()
    i = next(i for i, row in enumerate(rows) if row.startswith(f"| {milestone} |"))
    cells = rows[i].split("|")
    cells[2] = f" {state} "
    rows[i] = "|".join(cells)
    tmp = DOC.with_suffix(".tmp")
    tmp.write_text("\n".join(rows) + "\n", encoding="utf8")
    os.replace(tmp, DOC)
    log(f"{milestone} {state}. {' '.join(message)}")
