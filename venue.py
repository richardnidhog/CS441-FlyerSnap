"""Training-only line roles and spatial corrections to the combined OCR venue."""
import hashlib
import re
from collections import defaultdict

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from dataset import NONE, read_csv, tokens
from extractor import DATE, VENUE, usable
from refine import CLOCK, SITE, STREET, clean_line, refined_predict, unglue
from reviewed import focus

SPONSOR = re.compile(r"hosted\s*by|sponsored|presents|supported\s*by|student\s*affairs|funded|organ[iz]+ed\s*by|board\b|\.edu|\.com", re.I)
ROOM = re.compile(r"\b(?:room|rm|suite)\.?\s*#?(?=\s|\d)\s*(\d+[A-Z0-9]*(?:/\d+[A-Z0-9]*)?|[A-Z])\b", re.I)
UNIT = re.compile(r"\b(?:room|rm|suite|basement|lobby|[a-z]-rooms|ballroom|floor)\b", re.I)
STREET_NUMBER = re.compile(r"\b\d{2,5}\s*[NSEW]\.?\s+(?:\d|[a-z])", re.I)
TRAILING_TIME = re.compile(r"\s+\d{1,2}(?::\d\d)?\s*[ap]m?\s*[-–]\s*\d{1,2}(?::\d\d)?\s*[ap]m?\s*$", re.I)
PLACE = re.compile(r"^(?:hall|building|auditorium|plaza|theat(?:er|re)|arena|library|center|gallery)$", re.I)
DESCRIPTORS = set("main floor of the on at in east west north south lab hall center union library basement lobby plaza courtyard cafe auditorium entrance quad".split())


def compact(s):
    return "".join(tokens(s))


def training_roles(examples):
    by_hash = defaultdict(dict)
    for label in read_csv("venue_spans.csv"):
        table = by_hash[label["sha256"]]
        idx = int(label["index"])
        if idx in table or label["role"] not in {"building", "room", "address", "sponsor"}:
            raise ValueError("Invalid or duplicated line annotation")
        table[idx] = label
    result = {}
    for row, pair in examples:
        if row["split"] != "train":
            raise ValueError("Line annotation outside training")
        raw = pair["rapid"]
        labels = by_hash.pop(row["sha256"], {})
        for i, entry in labels.items():
            if not 0 <= i < len(raw) or hashlib.sha256(raw[i]["text"].encode()).hexdigest() != entry["text_sha256"]:
                raise ValueError("RapidOCR span changed for " + row["file"])
        tagged = [dict(b, role=labels[i]["role"] if i in labels else "other")
                  for i, b in enumerate(raw)]
        result[row["sha256"]] = [b["role"] for b in usable(focus(row, tagged))]
    if by_hash:
        raise ValueError("Annotations do not match the training partition")
    return result


def adjacent(a, b):
    dy = b["y"] - a["y"]
    overlap = min(a["x"]+a["w"], b["x"]+b["w"]) - max(a["x"], b["x"])
    return (0 < dy <= min(.095, 2.8*max(a["h"], b["h"]))
            and overlap > .45*min(a["w"], b["w"]))


def features(boxes, i):
    b = boxes[i]
    s = b["text"]
    neighbours = boxes[max(0, i-2):i] + boxes[i+1:i+3]
    return dict(y=b["y"], x=b["x"], height=b["h"]*10, width=b["w"], conf=b["conf"],
                caps=s.isupper(), size=len(s)/25, digits=bool(re.search(r"\d{2,}", s)),
                at="@" in s, location=bool(VENUE.search(s) or SITE.search(s)),
                unit=bool(UNIT.search(s) or ROOM.search(s)), street=bool(STREET.search(s)),
                directional=bool(STREET_NUMBER.search(s)), sponsor=bool(SPONSOR.search(s)),
                date=bool(DATE.search(s)), clock=bool(CLOCK.search(s)),
                after_clock=any(CLOCK.search(q["text"]) for q in boxes[max(0, i-2):i]),
                near_date=any(DATE.search(q["text"]) for q in neighbours),
                has_next=i+1 < len(boxes) and adjacent(b, boxes[i+1]),
                has_prev=i > 0 and adjacent(boxes[i-1], b),
                **{"word="+w: .5 for w in tokens(s) if w.isalpha()})


def fit_roles(data, roles):
    x, y = [], []
    for r, pair in data:
        if r["split"] != "train":
            raise ValueError("Role fitting requires training examples")
        boxes = usable(pair["rapid"])
        labels = roles[r["sha256"]]
        if len(labels) != len(boxes):
            raise ValueError("Line alignment changed")
        x.extend(features(boxes, i) for i in range(len(boxes)))
        y.extend(labels)
    return make_pipeline(DictVectorizer(), LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=441)).fit(x, y)


def normalize(s):
    s = TRAILING_TIME.sub("", s)
    s = re.sub(r"\b(\d{2,5})\s*([NSEW])\.?\s*(?=\d+(?:st|nd|rd|th)\b|\d+(?:st|nd|rd|th)(?:st|ave|rd))",
               r"\1 \2 ", s, flags=re.I)
    s = re.sub(r"(\d+(?:st|nd|rd|th))(?=street\b|st\b|ave\b|rd\b)", r"\1 ", s, flags=re.I)
    s = re.sub(r"\b(\d{2,5})([NSEW])\.\s*(?=[a-z])", r"\1 \2 ", s, flags=re.I)
    s = re.sub(r"(\d+(?:st|nd|rd|th))\s*floor(?=[A-Z]|\b)", r"\1 Floor ", s, flags=re.I)
    if STREET.search(s):
        s = re.sub(r"^(\d{2,5})(?=[a-z]{3})", r"\1 ", s, flags=re.I)
    s = re.sub(r"(?<=[a-z])(?=[A-Z][a-z])", " ", s)
    s = re.sub(r"(?<=[a-z])(?=\d{2,}\b)", " ", s)
    return s.strip(" ,|")


def repair(model, pair, original, sponsors=True, rooms=True):
    boxes = usable(pair["rapid"])
    if not boxes:
        return original
    classifier = model["roles"]
    probs = classifier.predict_proba([features(boxes, i) for i in range(len(boxes))])
    scores = [dict(zip(classifier.classes_, p)) for p in probs]
    other = {compact(b["text"]): b["text"] for b in usable(pair["tess"])}
    words = model["venues"]["words"] | DESCRIPTORS
    parts = []
    for box in boxes:
        s = box["text"]
        alt = other.get(compact(s), "")
        if " " not in s and " " in alt and all(len(t) > 1 for t in tokens(alt)):
            s = alt
        parts.append(normalize(unglue(clean_line(s), words)))

    def sponsor(i):
        return sponsors and (SPONSOR.search(parts[i]) or scores[i]["sponsor"] > .78)

    result = normalize(unglue(original, words))
    suspect = result == NONE or len(result) > 60 or bool(
        sponsors and SPONSOR.search(result) and not ROOM.search(result))
    for i, s in enumerate(parts):
        if sponsor(i) or not s:
            continue
        raw = boxes[i]["text"]
        if "@" in raw and CLOCK.search(raw.partition("@")[0]):
            value = raw.partition("@")[2].strip()
            value = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", value)
            if value and len(value) <= 45 and (suspect or result.lower().endswith(" at " + value.lower())):
                return normalize(value)
        if suspect and scores[i]["room"] > .65 and re.fullmatch(r"[A-Z]{2,6}\d{3,4}", s):
            return re.sub(r"(?<=\D)(?=\d)", " ", s)
        if compact(s) == "the" + compact(result) and scores[i]["building"] > .55:
            return s
        for j in range(i-1, max(-1, i-4), -1):
            if not adjacent(boxes[j], boxes[i]):
                continue
            name = parts[j]
            if (sponsor(j) or not name or len(name) > 55 or CLOCK.search(name)
                    or DATE.search(name) or re.search(r"[$!]", name)):
                break
            if (rooms and (ROOM.match(s) or UNIT.fullmatch(s)) and len(s) < 24
                    and (VENUE.search(name) or scores[j]["building"] > .65)
                    and not ROOM.search(name) and compact(result) in {compact(name), compact(s)}):
                return name + " " + s
            if (PLACE.fullmatch(s) and scores[i]["building"] > .5
                    and (compact(result) == compact(s) or suspect)
                    and name.isalpha()):
                return name + " " + s
            if (STREET.search(s) and re.match(r"^\d{2,5}\b", s)
                    and compact(result) == compact(s) and scores[i]["address"] > .65
                    and 2 <= len(tokens(name)) <= 5 and not re.search(r"\d", name)):
                return name + " " + s
            break
    if not suspect:
        return result
    for i, s in enumerate(parts):
        if not s or sponsor(i):
            continue
        if not STREET_NUMBER.search(s) or not STREET.search(s):
            continue
        if i and adjacent(boxes[i-1], boxes[i]) and not sponsor(i-1):
            name = parts[i-1]
            if (2 <= len(tokens(name)) <= 6 and not re.search(r"[\d@$!]", name)
                    and not DATE.search(name) and (scores[i-1]["building"] > .25
                    or scores[i]["address"] > .5 or SITE.search(name))):
                return name + " " + s
        return s
    if sponsors and result != NONE:
        for i, part in enumerate(parts):
            if (compact(part) == compact(result) and sponsor(i)
                    and SPONSOR.search(part) and not ROOM.search(part)):
                return NONE
    return result


def venue_predict(model, pair, capture, sponsors=True, rooms=True):
    fields, probability = refined_predict(model, pair, capture)
    fields["location"] = repair(model, pair, fields["location"], sponsors, rooms)
    return fields, probability
