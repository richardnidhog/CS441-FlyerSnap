"""Local hybrid baseline. No file IDs, dates of collection as features, or split hints."""
import re
import calendar
from datetime import date, timedelta
from difflib import SequenceMatcher
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from dataset import NONE, tokens

MONTH = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
DAY = r"([0-3]?\d)(?!\d)(?:st|nd|rd|th)?"
DATE = re.compile(MONTH + r"[ .,]*" + DAY + r"(?:[ ,]+(20\d\d))?", re.I)
VENUE = re.compile(r"hall|room|rm\s*\d|library|bldg|building|center|centre|theat|union|commons|street|floor|studio|lab\b|laboratory|cafe|gallery|lounge|museum|auditorium|gym|online|zoom|virtual|ymca|^@|^location", re.I)
SKIP = re.compile(r"deadline|apply by|rsvp by|register by|doors open", re.I)
TIME = re.compile(r"(?<![\d:.])([01]?\d|2[0-3])(?:[:.]([0-5]\d))?\s*(?:([ap])\.?\s*m\.?|[-–—]\s*(\d{1,2})(?:[:.]\d{2})?\s*([ap])\.?\s*m\.?)", re.I)


def event_date(text, capture):
    ref = date.fromisoformat(capture) if capture else None
    text = re.sub(MONTH+r"\s*"+DAY+r"\s*[-–]\s*\d{1,2},?\s+(20\d\d)",r"\1 \2 \3",text,flags=re.I)
    match = DATE.search(text)
    if match:
        month, day, year = match.groups()
    else:
        rev = re.search(r"\b"+DAY+r"\s+"+MONTH+r"(?:[ ,]+(20\d\d))?", text, re.I)
        if rev:
            day, month, year = rev.groups()
        else:
            num = re.search(r"\b(1[0-2]|0?[1-9])/([0-3]?\d)/(20\d\d)\b", text)
            if num:
                month, day, year = num.groups()
            elif ref:
                rel = re.search(r"\bthis (monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", text, re.I)
                if rel:
                    delta = (list(calendar.day_name).index(rel[1].title()) - ref.weekday()) % 7
                    return (ref + timedelta(days=delta)).isoformat()
                if re.search(r"\btomorrow\b", text, re.I):
                    return (ref + timedelta(days=1)).isoformat()
                return NONE
            else:
                return NONE
    m = int(month) if month.isdigit() else list(calendar.month_abbr).index(month[:3].title())
    if not year and not ref:
        return NONE
    try:
        years = [int(year)] if year else [ref.year-1, ref.year, ref.year+1]
        choices = [date(y,m,int(day)) for y in years if 1 <= int(day) <= calendar.monthrange(y,m)[1]]
        selected = min(choices, key=lambda d: abs((d-ref).days) if ref else 0)
        if not year:
            weekday = re.search(r"\b(mon|tue|wed|thu|fri|sat|sun)[a-z]*[,. ]*$", text[:(match or rev).start()], re.I)
            if weekday and weekday[1].lower() != selected.strftime("%a").lower():
                return NONE
        return selected.isoformat()
    except ValueError:
        return NONE


def start(text):
    text = re.sub(r"(?<=\d)[Il](?=[:.]\d{2})", "1", text)
    if re.search(r"\bnoon\b", text, re.I):
        return "12:00"
    match = TIME.search(text)
    if match:
        h, minute, ampm, end, suffix = match.groups()
        h = int(h)
        if not 1 <= h <= 12:
            return NONE
        pm = (ampm or suffix).lower() == "p"
        if end and h % 12 > int(end) % 12:
            pm = not pm
        return f"{h%12+12*pm:02d}:{minute or '00'}"
    military = re.search(r"\b(1[3-9]|2[0-3]|00):([0-5]\d)\b", text)
    return military[0] if military else NONE


def admission(text):
    if re.search(r"\bor bring\b|suggested donation", text, re.I):
        return NONE
    yes = re.search(r"\b(free (admission|entry|event)|admission is free|free to attend|no admission fee)\b", text, re.I)
    no = re.search(r"(admission|ticket[s]?|entry|entrance fee)\s*[:=]?\s*\$\s*[1-9]|\$[1-9]\d*\s+(admission|entrance fee|entry)", text, re.I)
    return NONE if bool(yes) == bool(no) else ("yes" if yes else "no")


def usable(boxes):
    return [b for b in boxes if b["conf"] >= .35 and tokens(b["text"])]


def parse(boxes, capture):
    items = [b["text"] for b in boxes if not SKIP.search(b["text"])]
    dates, times = [], []
    for i, item in enumerate(items):
        s = item
        if re.fullmatch(MONTH, item, re.I):
            for j in (i+1,i-1,i+2,i-2):
                if 0 <= j < len(items) and re.fullmatch(DAY,items[j],re.I):
                    s += " " + items[j]
                    break
        d = event_date(s, capture)
        t = start(s)
        if d != NONE:
            dates.append(d)
        if t != NONE:
            times.append(t)
    return {"date":dates[0] if dates else NONE, "start_time":times[0] if times else NONE,
            "free":admission(" ".join(items))}


def scope_features(boxes, parsed):
    s = " ".join(b["text"] for b in boxes).lower()
    return {"date":parsed["date"] != NONE, "time":parsed["start_time"] != NONE,
            "month":bool(re.search(MONTH+r"[\s.,]*\d",s)), "num_dates":min(3,len(DATE.findall(s))),
            "lines":min(1,len(boxes)/40), "venue":bool(VENUE.search(s)),
            **{word:word in s for word in ("course","semester","credit","spring","fall","study","tuesdays","every ","research","participants","register","join","workshop","event","pm","rsvp","class","meeting","deadline","apply","weekly","thursdays")}}


def features(boxes, i):
    b = boxes[i]
    s = b["text"]
    near = boxes[max(0,i-2):i]+boxes[i+1:i+3]
    return {"x":b["x"], "y":b["y"]*2, "width":b["w"], "height":b["h"]*10,
            "relative":b["h"]/max(.001,max(q["h"] for q in boxes))*2, "conf":b["conf"],
            "rank":i/len(boxes), "len":min(len(s),70)/30, "digit":bool(re.search(r"\d",s)),
            "upper":s.isupper(), "venue":bool(VENUE.search(s)), "address":bool(re.search(r"\d{3,4}",s)),
            "near_time":any(start(q["text"])!=NONE for q in near),
            "near_date":any(DATE.search(q["text"]) for q in near),
            "when":bool(DATE.search(s)) or start(s)!=NONE,
            "contact":bool(re.search(r"\.edu|\.com|https|[a-z]@|sign up|present|join us|registration",s,re.I)),
            **{"word="+w:0.4 for w in tokens(s)}}


def aligned(text, value):
    """Weak line supervision from the training transcription only."""
    if value == NONE:
        return False
    a, b = ["".join(tokens(t)) for t in (text, value)]
    if len(a)<3:
        return False
    overlap = SequenceMatcher(None,a,b).find_longest_match().size
    return a in b or (len(b)>=4 and b in a) or (overlap>=4 and overlap>=.72*len(a))


def train(examples, c):
    x, y, scope, kinds = [], [], [], []
    for r, boxes in examples:
        boxes = usable(boxes)
        scope.append(scope_features(boxes, parse(boxes, r["capture"])))
        kinds.append(int(r["kind"]=="event"))
        if r["kind"] in ("event","recurring"):
            for i,b in enumerate(boxes):
                x.append(features(boxes,i))
                y.append(next((k for k in ("location","title") if aligned(b["text"],r[k])), "other"))
    def fit(data, labels):
        return make_pipeline(DictVectorizer(), LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=441)).fit(data,labels)
    return {"scope":fit(scope,kinds), "fields":fit(x,y), "support":{k:y.count(k) for k in set(y)}}


def assemble(boxes, scores, k):
    """Join adjacent lines, preserving room identifiers and excluding dates."""
    def temporal(s):
        return bool(DATE.search(s) or start(s)!=NONE or re.fullmatch(r"20\d\d|"+DAY,s,re.I))

    anchor = int(scores.argmax())
    if scores[anchor] < .5:
        return NONE
    idx = [anchor]
    for direction in (-1,1):
        for d in (1,2,3):
            j = anchor + direction*d
            if not 0 <= j < len(boxes) or len(idx)>=4:
                break
            line = boxes[j]
            s = line["text"]
            if temporal(s):
                break
            other = boxes[j-direction]
            first, second = (line,other) if direction==-1 else (other,line)
            ratio = line["h"]/max(.001,other["h"])
            close = second["y"]-first["y"] < 2.2*max(first["h"],second["h"])
            headline = k=="title" and .60 < ratio < 1.65 and close and (
                scores[j]>.25 or (s.isupper() and other["text"].isupper()) or
                abs(line["y"]-other["y"]) < line["h"]*.4)
            building = k=="location" and close and re.match(r"^(building|hall|center|library|theatre)\b",second["text"],re.I)
            if not (headline or building or scores[j]>=.48):
                break
            idx.append(j)
    s = " ".join(boxes[i]["text"].strip() for i in sorted(idx))
    if k=="location":
        if "@" in s and start(s)!=NONE:
            s = s.split("@")[-1].strip()
        elif temporal(s) and not VENUE.search(s):
            return NONE
        if re.match(r"^(rm|room)\s*#?\d",s,re.I):
            venues = [q["text"] for q in boxes if re.search(r"\b(hall|library|building|center)$",q["text"],re.I)]
            if len(venues)==1:
                s = venues[0]+" "+s
        s = re.sub(r"^(?:location\s*:|where\s*:|at |in |visit |@)\s*", "", s, flags=re.I)
        s = re.sub(r"([A-Za-z])(\d{2,})", r"\1 \2", s)
        if re.search(r"\bvirtual\b",s,re.I) and not re.search(r"zoom|room|hall",s,re.I):
            return "Virtual"
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z][a-z])"," ",s).strip() or NONE


def predict(model, raw, capture):
    boxes = usable(raw)
    out = parse(boxes,capture)
    probability = float(model["scope"].predict_proba([scope_features(boxes,out)])[0,1])
    out.update(title=NONE,location=NONE)
    if not boxes:
        return out, 0.
    classifier = model["fields"]
    proba = classifier.predict_proba([features(boxes,i) for i in range(len(boxes))])
    for k in ("title","location"):
        scores = proba[:,list(classifier.classes_).index(k)]
        out[k] = assemble(boxes,scores,k)
    return out, probability
