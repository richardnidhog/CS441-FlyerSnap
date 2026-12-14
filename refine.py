"""Optional second pass over the two OCR streams, trained on development labels."""
import re
from difflib import SequenceMatcher
from datetime import date
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from dataset import NONE, tokens
from extractor import (DATE, DAY, MONTH, SKIP, VENUE, event_date, start, usable,
                       predict as base_predict)

SITE = re.compile(r"basement|lobby|quad|plaza|park\b|arena|auditorium|suite|theater|chapel|courts|field[s]?\b|building|conference|kitchen|annex|mansion|classroom|stadium",re.I)
STREET = re.compile(r"\b(?:ave|avenue|st|street|drive|dr|rd|road|blvd|pike|lane|pl|way)\b",re.I)
PREFIX = re.compile(r"^(?:where\s*[:\-]|location\s*[:\-]|in |at |@)\s*",re.I)
CLOCK = re.compile(r"\b\d{1,2}(?::\d\d)?\s*[AP]M\b",re.I)


def revised_date(s, capture):
    s = re.sub(MONTH + r"[\s.,]*([0-3])O(?=\b|th|st)",r"\1 \g<2>0",s,flags=re.I)
    s = re.sub(MONTH + r"\s*(\d\d)(20\d\d)\b",r"\1 \2, \3",s,flags=re.I)
    num = re.search(r"(?<![\d/])(1[0-2]|0?[1-9])([/.])([0-3]?\d)(?:\2((?:20)?\d\d))?(?![\d/])",s)
    if num and (num[2]=='/' or num[4]) and (num[4] or capture):
        month,_,day,year = num.groups()
        if year:
            try:
                return date(int(year[-2:])+2000,int(month),int(day)).isoformat()
            except ValueError:
                return NONE
        import calendar
        s = s[:num.start()]+calendar.month_name[int(month)]+" "+day
    return event_date(s,capture)


def revised_time(s):
    s = re.sub(r"(?i)(st|nd|rd|th)\.(?=\d)",r"\1 ",s)
    s = re.sub(r"(?i)(?<=\d)([ap])\b(?!\.)",r"\1m",s)
    s = re.sub(r"(?i)(?<=\d)\s+to\s+(?=\d)", "-", s)
    s = re.sub(r"(?i)\b([1-9])00\s*([ap])m\b",r"\1:00\2m",s)
    return start(s)


def clean_line(s):
    s = re.sub(r"(?<=[a-z])(?=[A-Z][a-z])"," ",s)
    s = re.sub(r"(?<=\d)(?=[A-Z][a-z])"," ",s)
    s = re.sub(r"(?i)\b(ro[o0]m|rm|suite)(?=#?\d)",r"\1 ",s)
    if "@" in s and (start(s)!=NONE or DATE.search(s)):
        s = s.partition("@")[2]
    elif "|" in s and start(s.partition("|")[0])!=NONE:
        s = s.partition("|")[2]
    return PREFIX.sub("",s).strip(" .,|")


def venue_candidates(raw, other, backend):
    boxes = [b for b in usable(raw) if len("".join(tokens(b["text"])))>=2]
    corroboration = "".join(tokens(" ".join(q["text"] for q in other)))
    for i, b in enumerate(boxes):
        parts = []
        for j in range(i,min(i+3,len(boxes))):
            end = boxes[j]
            if j>i and end["y"]-boxes[j-1]["y"] > .09:
                break
            line = clean_line(end["text"])
            if not line or len(line)>90 or DATE.search(line) or CLOCK.search(line):
                break
            parts.append(line)
            s = " ".join(parts)
            if not re.search("[a-z]",s,re.I):
                continue
            context = " ".join(q["text"] for q in boxes[max(0,i-3):i]+boxes[j+1:j+3])
            features = {
                "backend":backend, "lines":j-i,"y":b["y"], "height":10*b["h"],
                "width":b["w"], "confidence":b["conf"], "length":len(s)/30,
                "hint":bool(VENUE.search(s)), "place":bool(SITE.search(s)),
                "address":bool(STREET.search(s)), "digits":bool(re.search(r"\d",s)),
                "number":bool(re.search(r"\d{3,}",s)), "uppercase":s.isupper(),
                "heading":bool(PREFIX.match(b["text"])), "at":"@" in b["text"],
                "near_time":bool(CLOCK.search(context)), "near_date":bool(DATE.search(context)),
                "rs":bool(re.search(r"sign up|rsvp|free|register|https|\.com|\.edu|join|follow|sponsor|funded|hosted|present|\$|!|doors",s,re.I)),
                "agreement":"".join(tokens(s)) in corroboration,
                "span":end["y"]-b["y"], "ending_venue":bool(VENUE.search(line) or SITE.search(line)),
                "specific":bool(re.search(r"\b(rm|room|suite|floor|building)\b",line,re.I)),
                "time":start(s)!=NONE
            }
            yield s,features


def candidates(pair):
    for backend,other in (("rapid","tess"),("tess","rapid")):
        yield from venue_candidates(pair[backend],pair[other],backend)


def fit_venues(train):
    x,y=[],[]
    for r,pair in train:
        if r["kind"] not in ("event","recurring"):
            continue
        gold = "".join(tokens(r["location"]))
        for s,features in candidates(pair):
            value = "".join(tokens(s))
            x.append(features)
            y.append(gold!=NONE and SequenceMatcher(None,value,gold).ratio()>=.84)
    estimator=make_pipeline(DictVectorizer(),LogisticRegression(class_weight="balanced",max_iter=1000,C=1))
    vocab={w for r,_ in train for w in tokens(r["location"]) if w.isalpha() and w!=NONE}
    return {"estimator":estimator.fit(x,y),"words":vocab}


def unglue(text,words):
    def split(match):
        s=match[0]
        parts={0:[]}
        for end in range(1,len(s)+1):
            for i in range(end):
                part=s[i:end].lower()
                if i in parts and part in words and (len(part)>1 or end==len(s)):
                    parts[end]=parts[i]+[s[i:end]]
                    break
        return " ".join(parts.get(len(s),[s]))
    return re.sub("[A-Z]{6,}",split,text)


def venue_choice(initial, candidate, confidence, pair, words):
    if initial!=NONE:
        s=unglue(clean_line(initial),words)
        if VENUE.search(s) or STREET.search(s) or SITE.search(s):
            return s
    for box in usable(pair["rapid"]):
        s=box["text"]
        if re.match(r"^(?:at\s+|location\s*:)",s,re.I) and not (DATE.search(s) or start(s)!=NONE):
            value=clean_line(s)
            if 3<=len(value)<=65:
                return unglue(value,words)
    if confidence<.70 or re.search(r"\b20\d\d\b",candidate):
        return NONE
    s=re.sub(r"\s+@\s+"," at ",candidate).strip("! ")
    if re.search(r"\bat\b",s,re.I) and not "@" in candidate:
        s=re.split(r"\bat\b",s,flags=re.I)[-1].strip()
    if not (VENUE.search(s) or SITE.search(s) or STREET.search(s) or re.search(r"\d{2,}",s)):
        return NONE
    return unglue(s,words)


def refined_predict(model,pair,capture):
    out,prob=base_predict(model,pair["rapid"],capture)
    fallback,_=base_predict(model["other_model"],pair["tess"],capture)
    spans=list(candidates(pair))
    candidate,confidence=NONE,0
    if spans:
        scores=model["venues"]["estimator"].predict_proba([x for _,x in spans])[:,1]
        idx=int(scores.argmax())
        candidate,confidence=spans[idx][0],scores[idx]
    out["location"]=venue_choice(out["location"],candidate,confidence,pair,model["venues"]["words"])
    for box in usable(pair["rapid"]):
        if re.search(r"(?i)(st|nd|rd|th)\.\d",box["text"]) and not SKIP.search(box["text"]):
            corrected=revised_time(box["text"])
            if corrected!=NONE:
                out["start_time"]=corrected
                break
    for field,func in (("date",lambda s:revised_date(s,capture)),("start_time",revised_time)):
        if out[field]!=NONE:
            continue
        for box in usable(pair["rapid"])+usable(pair["tess"]):
            if not SKIP.search(box["text"]):
                value=func(box["text"])
                if value!=NONE:
                    out[field]=value
                    break
        if out[field]==NONE:
            out[field]=fallback[field]
    if out["title"]==NONE:
        out["title"]=fallback["title"]
    text=" ".join(b["text"] for b in usable(pair["rapid"])+usable(pair["tess"]))
    if out["free"]==NONE and not re.search("suggested|or bring|non.student",text,re.I):
        if re.search(r"\$\s*[1-9]\d*\s*(?:entry\s*)?fee\b",text,re.I):
            out["free"]="no"
        elif re.search(r"\bfree\s*(entry|admission)\b",text,re.I):
            out["free"]="yes"
    return out,prob
