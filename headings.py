"""Rank contiguous heading candidates from the two OCR streams."""
import re
from difflib import SequenceMatcher

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import make_pipeline

from dataset import NONE, f1, tokens
from event_scope import target_post
from extractor import DATE, TIME, usable
from refine import unglue

INTRO = re.compile(r"present(?:s|ed\s*by)?[!:. ]*$|join\s*us\s*for|upcoming\s*event|invites?\s*you|coming\s*soon", re.I)
CREDIT = re.compile(r"hosted\s*by|sponsored|funded|student\s*affairs|organ[iz]+ed\s*by|"
                    r"association|department|university|foundation|corporation|council|board$|club$|fund$", re.I)
CONTACT = re.compile(r"@|https?[:/]|www\.|\.(?:edu|com|org)\b|#\w|follow\b|suggested for you", re.I)
INSTRUCTION = re.compile(r"what\s*to\s*expect|sign\s*up|register|rsvp|scan\s*(?:the|here)|"
                         r"learn\s*more|^(?:come|bring|meet|enjoy|win|join)\s|tickets?\b", re.I)
KIND = re.compile(r"\b(?:fest(?:ival)?|gala|workshop|showcase|keynote|fundraiser|tournament|"
                  r"meeting|night|concert|market|competition|championship|fair|swap|social|"
                  r"panel|seminar|bash|party|reception|lecture|session|yoga|screening|sale|"
                  r"conference|webinar|class|open house|exhibition|break|drive|contest|potluck|forum|gathering)\b", re.I)
WHEN = re.compile(r"\b(?:mon|tue|wed|thu|fri|sat|sun)(?:day|sday|nesday|rsday)?\b|"
                  r"\b(?:tomorrow|noon|tonight)\b|\d{1,2}[/:]\d{1,2}", re.I)
PLACE = re.compile(r"\b(?:room|hall|floor|building|suite|venue|location|street|ave|avenue)\b", re.I)
LINKS = {"an", "and", "of", "for", "the", "with", "at", "in", "on", "to", "by"}
ROOM = re.compile(r"\b(?:room|rm|suite)\s*[:#.]?\s*\d", re.I)
COLLAB = re.compile(r"^[A-Z]{2,6}\s+[A-Z]{2,6}\s+X\s+[A-Z]{2,6}\s+[A-Z]{2,6}$")


def packed(text):
    return "".join(tokens(text))


def clean(text, alternatives, vocab):
    text = text.strip(" |:~@•")
    key = packed(text)
    alt = alternatives.get(key)
    if alt and len(tokens(alt)) > len(tokens(text)) and all(len(t) > 1 for t in tokens(alt)):
        text = alt.strip(" |:~@•")
    text = re.sub(r"(?<=[a-z][a-z])(?=[A-Z][a-z])|(?<=\d{4})(?=[A-Z])", " ", text)
    text = re.sub(r"(?<=[A-Z]{3})(\d)(?=[A-Z]{3})", r" \1 ", text)
    text = re.sub(r"\b(\w{3,})and$", lambda m: m[1]+" and" if m[1].lower() in vocab
                  and m[0].lower() not in vocab else m[0], text)
    return unglue(text, vocab).strip()


def barrier(s):
    return bool(DATE.search(s) or TIME.search(s) or WHEN.search(s)
                or CONTACT.search(s) or INTRO.search(s) or INSTRUCTION.search(s) or ROOM.search(s)
                or re.search(r"\b\d{1,2}\s*(?:jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)\b", s, re.I)
                or re.match(r"^(?:where|when|date|time|location)\s*:", s, re.I))


def linked(a, b):
    h = max(a["h"], b["h"], .001)
    dy = b["y"] - a["y"]
    if abs(dy) < .4*h and b["x"] >= a["x"] + .65*a["w"]:
        return b["x"]-a["x"]-a["w"] < .24
    overlap = min(a["x"]+a["w"], b["x"]+b["w"]) - max(a["x"], b["x"])
    return (0 <= dy <= min(.24, 2.6*h) and overlap > .12*min(a["w"], b["w"])
            and min(a["h"], b["h"]) >= .32*h)


def features(lines, start, stop, peak, engine, other):
    span = lines[start:stop]
    first, last = span[0], span[-1]
    text = " ".join(b["line"] for b in span)
    words = tokens(text)
    heights = [b["h"] for b in span]
    before = lines[start-1] if start else None
    after = lines[stop] if stop < len(lines) else None
    previous = before["text"] if before else ""
    following = after["text"] if after else ""
    return text, {
        "rapid":engine == "rapid", "lines":len(span), "words":len(words), "characters":len(text),
        "top":first["y"], "bottom":last["y"]+last["h"], "rank":start,
        "centre":abs(.5 - (min(b["x"] for b in span)+max(b["x"]+b["w"] for b in span))/2),
        "width":max(b["w"] for b in span), "height":max(heights),
        "relative":max(heights)/peak, "smallest":min(heights)/peak,
        "size_ratio":min(heights)/max(heights), "confidence":min(b["conf"] for b in span),
        "avg_confidence":sum(b["conf"] for b in span)/len(span),
        "above":before["h"]/first["h"] if before else 0,
        "below":after["h"]/last["h"] if after else 0,
        "first":not start, "last":after is None,
        "continues":bool(after and linked(last, after) and not barrier(following)),
        "follows":bool(before and linked(before, first) and not barrier(previous)),
        "next_schedule":bool(WHEN.search(following) or DATE.search(following) or TIME.search(following)),
        "introduced":bool(INTRO.search(previous)), "before_intro":bool(INTRO.search(following)),
        "credit":bool(CREDIT.search(text)), "place":bool(PLACE.search(text)),
        "category":bool(KIND.search(text)), "ends_category":bool(KIND.search(words[-1])),
        "incomplete":words[-1] in LINKS, "starts_link":words[0] in LINKS,
        "upper":text.isupper(), "digits":any(c.isdigit() for c in text),
        "other_engine":packed(text) in other, "punctuation":bool(re.search(r"[,;:!?]", text)),
        "acronym":len(words)==1 and text.isupper() and len(text)<=5,
    }


def candidates(pair, vocab):
    streams = {k: [b for b in usable(boxes) if b["conf"] >= .53 and b["h"] > 0]
               for k, boxes in target_post(pair).items()}
    for engine, other in (("rapid", "tess"), ("tess", "rapid")):
        raw = streams[engine]
        if not raw:
            continue
        alternatives = {packed(b["text"]):b["text"] for b in streams[other] if b["conf"] >= .78}
        corroboration = packed(" ".join(b["text"] for b in streams[other]))
        lines = [dict(b, line=clean(b["text"], alternatives, vocab)) for b in raw]
        peak = max(b["h"] for b in lines)
        for i, b in enumerate(lines):
            if b["y"] > .82:
                continue
            for j in range(i, min(i+6, len(lines))):
                line = lines[j]
                if (not line["line"] or barrier(line["line"]) or not tokens(line["line"])
                        or line["text"].lstrip().startswith(("@", "#"))
                        or (j > i and not linked(lines[j-1], line))):
                    break
                text, x = features(lines, i, j+1, peak, engine, corroboration)
                if len(text) > 95:
                    break
                if len(packed(text)) >= 3 and any(c.isalpha() for c in text):
                    prefix = (j > i and re.fullmatch(r"[A-Z]{2,6}", b["line"])
                              and b["line"].lower() not in LINKS
                              and b["h"] < .6*lines[i+1]["h"])
                    yield text, x, bool(prefix)


def fit_titles(train):
    if any(r["split"] != "train" for r, _ in train):
        raise ValueError("Only training examples may teach heading layout")
    events = [(r, pair) for r, pair in train if r["kind"] == "event" and r["title"] != NONE]
    vocab = LINKS | {w for r, _ in events for w in tokens(r["title"]) if w.isalpha() and len(w)>1}
    x, y, weights = [], [], []
    for r, pair in events:
        gold = r["title"]
        options = list(candidates(pair, vocab))
        for text, values, _ in options:
            similarity = SequenceMatcher(None, packed(gold), packed(text)).ratio()
            target = .55*similarity + .45*f1(gold, text)
            x.append(values)
            y.append(target)
            weights.append((1 + 3*target**2) / len(options)**.5)
    if not x:
        raise ValueError("No usable training headings")
    ranker = make_pipeline(DictVectorizer(sparse=False), ExtraTreesRegressor(
        n_estimators=100, min_samples_leaf=2, random_state=441))
    ranker.fit(x, y, extratreesregressor__sample_weight=weights)
    return dict(ranker=ranker, vocab=vocab, examples=len(events), spans=len(x))


def context_adjustment(text, initial, location):
    words = tokens(text)
    adjustment = 0.
    place = [w for w in tokens(location) if w != "at"]
    if len(place) >= 2 and len(words) > len(place):
        if words[-len(place):] == place and words[-len(place)-1] not in LINKS:
            adjustment -= .32
    if (len(words) > 1 and packed(initial) == packed(text)
            and not CREDIT.search(text) and not PLACE.search(text)):
        adjustment += .10
    if len(words) >= 3 and words[-1] in words[:-1]:
        adjustment -= .09
    if len(words) >= 2 and COLLAB.match(text):
        adjustment -= .2
    return adjustment


def select_title(model, pair, initial, *, boundaries=True, location=None):
    options = list(candidates(pair, model["vocab"]))
    if not options:
        return initial
    scores = model["ranker"].predict([x for _, x, _ in options])
    if boundaries:
        for i, (text, x, prefix) in enumerate(options):
            scores[i] += (.08*(x["other_engine"] and x["words"] > 1) + .07*x["ends_category"]
                          + .07*x["introduced"] + .04*x["next_schedule"]
                          - .28*x["incomplete"] - .20*x["credit"]
                          - .14*x["before_intro"] - .08*x["acronym"])
            if x["introduced"] and x["next_schedule"] and x["other_engine"]:
                scores[i] += .14
            if tokens(text) == tokens(initial) and x["other_engine"]:
                scores[i] += .09
            if location is not None:
                scores[i] += context_adjustment(text, initial, location) - .20*prefix
    best = int(scores.argmax())
    text = options[best][0]
    if (location is not None and KIND.fullmatch(text) and 2 <= len(tokens(initial)) <= 5
            and tokens(initial)[-1] == tokens(text)[-1]
            and not (barrier(initial) or CREDIT.search(initial))):
        return initial
    return text if scores[best] >= .35 else initial


def extract(model, pair, previous):
    if model["title_mode"] == "baseline":
        return previous
    name = select_title(model["titles"], pair, previous["title"],
                        boundaries=model["title_mode"] != "ranked",
                        location=previous["location"] if model["title_mode"] == "context" else None)
    return dict(previous, title=name.strip(" \\|") or NONE)
