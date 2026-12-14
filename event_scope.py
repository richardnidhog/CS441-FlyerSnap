"""Extract event-scope evidence from OCR without filenames or reference labels."""
import re

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from dataset import NONE, tokens
from extractor import DATE, MONTH, VENUE, parse, scope_features, usable
from refine import SITE, STREET, revised_date
from venue import venue_predict

WEEKDAY = r"(?:mon|tues?|wed(?:nes)?|thu(?:rs)?|fri|sat(?:ur)?|sun)(?:day)?"
RECURS = re.compile(r"every\s*(?:other\s*)?" + WEEKDAY +
                    r"|other\s*" + WEEKDAY + r"\s*every\b|\b" + WEEKDAY +
                    r"s\b|(?:daily|regular|opening|library|dining|business|study\s*space)\s*hours|every\s*week")
SERVICE = re.compile(r"pre[\s-]*order.{0,25}pick[\s-]*up|mobile[\s-]*order|"
                     r"(?:daily|ongoing|regular)\s*(?:grab[\s-]*and[\s-]*go|pick[\s-]*up|service)|"
                     r"call\s*for\s*(?:vendors|submissions)|now\s*hiring|recruiting\s*(?:for\s*)?team\s*members|"
                     r"(?:last\s*day\s*to|deadline\s*to)\s*submit|"
                     r"research.{0,22}study.{0,250}(?:compensation|participants?\s*wanted)")
APPOINTMENT = re.compile(r"by\s*appointment|(?:limited|book|reserve|select|choose).{0,35}time\s*slots?|time\s*slots?\s*available")
DATE_LIST = re.compile(MONTH + r"[ .]*\d{1,2}(?:st|nd|rd|th)?\s*(?:[+&]|,\s*\d{1,2}\s*&)\s*\d{1,2}(?:st|nd|rd|th)?\b")
DATE_SPAN = re.compile(r"\d(?:st|nd|rd|th)?\s*(?:[-–—]|to|through|until)\s*" + MONTH + r"\s*\d")
NUM_DATE = re.compile(r"(?<![\da-z/])(1[0-2]|0?[1-9])/(0?[1-9]|[12]\d|3[01])(?![\d/:])")
CLOCK = re.compile(r"(?<!\d)(?:1[0-2]|0?[1-9])(?:[:.][0-5]\d)?\s*[ap]\.?\s*m?\.?(?![a-z])|\bnoon\b")
RANGE = re.compile(r"(?<!\d)\d{1,2}(?:[:.]\d\d)?\s*(?:[ap]\.?\s*m?\.?)?\s*[-–—]\s*(?:\d{1,2}(?:[:.]\d\d)?\s*[ap]\.?\s*m?\.?|noon)(?![a-z])")
EXCLUDE_TIME = re.compile(r"d[o0]{2}rs|deadline|register\s*by|rsvp\s*by|apply\s*by|check[\s-]*in")
FOOD = re.compile(r"snacks?|food|slices?|coffee|refreshments?|cookies?|drinks?|boba|pancakes?|pizza|breakfast|lunch|dinner|giveaway")
PLACE = re.compile(r"(?<!\d)\d{2,5}\s*[nsew]\.?\s*[a-z0-9]|@\s*[a-z]{2}|\b(?:café|bar|market|campus)\b")


def target_post(pair):
    boxes = usable(pair["rapid"])
    clock = any(re.search(r"\b\d{1,2}:\d{2}\b", b["text"]) and b["y"] < .06 for b in boxes)
    header = next((b for b in boxes if b["y"] < .24 and b["text"].strip().lower() == "follow"), None)
    if not clock or header is None:
        return pair
    top = header["y"] + header["h"] / 2
    counters = [b["y"] for b in boxes if b["y"] > .75 and re.fullmatch(r"\d{1,5}", b["text"])]
    bottom = next((y for y in counters if sum(abs(y-z) < .02 for z in counters) >= 2), 1.)
    return {k: [b for b in stream if top < b["y"] + b["h"]/2 < bottom]
            for k, stream in pair.items()}


def event_fields(model, pair, capture, original=None):
    post = target_post(pair)
    if original is None:
        original, _ = venue_predict(model, pair, capture)
    fields = original.copy()
    if post is not pair:
        fields, _ = venue_predict(model, post, capture)
        old = " ".join(tokens(original["title"]))
        new = " ".join(tokens(fields["title"]))
        visible = " ".join(tokens(" ".join(b["text"] for b in usable(post["rapid"]))))
        if old and new and new in old and len(old) > len(new) and old in visible:
            fields["title"] = original["title"]
    for b in usable(post["rapid"]):
        text = b["text"].lower()
        if "tomorrow" in text and NUM_DATE.search(text):
            printed = revised_date(text.replace("tomorrow", ""), capture)
            if printed != NONE:
                fields["date"] = printed
                break
    return fields


def schedule(lines):
    dates, timed, ranges = set(), set(), []
    listed = False
    for i, line in enumerate(lines):
        if EXCLUDE_TIME.search(line):
            continue
        named = {(m[1][:3], int(m[2])) for m in DATE.finditer(line)}
        numeric = {(m[1], int(m[2])) for m in NUM_DATE.finditer(line)}
        found = named | numeric
        if len(named) == 2 and DATE_SPAN.search(line):
            found = {min(named)}
        dates.update(found)
        following = lines[i+1] if i+1 < len(lines) else ""
        if CLOCK.search(line) or (not EXCLUDE_TIME.search(following)
                                  and CLOCK.match(following)):
            timed.update(found)
        listed |= bool(DATE_LIST.search(line))
        ranges.extend(RANGE.findall(line))
    return len(dates), len(timed), len(ranges), listed


def evidence(pair, capture):
    post = target_post(pair)
    boxes = usable(post["rapid"])
    secondary = usable(post["tess"])
    streams = [[b["text"].casefold() for b in group] for group in (boxes, secondary)]
    lines = streams[0] or streams[1]
    text = " ".join(lines)
    both = " ".join(" ".join(stream) for stream in streams)
    timings = [schedule(stream) for stream in streams]
    dates, timed, windows, listed = (max(values) for values in zip(*timings))
    appointment = bool(APPOINTMENT.search(both))
    repeating = bool(RECURS.search(text))
    service = bool(SERVICE.search(text) or
                   (not dates and not windows and re.search(r"tickets?\s*at|events?\s*calendar", text)))
    has_time = bool(CLOCK.search(text) or windows)
    has_place = bool(VENUE.search(text) or SITE.search(text) or STREET.search(text) or PLACE.search(text))
    activity = bool(re.search(r"tournament|showcase|concert|competition|festival|championship|workshop|escape\s*room|conference|market|swap|reception", both))
    timed_giveaway = bool(dates and windows and has_place and
                          re.search(r"give[\s-]*away|free\s*(?:study\s*)?(?:snacks|food|meals)|distribution", text))
    sites = sum(bool(re.search(r"^\d{2,5}\s*[nsew]\.\s*[a-z0-9]", line)) for line in lines)
    sessions = sum(bool(re.search(r"\b(?:session|class|workshop)\s*[1-9ab]\b", line))
                   and bool(CLOCK.search(line)) for line in lines)
    choices = not appointment and (listed or timed >= 2 or
                                    (dates >= 2 and re.search(r"drop[\s-]*in\s*hours", text) is not None) or
                                    (dates >= 2 and windows >= 2) or
                                    (sites >= 2 and windows >= 2) or sessions >= 2)
    parsed = parse(boxes, capture)
    features = scope_features(boxes, parsed)
    features.update(has_time=has_time, has_place=has_place, activity=activity,
                    has_date=bool(dates), time_window=bool(windows),
                    scheduled=bool(dates and has_time), date_count=min(3, dates),
                    choices=choices, multiple_windows=windows > 1,
                    service=service, recurring=repeating, appointment=appointment,
                    giveaway=timed_giveaway, empty=not any(streams),
                    bounded=bool(dates == 1 and windows and has_place and not repeating),
                    academic=bool(re.search(r"instructors?:|course\s*(?:number|description)|credits?[\s:]|"
                                            r"(?:spring|fall)\s*20\d\d|syllabus", text)),
                    recruiting=bool(re.search(r"seeking|participants?\s*(?:needed|wanted)|recruiting|submit\s*(?:art|your)|applications?\s*open", text)))
    return features


def train_classifier(records):
    if any(row["split"] != "train" for row, _ in records):
        raise ValueError("Scope model requires training examples")
    clf = make_pipeline(DictVectorizer(), LogisticRegression(
        C=1, class_weight="balanced", max_iter=1000, random_state=441))
    return clf.fit([x for _, x in records], [r["kind"] == "event" for r, _ in records])


def decision(features, probability, threshold):
    if features["empty"]:
        return "uncertain", "unreadable"
    if features["service"]:
        return "out_of_scope", "service_or_promotion"
    if features["choices"]:
        return "needs_selection", "separate_schedules"
    if features["recurring"] and not features["appointment"]:
        return "out_of_scope", "recurring_schedule"
    if features["academic"] and features["course"] and not features["activity"]:
        return "out_of_scope", "course_notice"
    if features["appointment"] and (features["activity"] or features["has_place"]):
        return "single_event", "by_appointment"
    if features["giveaway"]:
        return "single_event", "timed_giveaway"
    if features["bounded"] and not features["academic"] and not features["recruiting"]:
        return "single_event", "dated_window_and_place"
    if probability >= threshold:
        return "single_event", "classifier"
    return "uncertain", "below_threshold"


def admission(pair, initial):
    post = target_post(pair)
    streams = [[b["text"].lower() for b in usable(post[k]) if b["conf"] >= .6]
               for k in ("rapid", "tess")]
    text = " ".join(" ".join(lines) for lines in streams)
    if re.search(r"or\s*bring|suggested\s*donation|non[\s-]*students?|free\s*(?:for|with)\b|"
                 r"(?:members?|students?)\s*:\s*free", text):
        return NONE
    paid = bool(re.search(r"\$\s*[1-9]\d*(?:\.\d\d)?\s*(?:entry|entrance|admission|ticket|fee)|"
                          r"(?:entry|admission|tickets?|entrance)(?:\s*fee)?\s*[:=]?\s*\$\s*[1-9]", text))
    free = bool(re.search(r"\bfree\s*(?:entry|admission|to attend)\b|\bno\s*admission\s*fee\b", text))
    if paid or free:
        return NONE if paid and free else ("no" if paid else "yes")
    for stream in streams:
        for i, line in enumerate(stream):
            if line.strip() != "free":
                continue
            following = next((s.strip() for s in stream[i+1:i+3] if len(s.strip()) >= 4), "")
            if (following and not FOOD.search(following)
                    and re.search(r"\b(?:skating|dance|yoga|tour|concert|workshop|film|screening|class|festival|session|swim|hike|lesson|performance)\b", following)
                    and re.fullmatch(r"[a-z]+(?:\s+[a-z]+){1,3}", following)
                    and any(following in heading for heading in stream[:i])):
                return "yes"
    return initial


def classify(model, pair, capture):
    if model["use_scope"]:
        fields = event_fields(model, pair, capture)
    else:
        fields, baseline = venue_predict(model, pair, capture)
    if model["use_admission"]:
        fields["free"] = admission(pair, fields["free"])
    if not model["use_scope"]:
        return fields, baseline, dict(status="single_event" if baseline >= .5 else "uncertain",
                                      reason="baseline", threshold=.5, predicted_event=baseline >= .5)
    x = evidence(pair, capture)
    probability = float(model["event_classifier"].predict_proba([x])[0, 1])
    status, reason = decision(x, probability, model["threshold"])
    return fields, probability, dict(status=status, reason=reason, threshold=model["threshold"],
                                     predicted_event=status == "single_event")
