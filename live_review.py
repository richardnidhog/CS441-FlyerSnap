"""Application-only date policy. Historical scoring and model features stay frozen."""
import calendar
from datetime import date, datetime, timedelta
import json
import os
import re

from extractor import DATE, DAY, MONTH, SKIP
from predict import Predictor
from vlm_zero_shot import convert, request_image

WEEK = re.compile(r"(?<![a-z])(mon|tue|wed|thu|fri|sat|sun)[a-z]*", re.I)
REVERSE = re.compile(r"\b" + DAY + r"\s*" + MONTH + r"(?:[ ,]+(20\d\d))?", re.I)
NUMERIC = re.compile(r"(?<![\d/])(1[0-2]|0?[1-9])([/.])([0-3]?\d)(?:\2((?:20)?\d\d))?(?![\d/])")


def weekday(name):
    return next((i for i, day in enumerate(calendar.day_abbr)
                 if day.lower() == (name or "")[:3].lower()), None)


def resolve(month, day, year, day_name, now, start=None):
    if not month or not day:
        return "none", False
    if year is not None:
        try:
            return date(year + 2000 if year < 100 else year, month, day).isoformat(), False
        except ValueError:
            return "none", False
    today = now.date()
    target = weekday(day_name)
    choices = []
    for y in range(today.year-40, today.year+41):
        try:
            candidate = date(y, month, day)
        except ValueError:
            continue
        if target is not None:
            if candidate.weekday() == target:
                choices.append(candidate)
        elif candidate > today or (candidate == today and (not start or start == "none" or
                                                           start > now.strftime("%H:%M"))):
            return candidate.isoformat(), True
    if not choices:
        return "none", False
    selected = min(choices, key=lambda d: (abs((d-today).days), d < today))
    return selected.isoformat(), True


def printed(lines):
    for text in lines:
        if SKIP.search(text):
            continue
        for pattern in (DATE, REVERSE, NUMERIC):
            for match in pattern.finditer(text):
                if pattern is NUMERIC:
                    m, sep, d, y = match.groups()
                    if sep == "." and not y:
                        continue
                    m = int(m)
                else:
                    m, d, y = match.groups()
                    if pattern is REVERSE:
                        m, d = d, m
                    m = list(calendar.month_abbr).index(m[:3].title())
                before = text[:match.start()].rstrip(" ,.-")
                after = text[match.end():].lstrip(" ,.-")
                name = WEEK.search(before) or WEEK.match(after)
                yield m, int(d), int(y) if y else None, name[1] if name else None


def relative(lines, now):
    for text in lines:
        if SKIP.search(text):
            continue
        match = re.search(r"\b(today|tomorrow|(?:this|next)\s+([a-z]+))\b", text, re.I)
        if not match:
            continue
        if match[2]:
            target = weekday(match[2])
            if target is None:
                continue
            offset = (target - now.weekday()) % 7
            if not offset and match[1].lower().startswith("next"):
                offset = 7
        else:
            offset = int(match[1].lower() == "tomorrow")
        return (now.date() + timedelta(days=offset)).isoformat(), True
    return "none", False


def live_date(fields, lines, now, vlm=None):
    start = fields["start_time"]
    if vlm is not None:
        if vlm["date_is_relative"]:
            return relative(lines, now)
        d = vlm["printed_date"] or {}
        return resolve(d.get("month"), d.get("day"), d.get("year"), d.get("weekday"), now, start)
    candidates = list(printed(lines))
    if fields["date"] != "none":
        old = date.fromisoformat(fields["date"])
        candidates = [c for c in candidates if c[:2] == (old.month, old.day)]
        if not candidates:
            if any(str(old.year) in line for line in lines):
                return old.isoformat(), False
            rel = relative(lines, now)
            if rel[1]:
                return rel
            return resolve(old.month, old.day, None, None, now, start)
    if candidates:
        chosen = max(candidates, key=lambda c: (c[2] is not None, bool(c[3])))
        return resolve(*chosen, now, start)
    return relative(lines, now)


class OnlineError(RuntimeError):
    pass


def online(jpeg):
    if not os.getenv("VLM_API_KEY"):
        raise OnlineError("OpenAI unavailable")
    try:
        reply = json.loads(request_image(jpeg, "review", {"calls": []}, lambda: None))
        return convert(json.loads(reply["choices"][0]["message"]["content"]))
    except (SystemExit, KeyError, TypeError, ValueError, IndexError) as exc:
        raise OnlineError("OpenAI extraction failed") from exc


class LivePredictor(Predictor):
    def scan(self, source, capture=None, *, use_vlm=False):
        now = datetime.now()
        result, jpeg, streams = super().scan(source, now.date().isoformat())
        lines = [b["text"] for boxes in streams.values() for b in boxes if b["conf"] >= .35]
        vlm = online(jpeg) if use_vlm else None
        if vlm:
            result["fields"] = vlm["prediction"]
            result["fields"]["admission_description"] = vlm["admission_description"]
            if not vlm["predicted_event"] and result["status"] == "single_event":
                result.update(status="uncertain", reason="review_event", predicted_event=False)
        fields = result["fields"]
        fields.pop("free", None)
        result.pop("capture", None)
        result["mode"] = "vlm" if use_vlm else "ocr"
        fields["date"], result["year_inferred"] = live_date(fields, lines, now, vlm)
        return result, jpeg, streams
