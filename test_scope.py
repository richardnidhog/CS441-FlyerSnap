import unittest
from collections import Counter
from unittest.mock import patch

from event_scope import (admission, classify, decision, event_fields, evidence,
                         schedule, target_post, train_classifier)
from stage3 import evaluate, keep_admission, promote, splits, tune


def box(text, y=.4):
    return dict(text=text, conf=.95, y=y, x=.1, w=.4, h=.03)


def flyer(*lines):
    return {"rapid": [box(s) for s in lines], "tess": []}


def verdict(*lines, p=.9):
    return decision(evidence(flyer(*lines), "2026-12-13"), p, .5)


class ScopeTests(unittest.TestCase):
    def test_bounded_giveaway_and_ongoing_services(self):
        self.assertEqual(verdict("Free snacks", "12/11", "1PM-6PM", "North Hall", p=.1),
                         ("single_event", "timed_giveaway"))
        for phrase in ("Daily grab-and-go", "Mobile order pickup", "Regular dining hours",
                       "Pre-order and pickup", "Every Saturday", "Call for vendors"):
            with self.subTest(phrase=phrase):
                self.assertEqual(verdict(phrase, "May 9", "1-3pm", "Central Hall")[0],
                                 "out_of_scope")

    def test_single_booking_even_with_more_than_one_slot(self):
        for dates in ("", "December 10 through December 18", "Dec 10 + 17"):
            self.assertEqual(verdict("Escape room", "Limited 1-hour time slots available",
                                     dates, "Main Hall", p=.1), ("single_event", "by_appointment"))

    def test_separate_schedules(self):
        for lines in [("May 9", "1pm North Hall", "May 12", "4pm North Hall"),
                      ("December 10th + 17th, 5-7pm",),
                      ("Feb 4 / 5-7pm", "Mar 6 / 5-7pm"),
                      ("Session A 1pm", "Session B 5pm")]:
            with self.subTest(lines=lines):
                self.assertEqual(verdict(*lines)[0], "needs_selection")

    def test_doors_and_embedded_activities(self):
        self.assertEqual(verdict("Winter festival", "Main Hall", "Dec 9", "Doors 5pm",
                                 "6-10pm", "Music 6-7pm", "Games 8-9pm")[0], "single_event")
        self.assertEqual(schedule(["december 9 through december 11", "6pm"])[0], 1)
        self.assertEqual(verdict("Register by Nov 1", "Dec 9", "5-7pm", "Main Hall")[0],
                         "single_event")

    def test_empty_and_threshold(self):
        self.assertEqual(verdict()[0], "uncertain")
        self.assertEqual(verdict("Concert", p=.49)[0], "uncertain")
        self.assertEqual(verdict("Concert", p=.5)[0], "single_event")

    def test_repost_and_relative_date(self):
        pair = {"rapid": [box("13:41", .01), box("Dec 3", .08), box("Follow", .14),
                          box("Free snacks", .30), box("Tomorrow [12/11]", .35),
                          box("1-6pm", .45), box("East Hall", .6),
                          box("152", .82), box("63", .82)],
                "tess": [box("Dec 3", .09), box("East Hall", .6)]}
        filtered = target_post(pair)
        self.assertEqual([b["text"] for b in filtered["tess"]], ["East Hall"])
        self.assertEqual(len(filtered["rapid"]), 4)
        with patch("event_scope.venue_predict", side_effect=lambda *_: (
                dict(title="snacks", date="2026-12-14"), .9)):
            fields = event_fields({}, pair, "2026-12-13", {"title": "Free snacks"})
            self.assertEqual(fields["date"], "2026-12-11")
            self.assertEqual(fields["title"], "Free snacks")
            fields = event_fields({}, pair, "2026-12-13", {"title": "Other snacks"})
            self.assertEqual(fields["title"], "snacks")

    def test_prices_conditions_and_perks(self):
        for phrase, expected in [("$12 entry fee", "no"), ("Tickets: $5", "no"),
                                 ("Free entry", "yes"), ("Free pizza", "none"),
                                 ("Free for students only", "none"),
                                 ("$10 suggested donation", "none"),
                                 ("$10 entrance fee or bring a dish", "none"),
                                 ("Free entry / Tickets $7", "none")]:
            with self.subTest(phrase=phrase):
                self.assertEqual(admission(flyer(phrase), "none"), expected)
        self.assertEqual(admission(flyer("Dance Workshop Night", "FREE", "Dance Workshop"), "none"), "yes")
        self.assertEqual(admission(flyer("Breakfast Night", "FREE", "Hot Coffee"), "none"), "none")

    def test_fallback(self):
        model = dict(use_scope=False, use_admission=False)
        with patch("event_scope.venue_predict", return_value=({"free": "none"}, .48)):
            _, p, decision_info = classify(model, flyer("Entry: $10"), "")
            self.assertEqual(p, .48)
            self.assertFalse(decision_info["predicted_event"])


class ExperimentTests(unittest.TestCase):
    def test_partitions(self):
        for label in ("test", "val", "exclude"):
            data = [({"split": label}, {})]
            with self.assertRaises(ValueError):
                train_classifier(data)
            with self.assertRaises(ValueError):
                tune(data)
            with self.assertRaises(ValueError):
                evaluate({}, data, "train")
        with self.assertRaises(ValueError):
            evaluate({}, [], "test")

    def test_grouped_calibration(self):
        records = []
        for i in range(20):
            kind = "event" if i % 2 else "other"
            row = dict(group=str(i), kind=kind, split="train")
            features = evidence(flyer("Concert" if i % 2 else "Announcement"), "")
            records.extend([(row, features)] * 2)
        for left, right in splits(records):
            self.assertFalse({records[i][0]["group"] for i in left} &
                             {records[i][0]["group"] for i in right})
        threshold, trials = tune(records)
        self.assertEqual(threshold, .5)
        self.assertEqual(next(t for t in trials if t["threshold"] == .5)["fp"], 0)

    def test_selection_independent_of_admission(self):
        before = Counter(fp=2, fn=1, gated_ready=4, none_correct=7, yes_correct=0)
        after = Counter(fp=1, fn=1, gated_ready=4, none_correct=7, yes_correct=1)
        scores = dict(baseline=before, candidate=after)
        self.assertTrue(promote(scores, scores))
        self.assertTrue(keep_admission(scores, scores))
        after["fn"] += 1
        self.assertFalse(promote(scores, scores))
        after["none_correct"] -= 1
        self.assertFalse(keep_admission(scores, scores))
