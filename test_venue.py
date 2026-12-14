import unittest
from unittest.mock import Mock, patch

from dataset import read_csv
from reviewed import apply_reviews, development, focus
from stage2 import compare, promote, room_ids
from venue import adjacent, normalize, repair, training_roles, venue_predict


def box(text, y, x=.15):
    return dict(text=text, x=x, y=y, w=.30, h=.04, conf=.96)


class ReviewTests(unittest.TestCase):
    def test_event_records_and_poster_evidence(self):
        dev = development()
        self.assertEqual(len(dev), 119)
        approved = [r for r in dev if "event_details" in r]
        self.assertEqual(len(approved), 3)
        self.assertTrue(all(r["kind"] == "event" and r["split"] == "train" for r in approved))
        by_group = {r["group"]: r for r in approved}
        escape = by_group["g2668"]
        event = escape["event_details"]
        self.assertEqual((event["date"], event["end_date"]), ("2026-12-10", "2026-12-18"))
        self.assertEqual((escape["date"], escape["start_time"]), ("none", "none"))
        self.assertIn("1001 S. Wright", escape["location"])
        self.assertEqual(event["slot_minutes"] - event["game_minutes"], 15)
        game = by_group["g2698"]["event_details"]
        self.assertEqual(game["location"], "Snakes & Lattes Chicago")
        self.assertIn("Ayushi", game["organizer"])
        self.assertIn("inferred", game["date_source"])
        snack = by_group["g2789"]
        self.assertEqual(snack["event_details"]["subtype"], "giveaway")
        self.assertEqual(snack["event_details"]["end_time"], "18:00")
        boxes = [box("unrelated", .05), box("giveaway", .3), box("caption", .93)]
        self.assertEqual(focus(snack, boxes), boxes[1:2])
        self.assertEqual(focus(escape, boxes), boxes)

    def test_review_identity_and_holdouts(self):
        rows = read_csv("annotations.csv") + read_csv("batch02.csv")
        target = next(r for r in rows if r["group"] == "g2668")
        target["split"] = "test"
        with self.assertRaisesRegex(ValueError, "outside approved"):
            apply_reviews(rows)
        with self.assertRaisesRegex(ValueError, "Missing reviewed"):
            apply_reviews([])
        with self.assertRaises(ValueError):
            compare({}, [(target, {})])
        with self.assertRaises(ValueError):
            training_roles([(target, {})])

    def test_spans_only_point_to_training_images(self):
        rows = {r["sha256"] for r in development() if r["split"] == "train"}
        spans = read_csv("venue_spans.csv")
        self.assertTrue({s["sha256"] for s in spans} <= rows)
        self.assertEqual(len({(s["sha256"], s["index"]) for s in spans}), len(spans))


class VenueTests(unittest.TestCase):
    def setUp(self):
        clf = Mock()
        clf.classes_ = ["building", "room", "sponsor", "address", "other"]
        clf.predict_proba.side_effect = lambda x: [[.75, .1, .05, .05, .05] for _ in x]
        self.model = {"roles": clf, "venues": {"words": set()}}

    def test_split_room_and_other_column(self):
        b = box("North Hall", .2)
        room = box("Room104B", .25)
        self.assertTrue(adjacent(b, room))
        pair = {"rapid": [b, box("7PM", .22, .6), room], "tess": []}
        self.assertEqual(repair(self.model, pair, "North Hall"), "North Hall Room 104B")
        self.assertEqual(repair(self.model, pair, "North Hall", rooms=False), "North Hall")
        room["x"] = .62
        self.assertEqual(repair(self.model, pair, "North Hall"), "North Hall")

    def test_sponsor_and_spacing(self):
        pair = {"rapid": [box("Campus Union Board", .2)], "tess": []}
        self.assertEqual(repair(self.model, pair, "Campus Union Board"), "none")
        self.assertEqual(repair(self.model, pair, "Campus Union Board", sponsors=False),
                         "Campus Union Board")
        self.assertEqual(normalize("214N8thStreet"), "214 N 8th Street")
        self.assertEqual(normalize("West Hall 9A-12A"), "West Hall")
        self.assertEqual(room_ids("Main Hall Room 202A/203"), {"202A", "203"})
        self.assertFalse(room_ids("I-Rooms"))

    def test_only_venue_changes(self):
        fields = dict(date="2026-12-12", start_time="19:00", title="Concert",
                      free="none", location="none")
        pair = {"rapid": [box("7PM @ North Hall", .4)], "tess": []}
        with patch("venue.refined_predict", return_value=(fields.copy(), .7)):
            got, probability = venue_predict(self.model, pair, "")
        self.assertEqual(got, dict(fields, location="North Hall"))
        self.assertEqual(probability, .7)

    def test_require_validation_gain_and_no_regression(self):
        base = dict(venue=5, ready=2, date=7, start=6, missed_room=0, extra_room=0, invented_venue=0)
        better = dict(baseline=base, combined=dict(base, venue=6, ready=3))
        self.assertTrue(promote(better, better))
        for key, value in [("ready", 2), ("date", 6), ("start", 5), ("extra_room", 1)]:
            self.assertFalse(promote(dict(better, combined=dict(better["combined"], **{key:value})), better))
