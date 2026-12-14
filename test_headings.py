import unittest
from unittest.mock import Mock, patch

import numpy as np

from headings import (barrier, candidates, clean, context_adjustment, extract,
                      fit_titles, linked, packed, select_title)
from stage4 import MODES, PROTECTED, choose, compare, inputs


def box(text, y=.1, x=.1, w=.55, h=.06):
    return dict(text=text, y=y, x=x, w=w, h=h, conf=.97)


def flyer(*boxes):
    return dict(rapid=list(boxes), tess=[])


class HeadingTests(unittest.TestCase):
    def test_layout(self):
        a = box("Autumn", w=.25)
        self.assertTrue(linked(a, box("Concert", x=.39)))
        self.assertTrue(linked(a, box("Concert", y=.18)))
        self.assertFalse(linked(a, box("Another column", y=.17, x=.7)))
        self.assertFalse(linked(a, box("Footer", y=.88)))
        self.assertFalse(linked(a, box("Fine print", y=.17, h=.01)))

    def test_candidates_respect_boundaries(self):
        pair = flyer(box("@host"), box("Presents", .16),
                     box("Spring", .22), box("Gala", .29), box("Oct 3", .36),
                     box("Room 204", .43), box("6pm", .50))
        titles = {s for s, _, _ in candidates(pair, set())}
        self.assertEqual(titles, {"Spring", "Gala", "Spring Gala"})
        self.assertTrue(barrier("RSVP here"))
        self.assertTrue(barrier("9:00pm"))
        self.assertFalse(barrier("2026 Spring Festival"))

    def test_spacing_requires_matching_letters(self):
        alternatives = {"openhouse":"Open House", "bookfair":"Book Fair"}
        self.assertEqual(clean("OPENHOUSE", alternatives, set()), "Open House")
        self.assertEqual(clean("BOOKFAIL", alternatives, set()), "BOOKFAIL")
        self.assertEqual(clean("FINAL S", {}, set()), "FINAL S")
        self.assertEqual(clean("FINALS", {}, {"final"}), "FINALS")
        self.assertEqual(clean("GrandIsland", {}, {"is"}), "Grand Island")
        self.assertEqual(clean("2027ArtsShow", {}, set()), "2027 Arts Show")
        self.assertEqual(packed("Tea & Cake"), packed("Tea and Cake"))

    def test_location_and_credits(self):
        self.assertLess(context_adjustment("Autumn Gala North Hall", "none", "North Hall"), 0)
        self.assertEqual(context_adjustment("Autumn Gala at North Hall", "none", "North Hall"), 0)
        pair = flyer(box("ABC", h=.03), box("Spring Fair", .16, h=.08))
        anchored = {name: prefix for name, _, prefix in candidates(pair, set())}
        self.assertTrue(anchored["ABC Spring Fair"])
        self.assertFalse(anchored["Spring Fair"])

    def test_fallback_and_no_other_changes(self):
        self.assertEqual(select_title({"vocab":set()}, flyer(), "Original"), "Original")
        old = dict(title="Original", date="none", start_time="none", location="Union", free="no")
        with patch("headings.select_title", return_value="New\\") as ranker:
            self.assertEqual(extract({"title_mode":"baseline"}, flyer(), old), old)
            ranker.assert_not_called()
            result = extract({"title_mode":"context","titles":{}}, flyer(), old)
        self.assertEqual(result, dict(old, title="New"))
        self.assertEqual(old["title"], "Original")

    def test_generic_category_does_not_replace_full_title(self):
        model = dict(vocab=set(), ranker=Mock())
        model["ranker"].predict.return_value = np.array([.85])
        result = select_title(model, flyer(box("Tournament")), "Chess Tournament", location="none")
        self.assertEqual(result, "Chess Tournament")

    def test_only_train_events_supply_vocabulary(self):
        for split in ("val", "test", "exclude"):
            with self.assertRaises(ValueError):
                fit_titles([({"split":split}, flyer())])
        with self.assertRaises(ValueError):
            inputs([{"split":"test"}])
        with self.assertRaises(ValueError):
            compare({}, [], "test")
        rows = [(dict(split="train", kind=kind, title=name), flyer(box(name)))
                for kind, name in (("event", "Spring Gala"), ("other", "Excluded"))]
        result = fit_titles(rows)
        self.assertEqual(result["examples"], 1)
        self.assertIn("spring", result["vocab"])
        self.assertNotIn("excluded", result["vocab"])

    def test_selection_requires_two_improvements_and_preserves_fields(self):
        base = dict.fromkeys(PROTECTED, 5)
        base.update(title=2, title_f1=.4)
        scores = {mode:base.copy() for mode in MODES}
        self.assertEqual(choose(scores, scores), "baseline")
        scores["context"].update(title=3, title_f1=.5)
        self.assertEqual(choose(scores, scores), "context")
        for k, v in (("title_f1", .3), ("title", 2), ("date", 4), ("scope_correct", 4)):
            bad = dict(scores, context=dict(scores["context"], **{k:v}))
            self.assertEqual(choose(bad, scores), "baseline")
            self.assertEqual(choose(scores, bad), "baseline")
