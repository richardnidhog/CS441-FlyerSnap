"""Clock and disclosure rules apply only to new application scans."""
from datetime import datetime
from unittest import TestCase
from unittest.mock import patch

from live_review import LivePredictor, live_date, resolve
from vlm_zero_shot import convert

NOW = datetime(2026, 12, 13, 20, 30)
DRAFT = dict(date="none", start_time="19:30")


class ClockTests(TestCase):
    def test_weekday_nearest_including_past(self):
        self.assertEqual(resolve(12, 10, None, "Thursday", NOW), ("2026-12-10", True))
        self.assertEqual(live_date(DRAFT, ["Thu, Dec 10"], NOW), ("2026-12-10", True))
        self.assertEqual(live_date(DRAFT, ["Friday, Dec 10"], NOW), ("2027-12-10", True))

    def test_next_and_leap(self):
        self.assertEqual(live_date(DRAFT, ["12/10"], NOW), ("2027-12-10", True))
        self.assertEqual(live_date(DRAFT, ["December 13"], NOW), ("2027-12-13", True))
        self.assertEqual(resolve(2, 29, None, None, NOW), ("2028-02-29", True))
        self.assertEqual(resolve(2, 30, None, None, NOW), ("none", False))

    def test_relative_and_printed(self):
        self.assertEqual(live_date(DRAFT, ["tomorrow"], NOW), ("2026-12-14", True))
        self.assertEqual(live_date(DRAFT, ["12/10/25"], NOW), ("2025-12-10", False))
        self.assertEqual(live_date(DRAFT, ["December 10, 2022"], NOW), ("2022-12-10", False))
        self.assertEqual(live_date(DRAFT, ["Registration deadline Jan 2"], NOW), ("none", False))

    @patch("live_review.online")
    @patch("predict.Predictor.scan")
    def test_local_ignores_reference(self, scan, online):
        scan.return_value = (dict(fields=dict(DRAFT, free="yes")), b"preview", {})
        model = LivePredictor.__new__(LivePredictor)
        result, _, _ = model.scan("image", "2001-01-01")
        self.assertEqual(scan.call_args.args[-1], datetime.now().date().isoformat())
        online.assert_not_called()
        self.assertNotIn("free", result["fields"])
        self.assertNotIn("admission_description", result["fields"])

    @patch("live_review.online")
    @patch("predict.Predictor.scan")
    def test_online_uses_printed_fields(self, scan, online):
        scan.return_value = (dict(fields=DRAFT, status="needs_selection"), b"preview", {})
        online.return_value = convert(dict(is_event=True, title="Show", venue="Union",
            date=dict(year=None, month=6, day=5, weekday="Saturday"), date_is_relative=False,
            start_time="19:00", admission_description="Donation suggested"))
        result, _, _ = LivePredictor.__new__(LivePredictor).scan("image", use_vlm=True)
        online.assert_called_once_with(b"preview")
        self.assertEqual(result["fields"]["admission_description"], "Donation suggested")
        self.assertTrue(result["year_inferred"])
        self.assertEqual(result["status"], "needs_selection")
