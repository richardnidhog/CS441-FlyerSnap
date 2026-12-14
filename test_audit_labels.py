import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import progress
from audit_labels import LABELS, compare, priorities, save, validate, worksheet
from dataset import read_csv


class AuditTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rows = []
        for i, split in enumerate(("train", "val", "test", "exclude")):
            p = self.root / f"{i}.png"
            p.write_bytes(bytes([i]))
            self.rows.append(dict(file=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                                  capture="2026-12-01", group=str(i), split=split,
                                  kind="event", title="Show", date="2026-12-03",
                                  start_time="17:00", location="Town Hall", free="none",
                                  review="provisional", note=""))
        self.rows[-1].update(kind="duplicate", group="0", note="Same event as 0")
        self.inventory = [dict(r) for r in self.rows]

    def test_blind_worksheet_excludes_both_holdouts_and_labels(self):
        dev = validate(self.rows, self.inventory)
        self.assertEqual(dev, self.rows[:2])
        for e in worksheet(dev):
            self.assertTrue(all(e[k] == "" for k in (*LABELS, "note", "reviewer")))
            self.assertNotIn("split", e)
            self.assertNotIn("group", e)

    def test_changed_original_or_missing_inventory(self):
        with self.assertRaises(ValueError):
            validate(self.rows, self.inventory[:-1])
        Path(self.rows[3]["file"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed image"):
            validate(self.rows, self.inventory)

    def test_group_leakage_and_wording_variation(self):
        self.rows[1].update(group="0", location="Town Hall 204")
        with self.assertRaisesRegex(ValueError, "leakage"):
            validate(self.rows, self.inventory)
        self.rows[1]["split"] = "train"
        flags = list(priorities(validate(self.rows, self.inventory)))
        self.assertEqual(len(flags), 2)
        self.assertEqual(flags[0]["reasons"], "group varies in location")

    def test_compare_partial_and_keep_original(self):
        dev = self.rows[:2]
        entries = worksheet(dev)
        entries[0].update({k: dev[0][k] for k in LABELS})
        entries[0].update(reviewer="reviewer1", location="Town Hall 204")
        count, diffs = compare(dev, entries[::-1])
        self.assertEqual(count, 1)
        self.assertEqual([r["field"] for r in diffs], ["location"])
        self.assertEqual(dev[0]["location"], "Town Hall")
        self.assertEqual(dev[0]["review"], "provisional")

    def test_incomplete_duplicate_or_replaced_rows(self):
        dev = self.rows[:2]
        entries = worksheet(dev)
        for bad in (entries[:1], [entries[0]] * 2, worksheet(self.rows[1:3]),
                    [dict(entries[0], reviewer="R"), entries[1]],
                    [dict(entries[0], capture=""), entries[1]]):
            with self.assertRaises(ValueError):
                compare(dev, bad)

    def test_existing_outputs_are_preserved(self):
        p = self.root / "blind.csv"
        save(p, ["title"], [{"title": "Original"}])
        with self.assertRaises(FileExistsError):
            save(p, ["title"], [])
        self.assertEqual(read_csv(p)[0]["title"], "Original")

    def test_logging_with_and_without_private_handover(self):
        doc = self.root / "Doc" / "record.md"
        with patch.object(progress, "DOC", doc), patch("builtins.print"):
            progress.log("first")
            self.assertFalse(doc.parent.exists())
            self.assertIn("first", (self.root / "work/progress.log").read_text(encoding="utf8"))
            doc.parent.mkdir()
            doc.write_text("original", encoding="utf8")
            progress.log("second")
            self.assertIn("second", doc.read_text(encoding="utf8"))
