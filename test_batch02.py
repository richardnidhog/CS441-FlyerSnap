import unittest
from dataset import read_csv
from batch02 import paired, partitions
from refine import revised_date, revised_time, unglue, venue_choice


class BatchTests(unittest.TestCase):
    def test_partition_rules(self):
        first=read_csv("annotations.csv")
        extra=read_csv("batch02.csv")
        rows=partitions(first,extra)
        self.assertEqual([len(rows[s]) for s in ("train","val","test")],[94,25,23])
        held={r['group'] for r in rows['test']}
        self.assertFalse(held & {r['group'] for r in first})
        self.assertEqual(sum(r["kind"]=="event" for r in rows["test"]),20)
        self.assertFalse({r['sha256'] for r in first if r['split']=='test'} &
                         {r['sha256'] for part in rows.values() for r in part})

    def test_duplicate(self):
        first=read_csv("annotations.csv")
        extra=read_csv("batch02.csv")
        extra[0]["group"]=first[0]["group"]
        with self.assertRaises(ValueError):
            partitions(first,extra)

    def test_paired(self):
        def event(group,ready):
            return dict(group=group,kind="event",scores={"ready":ready})
        a=[event("a",False),event("b",False)]
        b=[event("b",True),event("a",True)]
        self.assertEqual(paired(a,b)["p"],.5)
        self.assertEqual(paired(a,b)["delta_pp"],100)
        self.assertIsNone(paired(a,a)["p"])
        with self.assertRaises(ValueError):
            paired(a,b[:1])
        with self.assertRaises(ValueError):
            paired(a,a+a)

    def test_dates(self):
        self.assertEqual(revised_date("Sat 12/19","2026-12-13"),"2026-12-19")
        self.assertEqual(revised_date("12.20.26",""),"2026-12-20")
        self.assertEqual(revised_date("02/30/2026",""),"none")
        self.assertEqual(revised_date("March 2Oth","2026-03-02"),"2026-03-20")
        self.assertEqual(revised_time("4P-9P"),"16:00")
        self.assertEqual(revised_time("12TH.7:15PM-8:15PM"),"19:15")

    def test_grounding(self):
        self.assertEqual(unglue("WESTHALL",{"west","hall"}),"WEST HALL")
        self.assertEqual(unglue("WESTGATE",{"west","hall"}),"WESTGATE")
        self.assertEqual(venue_choice("West Hall 302B","Sponsor",.99,{},set()),"West Hall 302B")
        self.assertEqual(venue_choice("none","Free food",.99,{"rapid":[]},set()),"none")
