import unittest
from dataset import check, score, read_csv
from extractor import event_date, start, admission, parse, aligned


class Tests(unittest.TestCase):
    def setUp(self):
        self.r = dict(title="Open House", date="2026-10-22", start_time="18:00", location="Hall 10", free="none")

    def test_perfect(self):
        self.assertTrue(score(self.r,self.r)["all_five"])

    def test_room(self):
        m = score(self.r,dict(self.r,location="Hall 10B"))
        self.assertFalse(m["ready"])
        self.assertFalse(m["all_five"])
        self.assertGreater(m["location_f1"],0)

    def test_missing(self):
        r = dict(self.r,start_time="none")
        self.assertFalse(score(r,r)["ready"])
        self.assertTrue(score(r,r)["all_five"])

    def test_date(self):
        self.assertEqual(event_date("this Thursday","2026-10-19"),"2026-10-22")
        self.assertEqual(event_date("October 22nd",None),"none")
        self.assertEqual(event_date("Feb 30 2026",None),"none")
        self.assertEqual(event_date("Feb 5","2026-12-03"),"2027-02-05")
        self.assertEqual(event_date("Saturday Oct 25","2026-12-03"),"none")
        self.assertEqual(event_date("March 3, 2026",None),"2026-03-03")

    def test_time(self):
        for text, expected in [("11-5 PM","11:00"),("6:30 - 8 PM","18:30"),("12 pm","12:00"),
                               ("noon","12:00"),("1:30","none"),("12 am","00:00"),("6-9pm","18:00")]:
            self.assertEqual(start(text),expected)

    def test_ocr_splits(self):
        parts = [{"text":s} for s in ("April","9:00-1l:00a.m.","12th")]
        self.assertEqual(parse(parts,"2026-04-01")["date"],"2026-04-12")
        self.assertEqual(start(parts[1]["text"]),"09:00")
        self.assertEqual(event_date("February 8-12 2027",None),"2027-02-08")

    def test_unreadable(self):
        self.assertEqual(parse([],None),dict(date="none",start_time="none",free="none"))

    def test_exclusions(self):
        result = parse([{"text":"Apply by Oct 12"},{"text":"October 22, 2026"},{"text":"Doors open 5 PM"},{"text":"6 pm"}],"2026-10-01")
        self.assertEqual(result["date"],"2026-10-22")
        self.assertEqual(result["start_time"],"18:00")

    def test_admission(self):
        for s,v in [("free food","none"),("Free admission","yes"),("Tickets $10","no"),("$10 entrance fee or bring a dish","none")]:
            self.assertEqual(admission(s),v)

    def test_alignment(self):
        self.assertTrue(aligned("Room112","Student Hall Room 112"))
        self.assertFalse(aligned("Speaker","none"))

    def test_leakage(self):
        a,b = read_csv("annotations.csv")[:2]
        with self.assertRaises(ValueError):
            check([dict(a,split="train"),dict(b,group=a["group"],split="test")])
        with self.assertRaises(ValueError):
            check([a,a])


if __name__=="__main__":
    unittest.main()
