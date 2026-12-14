import unittest
from dataset import read_csv
from extend import merge


class ImportTests(unittest.TestCase):
    def setUp(self):
        a,b = read_csv("annotations.csv")[:2]
        self.orig = [dict(a, split="train")]
        self.batch = [dict(b, split="val", review="verified")]
        self.inventory = [a,b]

    def test_add(self):
        result = merge(self.orig,self.batch,self.inventory)
        self.assertEqual(result,self.orig+self.batch)
        self.assertEqual(len(self.orig),1)

    def test_reject(self):
        for update in [dict(split="test"),dict(review="provisional"),dict(sha256="x"*64),
                       dict(group=self.orig[0]["group"]),dict(start_time="25:02")]:
            with self.assertRaises(ValueError):
                merge(self.orig,[dict(self.batch[0],**update)],self.inventory)
