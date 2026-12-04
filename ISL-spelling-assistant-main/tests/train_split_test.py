"""Run: python -m unittest discover -s tests -p '*_test.py'"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))
from train import split_sessions


class TrainSplitTest(unittest.TestCase):
    def test_multi_signer_disjoint_label_subsets(self):
        y = []
        groups = []
        for s in ("signer1-s1", "signer1-s2", "signer1-s3"):
            for lbl in ("A", "B", "C"):
                y.extend([lbl] * 10)
                groups.extend([s] * 10)
        for s in ("signer2-s1", "signer2-s2", "signer2-s3"):
            y.extend(["I"] * 10)
            groups.extend([s] * 10)

        split = split_sessions(y, groups)
        self.assertIsNotNone(split)
        tr, va, te = split

        for idx in (tr, va, te):
            self.assertEqual({y[i] for i in idx}, {"A", "B", "C", "I"})

        tr_g = {groups[i] for i in tr}
        va_g = {groups[i] for i in va}
        te_g = {groups[i] for i in te}
        self.assertTrue(tr_g.isdisjoint(va_g))
        self.assertTrue(tr_g.isdisjoint(te_g))
        self.assertTrue(va_g.isdisjoint(te_g))

    def test_overlapping_multi_signer_sessions(self):
        y = []
        groups = []
        for s in ("s1-1", "s1-2", "s1-3"):
            for lbl in ("A", "B"):
                y.extend([lbl] * 10)
                groups.extend([s] * 10)
        for s in ("s2-1", "s2-2", "s2-3"):
            for lbl in ("B", "C"):
                y.extend([lbl] * 10)
                groups.extend([s] * 10)

        split = split_sessions(y, groups)
        self.assertIsNotNone(split)
        tr, va, te = split
        for idx in (tr, va, te):
            self.assertEqual({y[i] for i in idx}, {"A", "B", "C"})

        tr_g = {groups[i] for i in tr}
        va_g = {groups[i] for i in va}
        te_g = {groups[i] for i in te}
        self.assertTrue(tr_g.isdisjoint(va_g))
        self.assertTrue(tr_g.isdisjoint(te_g))
        self.assertTrue(va_g.isdisjoint(te_g))


if __name__ == "__main__":
    unittest.main()
