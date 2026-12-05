"""Fast checks for alignment, the rule, and the split (stdlib unittest; no torch)."""

import unittest
from pathlib import Path

from schwa_deletion.alignment import AlignmentError, align_pronunciation, orthographic_tokens
from schwa_deletion.data import load_words, split
from schwa_deletion.rules import ohala_tokens

DATA = Path(__file__).resolve().parents[1] / "data/source_extra_large.csv"


class Alignment(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(align_pronunciation("कमरा", "k a m r aa").labels, ("KEEP", "DELETE"))
        self.assertEqual(align_pronunciation("कमल", "k a m a l").labels, ("KEEP", "KEEP", "DELETE"))

    def test_weak_schwa(self):
        self.assertEqual(align_pronunciation("अज्ञ", "a - g y @").labels, ("WEAK",))

    def test_repairs_do_not_touch_schwas(self):
        a = align_pronunciation("अंजन", "a n a n")  # source drops /j/ after nasal
        self.assertEqual(a.labels, ("KEEP", "DELETE"))
        self.assertEqual(a.repair_cost, 1)

    def test_nukta_after_matra(self):
        symbols = [t.symbol for t in orthographic_tokens("उखाडी़")]
        self.assertIn("rr", symbols)

    def test_rejects_misaligned_rows(self):
        with self.assertRaises(AlignmentError):
            align_pronunciation("अनुकूलन", "a n u - k r i t i")


class Rule(unittest.TestCase):
    def check(self, word, expected):
        self.assertEqual(ohala_tokens(orthographic_tokens(word)), expected, word)

    def test_textbook_cases(self):
        self.check("कमरा", [0, 1])      # kamraa
        self.check("कमल", [0, 0, 1])    # kamal
        self.check("बचपन", [0, 1, 0, 1])  # bacpan
        self.check("समझना", [0, 0, 1])  # samajhnaa (right-to-left feeding)
        self.check("नमकीन", [0, 1, 1])  # namkiin

    def test_compound_boundary(self):
        self.check("कमल-नयन", [0, 0, 1, 0, 0, 1])


class Split(unittest.TestCase):
    def test_family_split_is_disjoint(self):
        words, _ = load_words(DATA)
        train, dev, test = split(words, "family", 2026)
        self.assertFalse({w.family for w in train} & {w.family for w in test})
        self.assertGreater(len(test), 2000)


if __name__ == "__main__":
    unittest.main()
