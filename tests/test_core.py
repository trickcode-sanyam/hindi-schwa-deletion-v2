"""Fast checks for alignment, the rule, and the split (stdlib unittest; no torch)."""

import unittest
from pathlib import Path

from schwa_deletion.alignment import AlignmentError, align_pronunciation, orthographic_tokens
from schwa_deletion.data import load_words, split
from schwa_deletion.ohala import (
    attested_clusters, intervocalic_clusters, ohala_1983, prefix_boundary, spelling_boundaries,
)
from schwa_deletion.rules import ohala_style, ohala_tokens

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

    def test_old_name_is_alias(self):
        self.assertIs(ohala_tokens, ohala_style)


class Ohala1983(unittest.TestCase):
    """Worked examples from the sources quoted in ``schwa_deletion/ohala.py``.

    [N04] Narasimhan, Sproat & Kiraz (2004); [C03] Choudhury (2003);
    [C04] Choudhury, Basu & Sarkar (2004).
    """

    def check(self, word, expected, boundaries=(), **kw):
        got = ohala_1983(orthographic_tokens(word), boundaries, **kw)
        self.assertEqual(got, expected, word)

    def test_n04_examples(self):                    # [N04] §3.3 p. 326 and p. 324
        self.check("मालती", [1])                   # maalatii -> maaltii
        self.check("मज़बूत", [0, 1, 1])             # mazabuut -> mazbuut
        self.check("उलझन", [1, 0, 1])              # ulajhan -> uljhan
        self.check("नमकीन", [0, 1, 1])             # namakiin -> namkiin
        self.check("समझौता", [0, 1])               # samajhautaa -> samjhautaa
        self.check("अजगर", [1, 0, 1])              # ajagar -> ajgar

    def test_left_cluster_vcc(self):                # [N04] p. 326 citing Ohala 1983:128
        self.check("जंगली", [0, 1])                # jangalii -> janglii (V C C _ C V)
        self.check("जंगली", [0, 0], left_cluster=False)   # literal "VC" reading of [C04]

    def test_right_to_left_order(self):             # [C04] Convention
        # Right to left: jh's schwa deletes first, which removes the CV context
        # of m's schwa -> samajhnaa. Left to right would wrongly give samjhanaa.
        self.check("समझना", [0, 0, 1])
        self.check("बचपन", [0, 1, 0, 1])           # [C03] Fig. 1: bach-pan
        self.check("लगभग", [0, 1, 0, 1])           # lagbhag
        self.check("आमंत्रण", [0, 0, 1])           # [C03] Fig. 1: A-man-traN

    def test_morpheme_boundary_blocks_left_only(self):   # [C04] Condition 1; [N04] p. 324, 327
        self.check("प्रगति", [0, 1])               # no morphology: *pragti
        self.check("प्रगति", [0, 0], boundaries={3})        # pra++gati
        self.check("अनुकरण", [1, 0, 1])            # no morphology: *ankaraN
        self.check("अनुकरण", [0, 0, 1], boundaries={3})     # anu++karaN
        self.check("महानगर", [0, 1, 0, 1])         # *mahaangar
        self.check("महानगर", [0, 0, 0, 1], boundaries={4})  # mahaa++nagar
        # A boundary on the right of the context does not block: namak++iin
        self.check("नमकीन", [0, 1, 1], boundaries={6})

    def test_phonotactic_filter(self):              # [C04] Condition 2; [N04] §3.5
        self.check("अद्रके", [0])                   # *adrke: "drk" is illegal in [N04]
        self.check("अद्रके", [1], phonotactics=False)
        # A cluster not in the attested list is blocked too.
        self.check("जंगली", [0, 0], allowed_clusters=frozenset({("k", "t")}))
        self.check("जंगली", [0, 1], allowed_clusters=frozenset({("ng", "g", "l")}))

    def test_word_final(self):                      # [N04] p. 324; [C03] contexts 2, 3
        self.check("कमल", [0, 0, 1])
        self.check("बंद", [0, 1])                  # band
        self.check("तर्क", [0, 1])                 # tark
        self.check("मित्र", [0])                   # mitra: cluster ending in r
        self.check("शुक्ल", [0])                   # shukla
        self.check("काव्य", [0])                   # kaavya
        self.check("अश्व", [0])                    # ashva
        self.check("प्रिय", [0])                   # priya: y after a high vowel
        self.check("मित्र", [1], final_exceptions=False)

    def test_compound_hyphen(self):                 # [N04] §4: compound members
        self.check("कमल-नयन", [0, 0, 1, 0, 0, 1])

    def test_spelling_morphology(self):
        self.assertEqual(prefix_boundary("प्रगति", ["प्र"]), 3)
        self.assertIsNone(prefix_boundary("प्राण", ["प्र"]))   # प्रा is not the prefix प्र
        self.assertIsNone(prefix_boundary("प्रण", ["प्र"]))    # fewer than 3 characters left
        self.assertEqual(spelling_boundaries("अनुकरण", ["अनु"], []), {3})

    def test_pronunciation_boundaries(self):
        self.assertEqual(align_pronunciation("आलोक", "aa - l o k").pron_boundaries, (1,))
        self.assertEqual(align_pronunciation("कमरा", "k a m r aa").pron_boundaries, ())

    def test_attested_clusters(self):
        self.assertEqual(intervocalic_clusters("j a ng g l ii"), {("ng", "g", "l")})
        self.assertEqual(intervocalic_clusters("m i t r @"), {("t", "r")})
        self.assertEqual(attested_clusters(["k a m r aa", "b a n d"]), frozenset({("m", "r")}))


class Split(unittest.TestCase):
    def test_family_split_is_disjoint(self):
        words, _ = load_words(DATA)
        train, dev, test = split(words, "family", 2026)
        self.assertFalse({w.family for w in train} & {w.family for w in test})
        self.assertGreater(len(test), 2000)


if __name__ == "__main__":
    unittest.main()
