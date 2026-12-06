"""v2.1 decoding: legality check, constrained search, calibration helpers (numpy only)."""

import unittest

import numpy as np

from schwa_deletion.alignment import orthographic_tokens
from schwa_deletion.decoding import (
    DELETE, KEEP, WEAK, argmax_decode, attested_by_position, choose_fallback_threshold,
    constrained_decode, coverage_curve, ece, fit_temperature, is_legal, surface, to_binary,
)

ATTESTED = attested_by_position(["k a m r aa", "b a c p a n", "m i t r @", "s a m jh n aa"])


def probs(*rows):
    return np.array(rows, dtype=float)


class Legality(unittest.TestCase):
    def test_attested_positions(self):
        self.assertIn(("n", "r"), ATTESTED["medial"])   # canonical: m -> n
        self.assertIn(("t", "r"), ATTESTED["medial"])
        self.assertEqual(ATTESTED["final"], frozenset())

    def test_surface(self):
        toks = orthographic_tokens("कमरा")
        (syms, touched), = surface(toks, (KEEP, DELETE))
        self.assertEqual(syms, ["k", "a", "m", "r", "aa"])
        self.assertEqual(touched, [False, False, True, False, False])

    def test_created_cluster_must_be_attested(self):
        toks = orthographic_tokens("कमरा")
        self.assertTrue(is_legal(toks, (KEEP, DELETE), ATTESTED))          # kamraa: m-r attested
        self.assertFalse(is_legal(orthographic_tokens("कलरा"), (KEEP, DELETE), ATTESTED))  # l-r unseen

    def test_written_clusters_are_not_checked(self):
        # मित्र keeps its final schwa: the written t-r cluster is not created by a deletion
        self.assertTrue(is_legal(orthographic_tokens("मित्र"), (WEAK,), ATTESTED))
        # deleting it would create a word-final "tr", unattested finally here
        self.assertFalse(is_legal(orthographic_tokens("मित्र"), (DELETE,), ATTESTED))


class Decoding(unittest.TestCase):
    def test_argmax_is_the_single_decision_rule(self):
        p = probs([0.3, 0.3, 0.4])
        self.assertEqual(argmax_decode(p), (DELETE,))
        self.assertEqual(to_binary(argmax_decode(p)), (1,))

    def test_constraint_falls_back_to_next_best_legal(self):
        toks = orthographic_tokens("कलरा")           # deleting the 2nd schwa makes unseen l-r
        p = probs([0.9, 0.05, 0.05], [0.3, 0.1, 0.6])
        labels, changed = constrained_decode(toks, p, ATTESTED)
        self.assertEqual(labels, (KEEP, KEEP))
        self.assertTrue(changed)

    def test_constraint_is_noop_when_legal(self):
        p = probs([0.9, 0.05, 0.05], [0.1, 0.1, 0.8])
        self.assertEqual(constrained_decode(orthographic_tokens("कमरा"), p, ATTESTED), ((KEEP, DELETE), False))


class Calibration(unittest.TestCase):
    def test_temperature_prefers_softer_for_overconfident(self):
        # logits say 99% KEEP, but only half the slots are KEEP -> T > 1
        logits = [np.array([[[5.0, -5.0, 0.0]]])] * 10
        labels = [(0,)] * 5 + [(2,)] * 5
        self.assertGreater(fit_temperature(logits, labels)["temperature"], 1.5)

    def test_ece_zero_when_perfect(self):
        p = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        self.assertAlmostEqual(ece(p, np.array([0, 2]))["ece"], 0.0)

    def test_coverage_and_fallback(self):
        conf = np.array([0.9, 0.8, 0.2, 0.1])
        model = np.array([1, 1, 0, 0.0])
        rule = np.array([1, 1, 1, 1.0])
        self.assertEqual(coverage_curve(conf, model, (0.5,))[0]["accuracy"], 1.0)
        sel = choose_fallback_threshold(conf, model, rule, quantiles=(0.0, 0.6))["selected"]
        self.assertEqual(sel["dev_word_exact"], 1.0)


if __name__ == "__main__":
    unittest.main()
