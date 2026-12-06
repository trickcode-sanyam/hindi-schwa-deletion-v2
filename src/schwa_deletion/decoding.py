"""v2.1 decoding: one decision rule, phonotactically constrained search, calibration.

Three things live here, all model-agnostic (numpy only, no torch):

1. **One decision rule** (roadmap #6). v2.0 derived binary metrics from
   P(DELETE) >= 0.5 but 3-class metrics from the argmax, so a slot with
   KEEP 0.3 / WEAK 0.3 / DELETE 0.4 was "DELETE" in one table and "retained"
   in the other. v2.1 makes a single 3-class decision per slot and derives
   the binary label from it (DELETE iff DELETE was chosen).

2. **Constrained joint decoding** (roadmap #3). The tagger scores each schwa
   independently, so nothing stops it from outputting a word whose deletions
   create a consonant cluster Hindi never has. Words have at most 7 schwas,
   so we enumerate all 2^n delete/retain patterns, score each as the sum of
   per-slot log-probabilities, and return the best one whose *new* clusters
   (those created by a deletion) are all attested in training pronunciations
   at that position (onset / medial / final), at most 3 consonants long and
   not on Ohala's printed illegal list. With no constraint this reduces
   exactly to the per-slot argmax, so the two decoders are directly comparable.

3. **Calibration** (roadmap #5). Temperature scaling fitted on dev, expected
   calibration error, word-level confidence, accuracy-vs-coverage, and a
   confidence threshold below which a caller can fall back to the rule.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Sequence

import numpy as np

from .alignment import VOWEL_SYMBOLS, Token
from .ohala import ILLEGAL_CLUSTERS, MAX_CLUSTER

KEEP, WEAK, DELETE = 0, 1, 2
NASALIZATION = "~"
POSITIONS = ("onset", "medial", "final")
Attested = dict[str, frozenset[tuple[str, ...]]]

# Spelling and dictionary pronunciation use variant symbols for the same sound
# (ड़/ड, क़/क, ज़/ज, स/श, nasals). Clusters are compared in a canonical form so a
# spelled "rr" matches a pronounced "dd" (same groups as alignment.EQUIVALENT).
CANONICAL = {"rr": "dd", "rrh": "ddh", "q": "k", "x": "kh", "Gh": "g", "z": "j", "f": "ph",
             "sh": "s", "ng": "n", "m": "n"}


def canonical(cluster: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(CANONICAL.get(c, c) for c in cluster)


# --------------------------------------------------------------------------- #
# Phonotactics
# --------------------------------------------------------------------------- #
def _runs(symbols: Sequence[str], touched: Sequence[bool] | None = None):
    """Yield (position, cluster, touched) for every consonant run of length >= 2.

    ``symbols`` is one word (or compound member): phones only, "~" removed.
    ``touched[i]`` marks that a deleted schwa sat right after symbols[i].
    """
    touched = touched or [False] * len(symbols)
    run: list[str] = []
    hit = False
    seen_vowel = False
    for sym, t in zip(symbols, touched):
        if sym in VOWEL_SYMBOLS:
            if len(run) >= 2:
                yield ("medial" if seen_vowel else "onset"), tuple(run), hit
            run, hit, seen_vowel = [], False, True
        else:
            run.append(sym)
            # a deletion *after* the last consonant of a run joins it to the next
            # consonant; flag it on the consonant that precedes the deleted schwa
            hit = hit or t
    if len(run) >= 2:
        yield ("final" if seen_vowel else "onset"), tuple(run), hit


def _clean_pron(pronunciation: str) -> list[str]:
    return [t for t in pronunciation.replace(". ", "").split() if t not in {"-", NASALIZATION}]


def attested_by_position(pronunciations: Iterable[str]) -> Attested:
    """Consonant clusters (length >= 2) seen in dictionary pronunciations, by position."""
    found: dict[str, set[tuple[str, ...]]] = {p: set() for p in POSITIONS}
    for pron in pronunciations:
        for where, cluster, _ in _runs(_clean_pron(pron)):
            found[where].add(canonical(cluster))
    return {p: frozenset(s) for p, s in found.items()}


def _cluster_legal(cluster: tuple[str, ...], allowed: frozenset[tuple[str, ...]]) -> bool:
    if len(cluster) > MAX_CLUSTER:
        return False
    for bad in ILLEGAL_CLUSTERS:
        n = len(bad)
        if any(cluster[s:s + n] == bad for s in range(len(cluster) - n + 1)):
            return False
    return canonical(cluster) in allowed


def surface(tokens: Sequence[Token], labels: Sequence[int]) -> list[tuple[list[str], list[bool]]]:
    """Apply 3-class schwa labels; return per compound member (symbols, touched)."""
    it = iter(labels)
    members: list[tuple[list[str], list[bool]]] = [([], [])]
    for tok in tokens:
        if tok.symbol == "-":
            members.append(([], []))
            continue
        syms, touched = members[-1]
        if tok.schwa:
            label = next(it)
            if label == DELETE:
                if touched:
                    touched[-1] = True
                continue
            syms.append("@" if label == WEAK else "a")
            touched.append(False)
        elif tok.symbol != NASALIZATION:
            syms.append(tok.symbol)
            touched.append(False)
    return [m for m in members if m[0]]


def is_legal(tokens: Sequence[Token], labels: Sequence[int], attested: Attested) -> bool:
    """True if every cluster *created by a deletion* is attested at its position."""
    for syms, touched in surface(tokens, labels):
        for where, cluster, hit in _runs(syms, touched):
            if hit and not _cluster_legal(cluster, attested[where]):
                return False
    return True


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #
def argmax_decode(probs: np.ndarray) -> tuple[int, ...]:
    """The single v2.1 decision rule: 3-class argmax per slot."""
    return tuple(int(p.argmax()) for p in probs)


def constrained_decode(
    tokens: Sequence[Token], probs: np.ndarray, attested: Attested, eps: float = 1e-9,
) -> tuple[tuple[int, ...], bool]:
    """Best legal joint labelling. Returns (labels, constraint_changed_it).

    Per slot the two choices are DELETE (score log P(DEL)) or the better of
    KEEP/WEAK (score log max(P(KEEP), P(WEAK))), so the unconstrained optimum
    is exactly ``argmax_decode``. If no pattern is legal (rare: e.g. clusters
    already written in the spelling are unattested), the argmax is returned.
    """
    best_free = argmax_decode(probs)
    if is_legal(tokens, best_free, attested):
        return best_free, False
    retain = [KEEP if p[KEEP] >= p[WEAK] else WEAK for p in probs]
    logp = np.log(np.maximum(probs, eps))
    scored = []
    for pattern in itertools.product((0, 1), repeat=len(probs)):
        labels = tuple(DELETE if d else retain[k] for k, d in enumerate(pattern))
        score = float(sum(logp[k, lab] for k, lab in enumerate(labels)))
        scored.append((score, labels))
    scored.sort(key=lambda x: -x[0])
    for _, labels in scored:
        if is_legal(tokens, labels, attested):
            return labels, labels != best_free
    return best_free, False


def to_binary(labels: Sequence[int]) -> tuple[int, ...]:
    return tuple(int(lab == DELETE) for lab in labels)


def word_confidence(probs: np.ndarray, labels: Sequence[int]) -> float:
    """Probability that the word's delete/retain pattern is right (slots assumed independent)."""
    conf = 1.0
    for p, lab in zip(probs, labels):
        conf *= p[DELETE] if lab == DELETE else 1.0 - p[DELETE]
    return float(conf)


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def ensemble_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """logits: (n_models, n_slots, 3) -> averaged probabilities (n_slots, 3)."""
    return softmax(logits, temperature).mean(axis=0)


def fit_temperature(logits: list[np.ndarray], labels: list[Sequence[int]],
                    grid: Iterable[float] = np.round(np.arange(0.5, 3.01, 0.05), 2)) -> dict:
    """Pick the temperature that minimises dev NLL of the *ensemble* probabilities."""
    gold = np.concatenate([np.asarray(y) for y in labels])
    stacked = np.concatenate(logits, axis=1)          # (n_models, total_slots, 3)
    best = None
    for t in grid:
        p = ensemble_probs(stacked, float(t))
        nll = float(-np.log(np.maximum(p[np.arange(len(gold)), gold], 1e-12)).mean())
        if best is None or nll < best[1]:
            best = (float(t), nll)
    p1 = ensemble_probs(stacked, 1.0)
    nll1 = float(-np.log(np.maximum(p1[np.arange(len(gold)), gold], 1e-12)).mean())
    return {"temperature": best[0], "dev_nll": best[1], "dev_nll_at_T1": nll1}


def ece(probs: np.ndarray, gold: np.ndarray, bins: int = 15) -> dict:
    """Expected calibration error of the top-class probability (3-class, per slot)."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == gold).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total, table = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if not m.any():
            continue
        gap = abs(conf[m].mean() - correct[m].mean())
        total += m.mean() * gap
        table.append({"bin": [round(float(lo), 3), round(float(hi), 3)], "n": int(m.sum()),
                      "confidence": float(conf[m].mean()), "accuracy": float(correct[m].mean())})
    return {"ece": float(total), "bins": table}


def coverage_curve(confidence: np.ndarray, correct: np.ndarray,
                   coverages=(1.0, 0.98, 0.95, 0.9, 0.8, 0.7)) -> list[dict]:
    """Accuracy on the most confident fraction of words (selective prediction)."""
    order = np.argsort(-confidence, kind="stable")
    out = []
    for c in coverages:
        k = max(1, int(math.floor(c * len(order))))
        out.append({"coverage": c, "words": k, "accuracy": float(correct[order[:k]].mean())})
    return out


def choose_fallback_threshold(confidence: np.ndarray, model_correct: np.ndarray,
                              rule_correct: np.ndarray,
                              quantiles=(0.0, 0.01, 0.02, 0.05, 0.1, 0.2)) -> dict:
    """On dev: below which word confidence should the rule replace the model?

    Candidate thresholds are dev-confidence quantiles; 0.0 means "never fall back".
    Ties go to the smaller fallback fraction.
    """
    best = None
    rows = []
    for q in quantiles:
        tau = 0.0 if q == 0 else float(np.quantile(confidence, q))
        use_rule = confidence < tau
        acc = float(np.where(use_rule, rule_correct, model_correct).mean())
        rows.append({"quantile": q, "threshold": tau, "fallback_fraction": float(use_rule.mean()),
                     "dev_word_exact": acc})
        if best is None or acc > best["dev_word_exact"] + 1e-12:
            best = rows[-1]
    return {"selected": best, "candidates": rows}
