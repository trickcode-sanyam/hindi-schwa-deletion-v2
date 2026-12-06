"""Ohala's (1983) Hindi schwa-deletion rule, implemented from published statements.

Sources (Ohala's book itself, *Aspects of Hindi Phonology*, Motilal Banarsidass,
was not available; everything below is taken from works that quote it):

[C04] Choudhury, Basu & Sarkar (2004), "A Diachronic Approach for Schwa
      Deletion in Indo Aryan Languages", ACL SIGPHON workshop, §2, p. 21:
          "Ohala (1983) has summarized the rule for schwa deletion in Hindi as
           ə → φ / VC __ CV
           Condition 1: There may be no morpheme boundary in the environment
           to the left.
           Condition 2: The output of the rule should not violate the
           phonotactic constraints of Hindi
           Convention: The rule applies from right to left"
[N04] Narasimhan, Sproat & Kiraz (2004), "Schwa-Deletion in Hindi
      Text-to-Speech Synthesis", Int. J. Speech Technology 7:319-333.
      §3.3 p. 326 cites "Ohala (1983: 139-140)" and gives a "(slightly
      modified)" version:  a → [NullV] / V C (C) ? [++]? C [++]? V
      (left context may be a consonant cluster; optional morpheme boundaries
      only on the right; "marked to apply from right to left"). It also gives
      Ohala's example jangalii → janglii (VCCaCV, "Ohala, 1983:128").
      §3.5 pp. 327-328: illegal-cluster filter "derived ... from Ohala (1983)"
      (only a partial list is printed). p. 324: "every schwa in the final
      position of orthographic words is elided in Hindi".
[C03] Choudhury (2003), "Rule Based Grapheme to Phoneme Mapping for Hindi
      Speech Synthesis", §3 contexts 2 and 3: the final schwa is retained
      after a consonant cluster ending in y, r, l or v (kaavya, shukla,
      mitra-type words), and after y preceded by a high vowel (priya).
      [C04] §5.2 also states "the maximum length of allowable consonant
      clusters for IAL is three".

What is implemented exactly vs approximately is listed in ``CONDITIONS``.

Design decisions were fixed before looking at test results:
* Left context V C(C): [N04]'s cluster version, because the only Ohala example
  available for a multi-consonant left context (jangalii, Ohala 1983:128 via
  [N04]) needs it. The literal "VC" reading of [C04] is kept as the
  ``left_cluster=False`` ablation.
* Right context C V where V is any *surviving* vowel, schwa included. [N04]'s
  prose says "(non-schwa) vowel", but its own example ajagar → ajgar (p. 324)
  and [C04]'s formula need a schwa to count, so the formula is followed.
* Morpheme boundaries block only when they fall inside the left environment
  (between V and the schwa) [C04 Condition 1; N04 p. 326].
* Hyphenated spellings are compounds. [N04] §4 handles compound members as
  separate morphemes whose final schwa deletes, the same as treating the
  hyphen as a word boundary (the convention of the old rule).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from .alignment import MATRAS, NUKTA, VIRAMA, VOWEL_SYMBOLS, Token, orthographic_tokens

NASALIZATION = "~"
HIGH_VOWELS = {"i", "ii", "u", "uu"}
FINAL_RETAIN_AFTER_CLUSTER = {"y", "r", "l", "v"}          # [C03] context 3
MAX_CLUSTER = 3                                             # [C04] §5.2

# Illegal clusters printed in [N04] (§3.5 pp. 327-328 and §5 p. 330), in this
# project's symbols. [N04] says its full list is derived from Ohala (1983)
# but prints only these. Their legal exceptions (r-th-n, mt, rth, jn, hr) are
# not listed here, so they are allowed anyway.
ILLEGAL_CLUSTERS: tuple[tuple[str, ...], ...] = (
    ("r", "g", "m"),          # sargamE
    ("d", "r", "k"),          # adrakE
    ("l", "g", "m"),          # shalgamE
    ("r", "v", "tt"),         # karwaTE  (rw[t.])
    ("r", "k", "tt"),         # karkaTii (rk[t.])
    ("d", "r", "t"),          # kudratii
    ("s", "t", "k", "sh"),    # hastakshep (stks.)
)

CONDITIONS = {
    "context V C _ C V": "exact formula of [C04]; left cluster C(C) as in [N04] (ablation: single C)",
    "right-to-left, one deletion at a time": "exact ([C04] Convention; [N04] p. 326)",
    "no morpheme boundary in the left environment": "approximate: boundaries are unknown in the data; "
        "spelling hyphens + a prefix/suffix list (oracle variant: dictionary pronunciation hyphens)",
    "output obeys Hindi phonotactics": "approximate: <=3 consonants [C04], [N04]'s printed illegal "
        "clusters, and clusters attested intervocalically in training-split pronunciations",
    "word-final schwa": "not part of the quoted rule; deleted [N04 p. 324] except [C03] contexts 2-3",
}


def _is_vowel(tok: Token) -> bool:
    return tok.symbol in VOWEL_SYMBOLS


def _is_consonant(tok: Token) -> bool:
    return tok.symbol not in VOWEL_SYMBOLS and tok.symbol not in {NASALIZATION, "-"}


def _segments(tokens: Sequence[Token]) -> list[list[int]]:
    segs: list[list[int]] = [[]]
    for i, tok in enumerate(tokens):
        if tok.symbol == "-":
            segs.append([])
        else:
            segs[-1].append(i)
    return [s for s in segs if s]


def final_schwa_retained(tokens: Sequence[Token], seg: list[int]) -> bool:
    """[C03] contexts 2 and 3 for the last schwa of a word (or compound member)."""
    if len(seg) < 3:
        return False
    carrier, before = tokens[seg[-2]], tokens[seg[-3]]
    if carrier.symbol in FINAL_RETAIN_AFTER_CLUSTER and _is_consonant(before):
        return True                                   # kaavya, shukla, mitra, ashva
    k = len(seg) - 3
    while k >= 0 and tokens[seg[k]].symbol == NASALIZATION:
        k -= 1
    return carrier.symbol == "y" and k >= 0 and tokens[seg[k]].symbol in HIGH_VOWELS  # priya


def cluster_ok(
    cluster: tuple[str, ...],
    allowed: frozenset[tuple[str, ...]] | None,
) -> bool:
    if len(cluster) > MAX_CLUSTER:
        return False
    for bad in ILLEGAL_CLUSTERS:
        n = len(bad)
        if any(cluster[s:s + n] == bad for s in range(len(cluster) - n + 1)):
            return False
    return allowed is None or cluster in allowed


def ohala_1983(
    tokens: Sequence[Token],
    boundaries: Iterable[int] = (),
    *,
    left_cluster: bool = True,
    allowed_clusters: frozenset[tuple[str, ...]] | None = None,
    phonotactics: bool = True,
    final_exceptions: bool = True,
) -> list[int]:
    """Return 1 (DELETE) / 0 (KEEP) for each schwa token, in order.

    ``boundaries``: token indices b such that a morpheme boundary lies
    immediately before ``tokens[b]`` (hyphens in ``tokens`` are word
    boundaries and need not be listed).
    """
    bounds = set(boundaries)
    deleted: set[int] = set()

    def vowel_now(i: int) -> bool:
        return _is_vowel(tokens[i]) and i not in deleted

    for seg in _segments(tokens):
        # Word-final schwa first: it is the rightmost schwa, so right-to-left
        # application handles it before any medial one.
        last = seg[-1]
        if tokens[last].schwa and not (final_exceptions and final_schwa_retained(tokens, seg)):
            deleted.add(last)

        for k in range(len(seg) - 2, 0, -1):
            i = seg[k]
            if not tokens[i].schwa or i in deleted:
                continue
            # Left environment: V C(C) _   (nasalisation "~" belongs to its vowel)
            left_cons: list[int] = []
            j = k - 1
            while j >= 0 and _is_consonant(tokens[seg[j]]):
                left_cons.append(seg[j])
                j -= 1
            while j >= 0 and tokens[seg[j]].symbol == NASALIZATION:
                j -= 1
            if j < 0 or not vowel_now(seg[j]):
                continue
            if not left_cons or len(left_cons) > (2 if left_cluster else 1):
                continue
            v_idx = seg[j]
            # Condition 1: no morpheme boundary in the left environment.
            if any(v_idx < b <= left_cons[0] for b in bounds):
                continue
            # Right environment: _ C V  (V any surviving vowel, schwa included)
            if k + 2 >= len(seg):
                continue
            c_right, v_right = seg[k + 1], seg[k + 2]
            if not _is_consonant(tokens[c_right]) or not vowel_now(v_right):
                continue
            # Condition 2: the cluster created must be phonotactically legal.
            cluster = tuple(tokens[c].symbol for c in reversed(left_cons)) + (tokens[c_right].symbol,)
            if phonotactics and not cluster_ok(cluster, allowed_clusters):
                continue
            deleted.add(i)
    return [int(i in deleted) for i, tok in enumerate(tokens) if tok.schwa]


# --------------------------------------------------------------------------- #
# Phonotactics: clusters attested in dictionary pronunciations
# --------------------------------------------------------------------------- #
def intervocalic_clusters(pronunciation: str) -> set[tuple[str, ...]]:
    """Maximal consonant runs between two vowels in a source pronunciation."""
    toks = [t for t in pronunciation.replace(". ", "").split() if t not in {"-", NASALIZATION}]
    out: set[tuple[str, ...]] = set()
    run: list[str] = []
    seen_vowel = False
    for t in toks:
        if t in VOWEL_SYMBOLS:
            if seen_vowel and len(run) >= 2:
                out.add(tuple(run))
            run, seen_vowel = [], True
        else:
            run.append(t)
    return out


def attested_clusters(pronunciations: Iterable[str]) -> frozenset[tuple[str, ...]]:
    found: set[tuple[str, ...]] = set()
    for p in pronunciations:
        found |= intervocalic_clusters(p)
    return frozenset(found)


# --------------------------------------------------------------------------- #
# Approximate morphology from the spelling alone
# --------------------------------------------------------------------------- #
# Candidate prefixes: the Sanskrit upasargas, [N04]'s printed list (antar,
# anu, para, pari, ku, saha; p. 327), and common Hindi/Perso-Arabic prefixes.
# Which of them are *used* is decided on the training split only (see
# ``select_affixes``), never on test words.
CANDIDATE_PREFIXES = (
    "अति", "अधि", "अनु", "अप", "अपि", "अभि", "अव", "आ", "उत्", "उद्", "उप",
    "दुर्", "दुस्", "दुष्", "नि", "निर्", "निस्", "निष्", "परा", "परि", "प्र",
    "प्रति", "वि", "सम्", "सं", "सु", "अंतर्", "अन्तर्", "कु", "सह", "पर",
    "अ", "अन", "स", "महा", "स्व", "सत्", "सद्", "बे", "ना", "ला", "बद", "कम",
    "ग़ैर", "हम", "हर", "दर", "बा",
)
# Candidate consonant-initial derivational suffixes with a schwa in their first
# syllable. Only suffixes shaped C a C V can change the rule's output: the
# boundary before them is in the left environment of their first schwa.
CANDIDATE_SUFFIXES = ("करण", "जनक", "तया", "पना", "पन", "कर", "वत", "मय", "गत", "तर", "तम")
MIN_REMAINDER = 3   # [N04] p. 327: at least three characters must follow a prefix
_NON_INITIAL = set(MATRAS) | {VIRAMA, NUKTA, "ं", "ँ", "ः"}


def prefix_boundary(spelling: str, prefixes: Iterable[str]) -> int | None:
    """Token index after the longest matching prefix, or None."""
    word = spelling.split("-")[0]
    for pre in sorted(prefixes, key=len, reverse=True):
        if not word.startswith(pre) or len(word) - len(pre) < MIN_REMAINDER:
            continue
        if word[len(pre)] in _NON_INITIAL:      # prefix must end at an akshara boundary
            continue
        return len(orthographic_tokens(pre))
    return None


def suffix_boundary(spelling: str, suffixes: Iterable[str]) -> int | None:
    """Token index where the longest matching suffix starts, or None."""
    word = spelling.split("-")[-1]
    offset = len(orthographic_tokens(spelling)) - len(orthographic_tokens(word))
    for suf in sorted(suffixes, key=len, reverse=True):
        stem = word[: len(word) - len(suf)]
        if not word.endswith(suf) or len(stem) < MIN_REMAINDER or stem[-1] == VIRAMA:
            continue
        return offset + len(orthographic_tokens(stem))
    return None


def spelling_boundaries(spelling: str, prefixes: Iterable[str], suffixes: Iterable[str]) -> set[int]:
    out = set()
    p = prefix_boundary(spelling, prefixes)
    if p is not None:
        out.add(p)
    s = suffix_boundary(spelling, suffixes)
    if s is not None:
        out.add(s)
    return out


def select_affixes(words, candidates, finder, min_support: int = 20, min_precision: float = 0.5):
    """Keep candidates whose boundary the dictionary marks in >= ``min_precision``
    of the *training* words they match (dictionary marks = pronunciation hyphens).
    Returns (kept, stats)."""
    stats = {}
    for cand in candidates:
        n = hit = 0
        for w in words:
            b = finder(w.spelling, [cand])
            if b is None:
                continue
            n += 1
            hit += int(b in w.extra.get("pron_boundaries", ()))
        stats[cand] = {"matches": n, "dictionary_marks_boundary": hit,
                       "precision": hit / n if n else 0.0}
    kept = [c for c, s in stats.items() if s["matches"] >= min_support and s["precision"] >= min_precision]
    return kept, stats
