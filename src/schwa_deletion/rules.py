"""Rule baselines operating on the *same tokens* the models see.

v1's rule worked on consonant "slots" from a separate parser. That had two
problems: (1) the rule and the model could disagree on how many schwas a word
has, so the rule was silently skipped for some test words; (2) a slot only knew
whether its neighbour "had a vowel", so it could not see consonant clusters or
word-initial independent vowels (अ, इ ...), which is exactly the environment
Ohala's rule is stated in.

``ohala_style`` (formerly ``ohala_tokens``; the old name is kept as an alias
because the saved BiLSTM was trained with it as an input feature) applies a
*simplified* version of Ohala (1983)'s condition on the phone sequence:
delete ə in  V C _ C V  with exactly one consonant on each side (scanning
right to left, so earlier deletions feed later decisions), plus deletion of
every word-final ə. Hyphens in the spelling are word boundaries. It has no
morpheme-boundary condition, no phonotactic condition and no exceptions for
word-final schwa after clusters.

The faithful version, with Ohala's conditions and citations, is
``ohala.ohala_1983``. The original v1 slot-based rule is kept in ``rule.py``.
"""

from __future__ import annotations

from .alignment import NASALS, VOWEL_SYMBOLS, Token
from .rule import SCHWA as SLOT_SCHWA
from .rule import ohala_delete, parse_slots


def _is_vowel(token: Token, deleted: set[int], index: int) -> bool:
    return token.symbol in VOWEL_SYMBOLS and index not in deleted


def ohala_style(tokens: tuple[Token, ...] | list[Token]) -> list[int]:
    """Return 1 (DELETE) / 0 (KEEP) for each schwa token, in order."""
    deleted: set[int] = set()
    # Split on hyphens: each compound member is its own phonological word.
    segments: list[list[int]] = [[]]
    for i, tok in enumerate(tokens):
        if tok.symbol == "-":
            segments.append([])
        else:
            segments[-1].append(i)

    for seg in segments:
        if not seg:
            continue
        if tokens[seg[-1]].schwa:
            deleted.add(seg[-1])
        for k in range(len(seg) - 2, -1, -1):
            i = seg[k]
            if not tokens[i].schwa or i in deleted:
                continue
            # Left: the consonant carrying this schwa must be preceded by a
            # vowel (nasalisation "~" belongs to the preceding vowel).
            left = k - 2
            while left >= 0 and tokens[seg[left]].symbol == "~":
                left -= 1
            left_ok = (
                k >= 1 and left >= 0
                and _is_vowel(tokens[seg[left]], deleted, seg[left])
            )
            # Right: exactly one consonant, then a surviving vowel.
            right_ok = (
                k + 2 < len(seg)
                and tokens[seg[k + 1]].symbol not in VOWEL_SYMBOLS | NASALS - {"n", "m"}
                and not tokens[seg[k + 1]].schwa
                and _is_vowel(tokens[seg[k + 2]], deleted, seg[k + 2])
            )
            if left_ok and right_ok:
                deleted.add(i)
    return [int(i in deleted) for i, tok in enumerate(tokens) if tok.schwa]


ohala_tokens = ohala_style   # backward-compatible name (BiLSTM rule feature)


def v1_slot_rule(word: str, n_schwas: int) -> list[int] | None:
    """The v1 baseline, or None when its parser disagrees on schwa count."""
    slots = parse_slots(word)
    positions = [i for i, s in enumerate(slots) if s.vowel == SLOT_SCHWA]
    if len(positions) != n_schwas:
        return None
    deletions = ohala_delete(slots)
    return [int(deletions[i]) for i in positions]
