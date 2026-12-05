"""A transparent, deliberately simplified Hindi schwa-deletion baseline.

We represent each Devanagari consonant as a slot containing its written
consonant and the vowel it bears: an explicit matra, inherent ``"ə"``, or
``None`` when a virama suppresses the vowel. The rule returns a parallel list
of booleans; ``True`` means delete that slot's inherent schwa.
"""

from __future__ import annotations

from dataclasses import dataclass
import unicodedata


SCHWA = "ə"
VIRAMA = "्"
NUKTA = "़"

# Independent vowel signs are not consonant slots. U+0915..U+0939 covers the
# standard Devanagari consonant letters, including ळ.
CONSONANTS = {chr(codepoint) for codepoint in range(0x0915, 0x093A)}
MATRA = {chr(codepoint) for codepoint in range(0x093E, 0x094D)}


@dataclass(frozen=True)
class Slot:
    consonant: str
    vowel: str | None


def parse_slots(word: str) -> list[Slot]:
    """Extract consonant-vowel slots from a Devanagari word.

    This starter parser is intentionally narrow: it models consonants, matras,
    virama, and nukta, and ignores other marks and punctuation. It does not
    infer morphology or provide a full Unicode grapheme-cluster analysis.
    """
    # NFD exposes nukta as a combining mark (e.g. क़ becomes क + ़), which
    # lets this simple parser keep it attached to the consonant slot.
    word = unicodedata.normalize("NFD", word)
    slots: list[Slot] = []
    i = 0
    while i < len(word):
        char = word[i]
        if char not in CONSONANTS:
            i += 1
            continue

        consonant = char
        i += 1
        if i < len(word) and word[i] == NUKTA:
            consonant += word[i]
            i += 1

        if i < len(word) and word[i] == VIRAMA:
            slots.append(Slot(consonant, None))
            i += 1
        elif i < len(word) and word[i] in MATRA:
            slots.append(Slot(consonant, word[i]))
            i += 1
        else:
            slots.append(Slot(consonant, SCHWA))
    return slots


def ohala_delete(slots: list[Slot]) -> list[bool]:
    """Return deletion decisions using the simplified Day 7 rule.

    The final inherent schwa is deleted first. We then scan right-to-left;
    a medial schwa is deleted when both neighboring slots currently bear a
    vowel. Updating decisions as we go makes the scan order explicit.
    """
    deleted = [False] * len(slots)
    if slots and slots[-1].vowel == SCHWA:
        deleted[-1] = True

    for i in range(len(slots) - 2, 0, -1):
        if slots[i].vowel != SCHWA:
            continue
        previous_has_vowel = slots[i - 1].vowel is not None and not deleted[i - 1]
        next_has_vowel = slots[i + 1].vowel is not None and not deleted[i + 1]
        if previous_has_vowel and next_has_vowel:
            deleted[i] = True
    return deleted
