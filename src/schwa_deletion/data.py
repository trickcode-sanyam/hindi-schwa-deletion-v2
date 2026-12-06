"""Load the dictionary, align it, and build leakage-resistant splits."""

from __future__ import annotations

import csv
import random
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .alignment import LABELS, AlignmentError, Token, align_pronunciation, orthographic_tokens

LABEL_ID = {name: i for i, name in enumerate(LABELS)}  # KEEP 0, WEAK 1, DELETE 2
DELETE = LABEL_ID["DELETE"]


@dataclass
class Word:
    spelling: str
    pronunciation: str
    tokens: tuple[Token, ...]
    labels: tuple[int, ...]          # 3-class, one per schwa token
    repair_cost: int
    family: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def schwa_positions(self) -> list[int]:
        return [i for i, t in enumerate(self.tokens) if t.schwa]

    @property
    def binary(self) -> tuple[int, ...]:
        return tuple(int(label == DELETE) for label in self.labels)


def load_words(source: Path) -> tuple[list[Word], dict[str, int]]:
    words: list[Word] = []
    counts: Counter = Counter()
    seen: set[tuple[str, str]] = set()
    with source.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            spelling = (row.get("hindi") or "").strip()
            pron = (row.get("phon") or "").strip()
            if not spelling or not pron or (spelling, pron) in seen:
                continue
            seen.add((spelling, pron))
            counts["unique_pairs"] += 1
            try:
                aligned = align_pronunciation(spelling, pron)
                tokens = tuple(orthographic_tokens(spelling))
            except AlignmentError:
                counts["alignment_failures"] += 1
                continue
            if not aligned.labels:
                counts["no_schwa_words"] += 1
                continue
            counts["aligned_words"] += 1
            counts[f"repair_cost_{aligned.repair_cost}"] += 1
            counts["schwa_slots"] += len(aligned.labels)
            for label in aligned.labels:
                counts[f"label_{label}"] += 1
            words.append(Word(
                spelling, pron, tokens,
                tuple(LABEL_ID[label] for label in aligned.labels),
                aligned.repair_cost,
                extra={"pron_boundaries": aligned.pron_boundaries},
            ))
    assign_families(words)
    counts["families"] = len({w.family for w in words})
    return words, dict(counts)


def _key(spelling: str) -> str:
    return unicodedata.normalize("NFC", spelling).replace("-", "")


def assign_families(words: list[Word], min_len: int = 3) -> None:
    """Group morphologically related words so they never straddle splits.

    The source has no root IDs. As a transparent proxy, a word's family is the
    *shortest* other headword (>= ``min_len`` code points) that is a prefix of
    it, followed transitively. So कमल, कमला, कमलनयन, कमल-नाल share a
    family, as do inflections like बनाना / बनाया. This is stricter than v1's
    split by exact spelling, where कमल could be in train and कमला in test.
    """
    vocab = {_key(w.spelling) for w in words}
    parent: dict[str, str] = {}

    def root(key: str) -> str:
        seen = []
        while key in parent and parent[key] != key:
            seen.append(key)
            key = parent[key]
        for s in seen:
            parent[s] = key
        return key

    for key in sorted(vocab, key=len):
        parent.setdefault(key, key)
        for cut in range(min_len, len(key)):
            if key[:cut] in vocab:
                parent[key] = root(key[:cut])
                break
    for w in words:
        w.family = root(_key(w.spelling))


def split(words: list[Word], by: str, seed: int, ratios=(0.8, 0.1, 0.1)):
    """80/10/10 split grouped by ``by`` ('family' or 'spelling')."""
    groups: dict[str, list[Word]] = defaultdict(list)
    for w in words:
        groups[w.family if by == "family" else w.spelling].append(w)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    # Fill by *word count*, so one big family cannot skew the ratios much.
    total = len(words)
    out: list[list[Word]] = [[], [], []]
    bounds = [ratios[0] * total, (ratios[0] + ratios[1]) * total]
    filled = 0
    for key in keys:
        bucket = 0 if filled < bounds[0] else 1 if filled < bounds[1] else 2
        out[bucket].extend(groups[key])
        filled += len(groups[key])
    return out[0], out[1], out[2]
