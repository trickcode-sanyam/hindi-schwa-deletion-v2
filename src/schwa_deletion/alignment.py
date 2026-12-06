"""Align dictionary pronunciations to written Hindi schwas (v2).

What changed from v1
--------------------
v1 used a greedy left-to-right matcher that gave up on the first non-schwa
mismatch, discarding 1,115 entries (3.4%). Most of those failures were
*systematic* and unrelated to schwa:

* nukta written after a vowel sign (ड + ी + ़ instead of ड + ़ + ी);
* ज्ञ, which Hindi pronounces /gy/, not /jñ/;
* a source artefact where /j/ after a nasal is missing (अंजन -> "a n a n");
* allophonic or spelling variants (ड/ड़, क/क़, स/श, i/ii, u/uu ...).

v2 fixes the first two in the transliterator and replaces greedy matching with
a minimum-cost dynamic-programming alignment. Schwa operations (KEEP/WEAK/
DELETE) are free; *non-schwa* repairs cost 1 each and the total is capped
(``MAX_REPAIR_COST``). Because repairs never touch schwa tokens, recovering
these words adds training data without inventing schwa labels.

The ASCII symbols follow Aryaman Arora's ACL 2020 schwa-deletion project (MIT);
see THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

from dataclasses import dataclass
import unicodedata


CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "c", "छ": "ch", "ज": "j", "झ": "jh", "ञ": "?",
    "ट": "tt", "ठ": "tth", "ड": "dd", "ढ": "ddh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    "क़": "q", "ख़": "x", "ग़": "Gh", "ज़": "z", "ड़": "rr",
    "ढ़": "rrh", "फ़": "f",
}
VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ii", "उ": "u",
    "ऊ": "uu", "ए": "e", "ऐ": "E", "ऍ": "E", "ओ": "o",
    "औ": "O", "ऑ": "O", "ँ": "~", "ं": "ng",
}
MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ii", "ु": "u", "ू": "uu",
    "े": "e", "ै": "E", "ॅ": "E", "ो": "o", "ौ": "O", "ॉ": "O",
}
NUQTA_REPLACEMENTS = {
    "क": "क़", "ख": "ख़", "ग": "ग़", "ज": "ज़", "ड": "ड़",
    "ढ": "ढ़", "फ": "फ़",
}
NASAL_ASSIMILATION = {
    "k": "~", "kh": "~", "g": "ng", "gh": "ng", "ng": "ng",
    "c": "n", "ch": "n", "j": "n", "jh": "n", "n": "n",
    "tt": "n", "tth": "n", "dd": "n", "ddh": "n", "t": "n",
    "th": "n", "d": "n", "dh": "n", "p": "m", "ph": "m",
    "b": "m", "bh": "m", "m": "m", "y": "~", "r": "~",
    "l": "~", "v": "~", "sh": "n", "s": "n", "h": "~",
    "q": "~", "x": "~", "Gh": "ng", "f": "~", "z": "~",
    "rr": "~", "rrh": "~",
}
VIRAMA = "्"
NUKTA = "़"
SCHWA = "a"
WEAK = "@"
NASALS = {"~", "ng", "n", "m"}
VOWEL_SYMBOLS = {"a", "aa", "i", "ii", "u", "uu", "e", "E", "o", "O", WEAK}
SOURCE = "Arora et al. (2020), hindi/data/extra_large.csv (McGregor dictionary)"

# Non-schwa substitutions that are spelling/allophone variants, not errors.
_EQUIVALENT_GROUPS = [
    NASALS,
    {"dd", "rr"}, {"ddh", "rrh"}, {"k", "q"}, {"kh", "x"}, {"g", "Gh"},
    {"j", "z"}, {"ph", "f"}, {"s", "sh"},
    {"i", "ii"}, {"u", "uu"}, {"a", "aa"},
]
EQUIVALENT = {
    (a, b) for group in _EQUIVALENT_GROUPS for a in group for b in group if a != b
}
MAX_REPAIR_COST = 2
LABELS = ("KEEP", "WEAK", "DELETE")


@dataclass(frozen=True)
class Token:
    symbol: str
    schwa: bool = False
    context: str = ""        # the Devanagari consonant carrying this schwa
    anusvara: bool = False


@dataclass(frozen=True)
class Alignment:
    labels: tuple[str, ...]
    contexts: tuple[str, ...]
    repair_cost: int          # 0 = exact (v1 would also accept), >0 = repaired
    # Token indices (into ``orthographic_tokens(word)``, spelling hyphens
    # included) that the *pronunciation* field marks with a preceding "-".
    # McGregor uses these marks for morpheme boundaries (आलोक "aa - l o k").
    # They come from the same field as the gold labels, so they are only used
    # for the clearly labelled "oracle morphology" rule variant.
    pron_boundaries: tuple[int, ...] = ()


class AlignmentError(ValueError):
    """The pronunciation cannot be explained by schwa deletion (+ cheap repairs)."""


def orthographic_tokens(word: str) -> list[Token]:
    """Transliterate a Hindi spelling, keeping track of which `a`s are schwas."""
    word = unicodedata.normalize("NFC", word.strip())
    word = word.replace("ऋ", "रि").replace("ृ", "्रि")
    tokens: list[Token] = []
    for i, char in enumerate(word):
        if char.isspace() or char in {"।", "॥"}:
            continue
        if char == VIRAMA:
            if not tokens or not tokens[-1].schwa:
                raise AlignmentError(f"virama without an inherent schwa in {word!r}")
            tokens.pop()
        elif char == NUKTA:
            prev = word[i - 1] if i > 0 else ""
            if tokens and tokens[-1].schwa and prev in NUQTA_REPLACEMENTS:
                new = NUQTA_REPLACEMENTS[prev]
                tokens[-2] = Token(CONSONANTS[new])
                tokens[-1] = Token(SCHWA, schwa=True, context=new)
            elif tokens and prev in NUQTA_REPLACEMENTS and not tokens[-1].schwa:
                tokens[-1] = Token(CONSONANTS[NUQTA_REPLACEMENTS[prev]])
            elif prev in MATRAS and i >= 2 and word[i - 2] in NUQTA_REPLACEMENTS:
                # v2 fix: nukta typed after the vowel sign (ड + ी + ़).
                tokens[-2] = Token(CONSONANTS[NUQTA_REPLACEMENTS[word[i - 2]]])
            elif tokens and tokens[-1].symbol in VOWEL_SYMBOLS | NASALS:
                pass  # stray nukta on a vowel: no segmental effect
            else:
                raise AlignmentError(f"unattached nukta in {word!r}")
        elif char == "-":
            tokens.append(Token("-"))
        elif char == "ञ" and i >= 2 and word[i - 1] == VIRAMA and word[i - 2] == "ज":
            # v2 fix: ज्ञ is pronounced /gy/ in Hindi.
            tokens[-1] = Token("g")
            tokens.append(Token("y"))
            tokens.append(Token(SCHWA, schwa=True, context="ञ"))
        elif char in CONSONANTS:
            tokens.append(Token(CONSONANTS[char]))
            tokens.append(Token(SCHWA, schwa=True, context=char))
        elif char in VOWELS:
            tokens.append(Token(VOWELS[char], anusvara=(char == "ं")))
        elif char in MATRAS:
            if not tokens or not tokens[-1].schwa:
                raise AlignmentError(f"matra without a consonant in {word!r}")
            tokens.pop()
            tokens.append(Token(MATRAS[char]))
        elif char == "ः":
            tokens.append(Token("h"))
        else:
            raise AlignmentError(f"unsupported character {char!r} in {word!r}")

    # Anusvara assimilates to the following consonant (source convention).
    for j, token in enumerate(tokens):
        if token.anusvara:
            following = tokens[j + 1].symbol if j + 1 < len(tokens) else ""
            tokens[j] = Token(NASAL_ASSIMILATION.get(following, "~"))
    return tokens


def _skippable(expected: list[Token], i: int) -> bool:
    """Non-schwa tokens the source sometimes omits (documented artefacts)."""
    sym = expected[i].symbol
    prev = expected[i - 1].symbol if i > 0 else ""
    nxt = expected[i + 1].symbol if i + 1 < len(expected) else ""
    return (
        sym == "~"
        or (sym == "j" and prev in NASALS)          # अंजन -> "a n a n"
        or (sym == "t" and prev == "s" and nxt == "r")  # अस्त्र -> "a s r @"
    )


def align_pronunciation(word: str, pronunciation: str) -> Alignment:
    """Minimum-cost alignment of spelling tokens to pronunciation tokens.

    Operations (cost): schwa->'a' KEEP (0), schwa->'@' WEAK (0), schwa->nothing
    DELETE (0, tiny tie-break), exact non-schwa match (0), equivalent variant
    (1), skip a documented-skippable token (1). Extra pronunciation tokens are
    never allowed, so a word cannot "explain away" material.
    """
    full = orthographic_tokens(word)
    full_index = [k for k, t in enumerate(full) if t.symbol != "-"]
    expected = [full[k] for k in full_index]
    raw = pronunciation.replace(". ", "").split()
    observed: list[str] = []
    hyphen_before: set[int] = set()   # observed indices preceded by "-"
    for t in raw:
        if t == "-":
            hyphen_before.add(len(observed))
        else:
            observed.append(t)
    n, m = len(expected), len(observed)
    INF = float("inf")
    eps = 1e-3  # prefer KEEP over DELETE when both explain the data equally
    cost = [[INF] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0

    def relax(i2, j2, c, op):
        if c < cost[i2][j2]:
            cost[i2][j2] = c
            back[i2][j2] = op

    for i in range(n + 1):
        for j in range(m + 1):
            c = cost[i][j]
            if c == INF or i == n:
                continue
            tok = expected[i]
            obs = observed[j] if j < m else None
            if tok.schwa:
                if obs == SCHWA:
                    relax(i + 1, j + 1, c, (i, j, "KEEP"))
                if obs == WEAK:
                    relax(i + 1, j + 1, c, (i, j, "WEAK"))
                relax(i + 1, j, c + eps, (i, j, "DELETE"))
            else:
                if obs == tok.symbol:
                    relax(i + 1, j + 1, c, (i, j, "MATCH"))
                elif obs is not None and (tok.symbol, obs) in EQUIVALENT:
                    relax(i + 1, j + 1, c + 1, (i, j, "SUB"))
                if _skippable(expected, i):
                    relax(i + 1, j, c + 1, (i, j, "SKIP"))

    total = cost[n][m]
    if total == INF or int(total) > MAX_REPAIR_COST:
        raise AlignmentError(
            f"no alignment within repair budget for {word!r} / {pronunciation!r}"
        )
    labels: list[str] = []
    contexts: list[str] = []
    boundaries: set[int] = set()
    i, j = n, m
    while (i, j) != (0, 0):
        pi, pj, op = back[i][j]
        if op in LABELS:
            labels.append(op)
            contexts.append(expected[pi].context)
        if pj != j and pj in hyphen_before and pj > 0:   # this op consumed observed[pj]
            k = full_index[pi]
            if k > 0 and full[k - 1].symbol != "-":        # spelling hyphens are already boundaries
                boundaries.add(k)
        i, j = pi, pj
    return Alignment(
        tuple(reversed(labels)), tuple(reversed(contexts)), int(total), tuple(sorted(boundaries))
    )
