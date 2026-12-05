"""v1's sparse logistic-regression tagger, reproduced as a baseline.

Same features and SGD as v1 (binary: WEAK counts as retained), retrained on
v2's data and splits so every system is compared on identical test words.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict


def features_for(tokens, focus: int) -> tuple[str, ...]:
    features = {f"focus_consonant={tokens[focus].context}"}
    for offset in range(-4, 5):
        if offset == 0:
            continue
        index = focus + offset
        value = "<BOS>" if index < 0 else "<EOS>" if index >= len(tokens) else tokens[index].symbol
        features.add(f"{'L' if offset < 0 else 'R'}{abs(offset)}={value}")
    features.add(f"start_distance={min(focus, 3)}")
    features.add(f"end_distance={min(len(tokens) - focus - 1, 3)}")
    features.add(f"token_count={min(len(tokens), 12)}")
    left = tokens[focus - 1].symbol if focus else "<BOS>"
    right = tokens[focus + 1].symbol if focus + 1 < len(tokens) else "<EOS>"
    features.add(f"left1_right1={left}|{right}")
    return tuple(features)


def _sigmoid(v: float) -> float:
    v = max(-30.0, min(30.0, v))
    return 1.0 / (1.0 + math.exp(-v))


class LogisticTagger:
    def __init__(self, epochs: int = 8, lr: float = 0.08, l2: float = 1e-4, seed: int = 2026):
        self.epochs, self.lr, self.l2, self.seed = epochs, lr, l2, seed
        self.weights: dict[str, float] = {}
        self.bias = 0.0

    def fit(self, words) -> "LogisticTagger":
        examples = [
            (features_for(w.tokens, i), y)
            for w in words for i, y in zip(w.schwa_positions, w.binary)
        ]
        weights: defaultdict[str, float] = defaultdict(float)
        bias = 0.0
        rng = random.Random(self.seed)
        order = list(range(len(examples)))
        for _ in range(self.epochs):
            rng.shuffle(order)
            for idx in order:
                feats, y = examples[idx]
                p = _sigmoid(bias + sum(weights[f] for f in feats))
                err = y - p
                bias += self.lr * err
                for f in feats:
                    weights[f] += self.lr * (err - self.l2 * weights[f])
        self.weights, self.bias = dict(weights), bias
        return self

    def predict(self, word) -> tuple[int, ...]:
        return tuple(
            int(_sigmoid(self.bias + sum(self.weights.get(f, 0.0) for f in features_for(word.tokens, i))) >= 0.5)
            for i in word.schwa_positions
        )
