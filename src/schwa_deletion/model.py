"""PyTorch BiLSTM sequence tagger for schwa deletion.

Why a BiLSTM instead of v1's logistic regression?
* v1 described each schwa with a hand-picked +-4 token window, scored each
  schwa *independently*. Hindi schwa deletion is a sequential, right-to-left
  process: whether one schwa survives depends on what happens to its
  neighbours. A bidirectional LSTM reads the whole word in both directions, so
  every decision can condition on the entire word, and learns its own features.
* v1 collapsed WEAK (reduced schwa) into KEEP. The tagger has a 3-way head
  (KEEP / WEAK / DELETE); binary DELETE metrics are derived from it so the
  numbers stay comparable with v1.
* Optional neuro-symbolic input: the Ohala rule's decision for each schwa is
  fed in as an extra embedding, so the network can learn *when to trust the
  rule* rather than rediscovering it (ablated in the report).
"""

from __future__ import annotations

import torch
from torch import nn

PAD, UNK = "<pad>", "<unk>"
SCHWA_SYMBOL = "ə"


def token_symbol(token) -> str:
    return SCHWA_SYMBOL if token.schwa else token.symbol


class Vocab:
    def __init__(self, symbols):
        self.itos = [PAD, UNK] + sorted(set(symbols) - {PAD, UNK})
        self.stoi = {s: i for i, s in enumerate(self.itos)}

    def encode(self, tokens) -> list[int]:
        return [self.stoi.get(token_symbol(t), 1) for t in tokens]

    def __len__(self) -> int:
        return len(self.itos)


class SchwaTagger(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_labels: int = 3,
        emb_dim: int = 64,
        hidden: int = 128,
        layers: int = 2,
        dropout: float = 0.3,
        use_rule: bool = True,
    ):
        super().__init__()
        self.use_rule = use_rule
        self.embed = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        # rule feature: 0 = not a schwa, 1 = rule says KEEP, 2 = rule says DELETE
        self.rule_embed = nn.Embedding(3, 16) if use_rule else None
        # relative position helps with word-final / word-initial effects
        self.pos_embed = nn.Embedding(4, 8)  # first, middle, last, pad
        in_dim = emb_dim + 8 + (16 if use_rule else 0)
        self.lstm = nn.LSTM(
            in_dim, hidden, num_layers=layers, bidirectional=True,
            batch_first=True, dropout=dropout if layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_labels),
        )

    def forward(self, ids, rule, pos, lengths):
        parts = [self.embed(ids), self.pos_embed(pos)]
        if self.use_rule:
            parts.append(self.rule_embed(rule))
        x = self.dropout(torch.cat(parts, dim=-1))
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        h, _ = self.lstm(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=ids.size(1))
        return self.out(self.dropout(h))  # (batch, seq, n_labels)
