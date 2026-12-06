"""Predict schwa deletion for Hindi words with the trained BiLSTM ensemble.

    python -m schwa_deletion.predict कमरा नमकीन समझना
    python -m schwa_deletion.predict            # interactive
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .alignment import LABELS, AlignmentError, orthographic_tokens
from .data import Word
from .model import SchwaTagger, Vocab
from .rules import ohala_style as ohala_tokens  # the feature the saved model was trained with
from .train import predict_probs

ROOT = Path(__file__).resolve().parents[2]


def load(path: Path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    vocab = Vocab([])
    vocab.itos = blob["vocab"]
    vocab.stoi = {s: i for i, s in enumerate(vocab.itos)}
    models = []
    for sd in blob["state_dicts"]:
        m = SchwaTagger(len(vocab), use_rule=blob["use_rule"])
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    return models, vocab


def analyse(word: str, models, vocab) -> dict:
    tokens = tuple(orthographic_tokens(word))
    w = Word(word, "", tokens, tuple(0 for t in tokens if t.schwa), 0)
    if not w.schwa_positions:
        return {"word": word, "slots": [], "pronunciation": " ".join(t.symbol for t in tokens if t.symbol != "-")}
    probs = predict_probs(models, [w], vocab)[0]
    rule = ohala_tokens(tokens)
    slots, decided = [], {}
    for k, pos in enumerate(w.schwa_positions):
        label = LABELS[int(probs[k].argmax())]
        decided[pos] = label
        slots.append({
            "consonant": tokens[pos].context, "label": label,
            "p": {name: float(probs[k][j]) for j, name in enumerate(LABELS)},
            "rule": "DELETE" if rule[k] else "KEEP",
        })
    phones = []
    for i, t in enumerate(tokens):
        if t.symbol == "-":
            continue
        if t.schwa:
            if decided[i] == "DELETE":
                continue
            phones.append("ə" if decided[i] == "WEAK" else "a")
        else:
            phones.append(t.symbol)
    return {"word": word, "slots": slots, "pronunciation": " ".join(phones)}


def show(result: dict) -> None:
    print(f"\n{result['word']}  ->  /{result['pronunciation']}/")
    if not result["slots"]:
        print("  (no inherent schwas)")
        return
    print("  #  after  model    P(KEEP) P(WEAK) P(DEL)  Ohala-style")
    for i, s in enumerate(result["slots"], 1):
        flag = "" if (s["label"] == "DELETE") == (s["rule"] == "DELETE") else "  <- disagrees"
        print(f"  {i}  {s['consonant']:<5}  {s['label']:<7}  {s['p']['KEEP']:.2f}    "
              f"{s['p']['WEAK']:.2f}    {s['p']['DELETE']:.2f}    {s['rule']}{flag}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Hindi schwa deletion with a BiLSTM ensemble.")
    ap.add_argument("words", nargs="*")
    ap.add_argument("--model", type=Path, default=ROOT / "models/bilstm_ensemble.pt")
    args = ap.parse_args()
    models, vocab = load(args.model)
    if args.words:
        for word in args.words:
            try:
                show(analyse(word, models, vocab))
            except AlignmentError as e:
                print(f"{word}: {e}")
        return
    print("Enter a Hindi word (empty line to quit).")
    while True:
        try:
            word = input("Hindi word> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not word:
            break
        try:
            show(analyse(word, models, vocab))
        except AlignmentError as e:
            print(f"Could not analyse: {e}")


if __name__ == "__main__":
    main()
