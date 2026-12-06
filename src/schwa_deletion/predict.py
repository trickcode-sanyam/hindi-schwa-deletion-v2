"""Predict schwa deletion for Hindi words with the trained BiLSTM ensemble.

    python -m schwa_deletion.predict कमरा नमकीन समझना
    python -m schwa_deletion.predict            # interactive
    python -m schwa_deletion.predict --model models/bilstm_ensemble.pt ...   # the v2.0 model

The default model is v2.1 (``models/bilstm_v21.pt``, from ``schwa_deletion.v21``):
6-model ensemble, temperature-calibrated probabilities, the decoding chosen on
dev (phonotactically constrained or plain argmax), a word-level confidence,
and a fallback to Ohala's (1983) rule below the confidence threshold chosen on
dev. Falls back to the v2.0 file if the v2.1 one is missing.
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
V21_MODEL = ROOT / "models/bilstm_v21.pt"
V20_MODEL = ROOT / "models/bilstm_ensemble.pt"


def load(path: Path, with_blob: bool = False):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    vocab = Vocab([])
    vocab.itos = blob["vocab"]
    vocab.stoi = {s: i for i, s in enumerate(vocab.itos)}
    use_rule = blob["use_rule"]
    if isinstance(use_rule, bool):                      # v2.0: one flag for all models
        use_rule = [use_rule] * len(blob["state_dicts"])
    models = []
    for sd, ur in zip(blob["state_dicts"], use_rule):
        m = SchwaTagger(len(vocab), use_rule=ur)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    return (models, vocab, blob) if with_blob else (models, vocab)


def v21_decode(w: Word, models, vocab, blob) -> dict:
    """Calibrated probs, dev-chosen decoding, confidence and rule fallback (v2.1)."""
    from .decoding import argmax_decode, constrained_decode, ensemble_probs, word_confidence
    from .ohala import ohala_1983, spelling_boundaries
    from .v21 import predict_logits

    logits = predict_logits(models, [w], vocab)[0]
    probs = ensemble_probs(logits, blob["temperature"])
    attested = {k: frozenset(tuple(c) for c in v) for k, v in blob["attested"].items()}
    if blob["use_constraint"]:
        labels, changed = constrained_decode(w.tokens, probs, attested)
    else:
        labels, changed = argmax_decode(probs), False
    conf = word_confidence(probs, labels)
    r = blob["rule"]
    rule = ohala_1983(w.tokens, spelling_boundaries(w.spelling, r["prefixes"], r["suffixes"]),
                      allowed_clusters=frozenset(tuple(c) for c in r["allowed"]))
    fallback = conf < blob["fallback_threshold"]
    if fallback:
        labels = tuple(2 if d else 0 for d in rule)
    return {"probs": probs, "labels": labels, "rule": rule, "confidence": conf,
            "fallback": fallback, "constraint_changed": changed}


def analyse(word: str, models, vocab, blob=None) -> dict:
    tokens = tuple(orthographic_tokens(word))
    w = Word(word, "", tokens, tuple(0 for t in tokens if t.schwa), 0)
    if not w.schwa_positions:
        return {"word": word, "slots": [], "pronunciation": " ".join(t.symbol for t in tokens if t.symbol != "-")}
    extra = {}
    if blob is not None and "temperature" in blob:        # v2.1 model
        d = v21_decode(w, models, vocab, blob)
        probs, rule, chosen = d["probs"], d["rule"], d["labels"]
        extra = {"confidence": d["confidence"], "fallback": d["fallback"],
                 "constraint_changed": d["constraint_changed"], "rule_name": "Ohala 1983"}
    else:                                                 # v2.0 model
        probs = predict_probs(models, [w], vocab)[0]
        rule = ohala_tokens(tokens)
        chosen = tuple(int(p.argmax()) for p in probs)
    slots, decided = [], {}
    for k, pos in enumerate(w.schwa_positions):
        label = LABELS[chosen[k]]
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
    return {"word": word, "slots": slots, "pronunciation": " ".join(phones), **extra}


def show(result: dict) -> None:
    print(f"\n{result['word']}  ->  /{result['pronunciation']}/")
    if not result["slots"]:
        print("  (no inherent schwas)")
        return
    print(f"  #  after  model    P(KEEP) P(WEAK) P(DEL)  {result.get('rule_name', 'Ohala-style')}")
    for i, s in enumerate(result["slots"], 1):
        flag = "" if (s["label"] == "DELETE") == (s["rule"] == "DELETE") else "  <- disagrees"
        print(f"  {i}  {s['consonant']:<5}  {s['label']:<7}  {s['p']['KEEP']:.2f}    "
              f"{s['p']['WEAK']:.2f}    {s['p']['DELETE']:.2f}    {s['rule']}{flag}")
    if "confidence" in result:
        notes = [f"word confidence {result['confidence']:.2f}"]
        if result["constraint_changed"]:
            notes.append("phonotactic constraint changed the raw argmax")
        if result["fallback"]:
            notes.append("low confidence: using the rule's answer")
        print("  " + "; ".join(notes))


def main() -> None:
    ap = argparse.ArgumentParser(description="Hindi schwa deletion with a BiLSTM ensemble.")
    ap.add_argument("words", nargs="*")
    ap.add_argument("--model", type=Path, default=None, help="default: v2.1 model, else v2.0")
    args = ap.parse_args()
    if args.model is None:
        args.model = V21_MODEL if V21_MODEL.exists() else V20_MODEL
    models, vocab, blob = load(args.model, with_blob=True)
    if args.words:
        for word in args.words:
            try:
                show(analyse(word, models, vocab, blob))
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
            show(analyse(word, models, vocab, blob))
        except AlignmentError as e:
            print(f"Could not analyse: {e}")


if __name__ == "__main__":
    main()
