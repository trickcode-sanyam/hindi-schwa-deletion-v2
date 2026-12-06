"""Run the full v2 experiment: baselines, BiLSTM variants, splits, report.

    python -m schwa_deletion.train            # full run (~minutes on a laptop CPU)
    python -m schwa_deletion.train --quick    # 1 seed, few epochs (smoke test)
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .alignment import LABELS
from .data import DELETE, Word, load_words, split
from .logistic import LogisticTagger
from .model import SchwaTagger, Vocab, token_symbol
from .rules import ohala_style, v1_slot_rule

ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- #
# Tensors
# --------------------------------------------------------------------------- #
def style_rule_feature(w: Word) -> list[int]:
    """The rule feature the saved BiLSTM was trained with (old Ohala-style rule)."""
    return ohala_style(w.tokens)


def encode_batch(words: list[Word], vocab: Vocab, with_labels: bool = True, rule_fn=style_rule_feature):
    max_len = max(len(w.tokens) for w in words)
    B = len(words)
    ids = torch.zeros(B, max_len, dtype=torch.long)
    rule = torch.zeros(B, max_len, dtype=torch.long)
    pos = torch.full((B, max_len), 3, dtype=torch.long)
    labels = torch.full((B, max_len), -100, dtype=torch.long)  # ignored by loss
    lengths = torch.tensor([len(w.tokens) for w in words])
    for b, w in enumerate(words):
        n = len(w.tokens)
        ids[b, :n] = torch.tensor(vocab.encode(w.tokens))
        pos[b, :n] = 1
        pos[b, 0], pos[b, n - 1] = 0, 2
        positions = w.schwa_positions
        for p, r in zip(positions, rule_fn(w)):
            rule[b, p] = 1 + r
        if with_labels:
            for p, y in zip(positions, w.labels):
                labels[b, p] = y
    return ids, rule, pos, lengths, labels


def predict_probs(models: list[SchwaTagger], words: list[Word], vocab: Vocab, bs: int = 512,
                  rule_fn=style_rule_feature):
    """Average softmax over an ensemble; returns per-word arrays (n_schwa, 3)."""
    out: list[np.ndarray] = []
    for m in models:
        m.eval()
    with torch.no_grad():
        for s in range(0, len(words), bs):
            chunk = words[s:s + bs]
            ids, rule, pos, lengths, _ = encode_batch(chunk, vocab, with_labels=False, rule_fn=rule_fn)
            probs = sum(torch.softmax(m(ids, rule, pos, lengths), -1) for m in models) / len(models)
            for b, w in enumerate(chunk):
                out.append(probs[b, w.schwa_positions].numpy())
    return out


def to_binary(probs: np.ndarray) -> tuple[int, ...]:
    return tuple(int(p[DELETE] >= 0.5) for p in probs)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_bilstm(train, dev, vocab, seed, use_rule, epochs, patience=4, log=print,
                 rule_fn=style_rule_feature):
    torch.manual_seed(seed)
    random.seed(seed)
    model = SchwaTagger(len(vocab), use_rule=use_rule)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    # Pre-encode once; sort-ish batches by length for speed.
    order = sorted(range(len(train)), key=lambda i: len(train[i].tokens))
    batches = [order[i:i + 128] for i in range(0, len(order), 128)]
    encoded = [encode_batch([train[i] for i in b], vocab, rule_fn=rule_fn) for b in batches]
    best, best_state, bad, history = -1.0, None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        rng = random.Random(seed * 1000 + epoch)
        rng.shuffle(encoded)
        total = 0.0
        for ids, rule, pos, lengths, labels in encoded:
            opt.zero_grad()
            logits = model(ids, rule, pos, lengths)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
        dev_probs = predict_probs([model], dev, vocab, rule_fn=rule_fn)
        dev_exact = float(np.mean([to_binary(p) == w.binary for p, w in zip(dev_probs, dev)]))
        sched.step(dev_exact)
        history.append({"epoch": epoch, "train_loss": total / len(encoded), "dev_word_exact": dev_exact})
        log(f"    epoch {epoch:2d} loss {total / len(encoded):.4f} dev_exact {dev_exact:.4f}")
        if dev_exact > best:
            best, bad = dev_exact, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, history


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def binary_metrics(gold: list[tuple], pred: list[tuple]) -> dict:
    tp = fp = fn = tn = exact = 0
    for g, p in zip(gold, pred):
        exact += int(g == p)
        for a, b in zip(g, p):
            tp += a and b
            fp += (not a) and b
            fn += a and not b
            tn += (not a) and not b
    slots = tp + fp + fn + tn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "words": len(gold), "schwa_slots": slots,
        "word_exact_match": exact / len(gold),
        "slot_accuracy": (tp + tn) / slots,
        "delete_precision": prec, "delete_recall": rec,
        "delete_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
    }


def three_class_metrics(words: list[Word], probs: list[np.ndarray]) -> dict:
    gold = [y for w in words for y in w.labels]
    pred = [int(np.argmax(r)) for p in probs for r in p]
    out = {"slot_accuracy_3class": float(np.mean([g == p for g, p in zip(gold, pred)]))}
    f1s = {}
    for k, name in enumerate(LABELS):
        tp = sum(g == k and p == k for g, p in zip(gold, pred))
        fp = sum(g != k and p == k for g, p in zip(gold, pred))
        fn = sum(g == k and p != k for g, p in zip(gold, pred))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s[name] = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    out["per_class_f1"] = f1s
    out["macro_f1_3class"] = float(np.mean(list(f1s.values())))
    return out


def bootstrap_ci(correct: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(correct), size=(n, len(correct)))
    means = correct[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 0) -> dict:
    """Is system A's word-exact-match better than B's? (paired over test words)"""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return {
        "mean_diff": float((a - b).mean()),
        "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "p_value_one_sided": float((diffs <= 0).mean()),
    }


# --------------------------------------------------------------------------- #
# Error analysis
# --------------------------------------------------------------------------- #
def error_analysis(test: list[Word], preds: dict[str, list[tuple]]) -> dict:
    model, rule = preds["bilstm_ensemble"], preds["ohala_v2_rule"]
    by_pos: dict[str, list[int]] = defaultdict(list)
    for w, mp, rp in zip(test, model, rule):
        n = len(w.binary)
        for k, (g, m, r) in enumerate(zip(w.binary, mp, rp)):
            last = w.schwa_positions[k] == len(w.tokens) - 1
            where = "word-final" if last else "first-syllable" if w.schwa_positions[k] <= 1 else "medial"
            by_pos[f"model/{where}"].append(int(g == m))
            by_pos[f"rule/{where}"].append(int(g == r))
    pos_acc = {k: {"accuracy": float(np.mean(v)), "n": len(v)} for k, v in sorted(by_pos.items())}

    rule_wrong = [i for i, w in enumerate(test) if rule[i] != w.binary]
    fixed = [i for i in rule_wrong if model[i] == test[i].binary]
    model_wrong_rule_right = [i for i, w in enumerate(test) if model[i] != w.binary and rule[i] == w.binary]

    def show(i):
        w = test[i]
        return {
            "word": w.spelling, "source_pron": w.pronunciation,
            "gold": ["DEL" if y else "KEEP" for y in w.binary],
            "rule": ["DEL" if y else "KEEP" for y in rule[i]],
            "model": ["DEL" if y else "KEEP" for y in model[i]],
        }

    # Which consonant contexts does the rule get wrong most, and does the model fix them?
    ctx_counter: Counter = Counter()
    ctx_fixed: Counter = Counter()
    for i in rule_wrong:
        w = test[i]
        for k, (g, r, m) in enumerate(zip(w.binary, rule[i], model[i])):
            if g != r:
                tok = w.tokens[w.schwa_positions[k]]
                nxt = w.tokens[w.schwa_positions[k] + 1].symbol if w.schwa_positions[k] + 1 < len(w.tokens) else "#"
                key = f"{'missed deletion' if g else 'false deletion'} after {tok.context}, before {nxt}"
                ctx_counter[key] += 1
                ctx_fixed[key] += int(g == m)
    return {
        "accuracy_by_position": pos_acc,
        "rule_wrong_words": len(rule_wrong),
        "rule_errors_fixed_by_model": len(fixed),
        "model_errors_where_rule_right": len(model_wrong_rule_right),
        "top_rule_error_patterns": [
            {"pattern": k, "count": c, "fixed_by_model": ctx_fixed[k]}
            for k, c in ctx_counter.most_common(12)
        ],
        "examples_rule_wrong_model_right": [show(i) for i in fixed[:12]],
        "examples_model_wrong_rule_right": [show(i) for i in model_wrong_rule_right[:8]],
    }


# --------------------------------------------------------------------------- #
# Experiment
# --------------------------------------------------------------------------- #
def run_split(words, split_by, args, log) -> tuple[dict, dict]:
    train, dev, test = split(words, split_by, args.seed)
    log(f"\n=== split by {split_by}: train {len(train)} / dev {len(dev)} / test {len(test)} words ===")
    gold = [w.binary for w in test]
    preds: dict[str, list[tuple]] = {}
    results: dict[str, dict] = {}

    preds["majority_keep"] = [tuple(0 for _ in w.binary) for w in test]
    preds["ohala_v1_slot_rule"] = [tuple(v1_slot_rule(w.spelling, len(w.labels)) or [0] * len(w.labels)) for w in test]
    preds["ohala_v2_rule"] = [tuple(ohala_style(w.tokens)) for w in test]

    t = time.time()
    logistic = LogisticTagger(seed=args.seed).fit(train)
    preds["logistic_v1_model"] = [logistic.predict(w) for w in test]
    log(f"  logistic trained in {time.time() - t:.0f}s")

    vocab = Vocab(token_symbol(tok) for w in train for tok in w.tokens)
    bilstm_runs = {}
    saved_models = None
    for variant, use_rule in (("bilstm", False), ("bilstm_rule_feature", True)):
        models, single_scores, histories = [], [], []
        for s in range(args.seeds):
            seed = args.seed + s
            log(f"  training {variant} seed {seed}")
            t = time.time()
            m, hist = train_bilstm(train, dev, vocab, seed, use_rule, args.epochs, log=log)
            log(f"    done in {time.time() - t:.0f}s")
            models.append(m)
            histories.append(hist)
            p = [to_binary(x) for x in predict_probs([m], test, vocab)]
            single_scores.append(binary_metrics(gold, p)["word_exact_match"])
        ens_probs = predict_probs(models, test, vocab)
        preds[variant] = [to_binary(x) for x in ens_probs]
        bilstm_runs[variant] = {
            "single_seed_word_exact": single_scores,
            "single_seed_mean": float(np.mean(single_scores)),
            "single_seed_std": float(np.std(single_scores)),
            "three_class": three_class_metrics(test, ens_probs),
            "epochs_trained": [len(h) for h in histories],
            "history_seed0": histories[0],
            "_models": models,
        }

    # The headline model = whichever variant is better on *dev* (not test).
    dev_scores = {
        v: float(np.mean([to_binary(p) == w.binary for p, w in zip(predict_probs(r["_models"], dev, vocab), dev)]))
        for v, r in bilstm_runs.items()
    }
    best_variant = max(dev_scores, key=dev_scores.get)
    preds["bilstm_ensemble"] = preds[best_variant]
    saved_models = bilstm_runs[best_variant]["_models"]

    for name, p in preds.items():
        results[name] = binary_metrics(gold, p)
        correct = np.array([int(g == q) for g, q in zip(gold, p)])
        results[name]["word_exact_ci95"] = bootstrap_ci(correct)

    corr = {k: np.array([int(g == q) for g, q in zip(gold, p)]) for k, p in preds.items()}
    significance = {
        "bilstm_vs_logistic": paired_bootstrap(corr["bilstm_ensemble"], corr["logistic_v1_model"]),
        "bilstm_vs_v2_rule": paired_bootstrap(corr["bilstm_ensemble"], corr["ohala_v2_rule"]),
        "v2_rule_vs_v1_rule": paired_bootstrap(corr["ohala_v2_rule"], corr["ohala_v1_slot_rule"]),
    }
    for r in bilstm_runs.values():
        r.pop("_models")
    out = {
        "sizes": {"train": len(train), "dev": len(dev), "test": len(test)},
        "family_overlap_train_test": len({w.family for w in train} & {w.family for w in test}),
        "spelling_overlap_train_test": len({w.spelling for w in train} & {w.spelling for w in test}),
        "systems": results,
        "bilstm_runs": bilstm_runs,
        "dev_word_exact_by_variant": dev_scores,
        "selected_variant": best_variant,
        "significance": significance,
        "error_analysis": error_analysis(test, preds),
    }
    return out, {"models": saved_models, "vocab": vocab, "use_rule": best_variant.endswith("feature")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=ROOT / "data/source_extra_large.csv")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--report", type=Path, default=ROOT / "reports/results.json")
    ap.add_argument("--model", type=Path, default=ROOT / "models/bilstm_ensemble.pt")
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.epochs = 1, 2
    torch.set_num_threads(max(1, torch.get_num_threads()))

    log = lambda msg: print(msg, flush=True)
    words, counts = load_words(args.source)
    log(f"loaded {len(words)} words with schwas; counts: {counts}")
    def rel(path: Path) -> str:
        """Record paths relative to the project so reports hold no local paths."""
        try:
            return str(Path(path).resolve().relative_to(ROOT))
        except ValueError:
            return Path(path).name

    report = {"data": counts, "config": {
        k: rel(v) if isinstance(v, Path) else str(v) for k, v in vars(args).items()
    }}
    for by in ("family", "spelling"):
        report[f"split_{by}"], artefacts = run_split(words, by, args, log)
        if by == "family":
            args.model.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "state_dicts": [m.state_dict() for m in artefacts["models"]],
                "vocab": artefacts["vocab"].itos,
                "use_rule": artefacts["use_rule"],
                "labels": list(LABELS),
                "trained_on": "family-disjoint train split",
            }, args.model)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for by in ("family", "spelling"):
        log(f"\nTEST ({by}-disjoint)        exact    slotAcc  delP     delR     delF1")
        for name, r in report[f"split_{by}"]["systems"].items():
            log(f"  {name:<22} {r['word_exact_match']:.4f}   {r['slot_accuracy']:.4f}   "
                f"{r['delete_precision']:.4f}   {r['delete_recall']:.4f}   {r['delete_f1']:.4f}")
    log(f"\nsaved {rel(args.report)} and {rel(args.model)}")


if __name__ == "__main__":
    main()
