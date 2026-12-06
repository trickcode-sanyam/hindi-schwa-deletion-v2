"""v2.1 experiment: k-fold CV, 6-model ensemble, constrained decoding, calibration.

    PYTHONPATH=src .venv/bin/python -m schwa_deletion.v21              # full run
    PYTHONPATH=src .venv/bin/python -m schwa_deletion.v21 --quick      # smoke test

What it does (roadmap items 1, 2, 3, 5, 6; see ../schwa-deletion-roadmap.md):

1. **5-fold cross-validation over word families.** Every word is tested exactly
   once, by a model that never saw its family. Pooling the 5 test folds gives
   ~26.7K test words instead of 2.7K, so paired tests can resolve differences
   of a few tenths of a point. Inside each fold, ~11% of the remaining
   families are held out as dev (early stopping, temperature, every choice).
   The original v2.0 split (seed 2026) is also run, so v2.1 has a headline
   number on exactly the v2.0 test words; that run's models are saved.
2. **6-model ensemble**: 3 seeds of the plain BiLSTM + 3 seeds of the
   rule-feature BiLSTM (v2.0 shipped only the latter 3).
3. **Constrained decoding** (``decoding.constrained_decode``).
5. **Calibration**: temperature on dev, ECE, coverage curve, rule fallback.
6. **One decision rule**: binary = (3-class argmax is DELETE).

Every v2.1 choice (use the constraint? fall back to the rule below which
confidence?) is made on each fold's dev set, never on its test fold.
Training itself is unchanged from v2.0 (``train.train_bilstm``).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .alignment import LABELS
from .data import Word, load_words, split
from .decoding import (
    DELETE, argmax_decode, attested_by_position, choose_fallback_threshold, constrained_decode,
    coverage_curve, ece, ensemble_probs, fit_temperature, to_binary, word_confidence,
)
from .logistic import LogisticTagger
from .model import SchwaTagger, Vocab, token_symbol
from .ohala import (
    CANDIDATE_PREFIXES, CANDIDATE_SUFFIXES, attested_clusters, ohala_1983, prefix_boundary,
    select_affixes, spelling_boundaries, suffix_boundary,
)
from .reevaluate import paired
from .train import bootstrap_ci, encode_batch, train_bilstm

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = (("plain", False), ("rule_feature", True))


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
def family_folds(words: list[Word], k: int, seed: int) -> list[list[Word]]:
    """Partition words into k folds of whole families, balanced by word count."""
    groups: dict[str, list[Word]] = defaultdict(list)
    for w in words:
        groups[w.family].append(w)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    # biggest families first so they don't unbalance the last folds
    keys.sort(key=lambda f: -len(groups[f]))
    folds: list[list[Word]] = [[] for _ in range(k)]
    for f in keys:
        min(folds, key=len).extend(groups[f])
    return folds


def carve_dev(pool: list[Word], frac: float, seed: int) -> tuple[list[Word], list[Word]]:
    groups: dict[str, list[Word]] = defaultdict(list)
    for w in pool:
        groups[w.family].append(w)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    dev, train, target = [], [], frac * len(pool)
    for f in keys:
        (dev if len(dev) < target else train).extend(groups[f])
    return train, dev


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def predict_logits(models: list[SchwaTagger], words: list[Word], vocab: Vocab, bs: int = 512) -> list[np.ndarray]:
    """Per word: array (n_models, n_schwa, 3) of raw logits."""
    out: list[np.ndarray] = []
    for m in models:
        m.eval()
    with torch.no_grad():
        for s in range(0, len(words), bs):
            chunk = words[s:s + bs]
            ids, rule, pos, lengths, _ = encode_batch(chunk, vocab, with_labels=False)
            stacked = torch.stack([m(ids, rule, pos, lengths) for m in models])  # (M, B, T, 3)
            for b, w in enumerate(chunk):
                out.append(stacked[:, b, w.schwa_positions].numpy())
    return out


def decode_all(words, logits, model_idx, temperature, attested=None):
    """Returns (labels per word, probs per word, n changed by constraint)."""
    labels, probs, changed = [], [], 0
    for w, lg in zip(words, logits):
        p = ensemble_probs(lg[model_idx], temperature)
        if attested is None:
            lab = argmax_decode(p)
        else:
            lab, ch = constrained_decode(w.tokens, p, attested)
            changed += ch
        labels.append(lab)
        probs.append(p)
    return labels, probs, changed


# --------------------------------------------------------------------------- #
# One train/dev/test run
# --------------------------------------------------------------------------- #
def run_one(job: dict) -> dict:
    name, train, dev, test = job["name"], job["train"], job["dev"], job["test"]
    args = job["args"]
    torch.set_num_threads(args["threads"])
    logs: list[str] = []
    log = lambda m: logs.append(f"[{name}] {m}")
    t0 = time.time()

    # ---- rule resources and baselines (training split only) ---------------
    prefixes, _ = select_affixes(train, CANDIDATE_PREFIXES, prefix_boundary)
    suffixes, _ = select_affixes(train, CANDIDATE_SUFFIXES, suffix_boundary)
    allowed = attested_clusters(w.pronunciation for w in train)
    attested = attested_by_position(w.pronunciation for w in train)

    def rule(w):
        return tuple(ohala_1983(w.tokens, spelling_boundaries(w.spelling, prefixes, suffixes),
                                allowed_clusters=allowed))

    logistic = LogisticTagger(seed=args["seed"]).fit(train)

    # ---- BiLSTMs: 3 seeds x 2 variants -------------------------------------
    vocab = Vocab(token_symbol(tok) for w in train for tok in w.tokens)
    models, tags = [], []
    for variant, use_rule in VARIANTS:
        for s in range(args["seeds"]):
            seed = args["seed"] + s
            t = time.time()
            m, hist = train_bilstm(train, dev, vocab, seed, use_rule, args["epochs"], log=lambda *_: None)
            log(f"{variant} seed {seed}: {len(hist)} epochs, {time.time() - t:.0f}s")
            models.append(m)
            tags.append(variant)
    dev_logits = predict_logits(models, dev, vocab)
    test_logits = predict_logits(models, test, vocab)
    idx = {v: [i for i, t in enumerate(tags) if t == v] for v, _ in VARIANTS}
    idx["all6"] = list(range(len(models)))

    # ---- calibration (dev) -------------------------------------------------
    temp = fit_temperature([lg[idx["all6"]] for lg in dev_logits], [w.labels for w in dev])
    T = temp["temperature"]

    # ---- dev decisions: constraint on/off, fallback threshold --------------
    dev_free, dev_p, _ = decode_all(dev, dev_logits, idx["all6"], T)
    dev_con, _, _ = decode_all(dev, dev_logits, idx["all6"], T, attested)
    gold_dev = [w.binary for w in dev]
    acc = lambda labs, gold: float(np.mean([to_binary(l) == g for l, g in zip(labs, gold)]))
    use_constraint = acc(dev_con, gold_dev) > acc(dev_free, gold_dev)
    dev_final = dev_con if use_constraint else dev_free
    dev_conf = np.array([word_confidence(p, l) for p, l in zip(dev_p, dev_final)])
    dev_model_ok = np.array([to_binary(l) == g for l, g in zip(dev_final, gold_dev)], dtype=float)
    dev_rule_ok = np.array([rule(w) == g for w, g in zip(dev, gold_dev)], dtype=float)
    fallback = choose_fallback_threshold(dev_conf, dev_model_ok, dev_rule_ok)
    tau = fallback["selected"]["threshold"]

    # ---- test: every system with the same (argmax) decision rule -----------
    gold = [w.binary for w in test]
    systems: dict[str, list[tuple[int, ...]]] = {}
    labels3: dict[str, list[tuple[int, ...]]] = {}
    systems["ohala_1983"] = [rule(w) for w in test]
    systems["logistic"] = [tuple(logistic.predict(w)) for w in test]
    for i in range(len(models)):
        labs, _, _ = decode_all(test, test_logits, [i], 1.0)
        systems[f"single/{tags[i]}/{i % args['seeds']}"] = [to_binary(l) for l in labs]
    for key, ens, T_ens in (("ens/rule_feature", "rule_feature", 1.0), ("ens/plain", "plain", 1.0),
                            ("ens/all6", "all6", 1.0), ("ens/all6+T", "all6", T)):
        labs, _, _ = decode_all(test, test_logits, idx[ens], T_ens)
        labels3[key] = labs
        systems[key] = [to_binary(l) for l in labs]
    con, test_p, n_changed = decode_all(test, test_logits, idx["all6"], T, attested)
    labels3["ens/all6+T+constrained"] = con
    systems["ens/all6+T+constrained"] = [to_binary(l) for l in con]

    # v2.1 = all6 + T + (constraint if dev says so) + (fallback if dev says so)
    base = con if use_constraint else labels3["ens/all6+T"]
    conf = np.array([word_confidence(p, l) for p, l in zip(test_p, base)])
    v21 = [systems["ohala_1983"][i] if conf[i] < tau else to_binary(base[i]) for i in range(len(test))]
    systems["v2.1"] = v21
    labels3["v2.1"] = [tuple(0 if b == 0 else DELETE for b in v21[i]) if conf[i] < tau else base[i]
                       for i in range(len(test))]

    correct = {k: np.array([int(p == g) for p, g in zip(v, gold)]) for k, v in systems.items()}
    gold3 = [w.labels for w in test]
    correct3 = {k: np.array([int(tuple(p) == tuple(g)) for p, g in zip(v, gold3)]) for k, v in labels3.items()}

    # ---- calibration on test ----------------------------------------------
    flat_gold = np.concatenate([np.asarray(w.labels) for w in test])
    p_T1 = np.concatenate([ensemble_probs(lg[idx["all6"]], 1.0) for lg in test_logits])
    p_T = np.concatenate(test_p)
    model_ok = np.array([to_binary(l) == g for l, g in zip(base, gold)], dtype=float)
    rule_ok = correct["ohala_1983"].astype(float)
    low = conf < np.quantile(conf, 0.05)
    calibration = {
        "temperature": temp,
        "ece_T1": ece(p_T1, flat_gold)["ece"],
        "ece_T": ece(p_T, flat_gold),
        "coverage": coverage_curve(conf, model_ok),
        "lowest_5pct_confidence": {"words": int(low.sum()),
                                   "model_accuracy": float(model_ok[low].mean()),
                                   "rule_accuracy": float(rule_ok[low].mean())},
    }

    log(f"done in {time.time() - t0:.0f}s; v2.1 test exact {correct['v2.1'].mean():.4f}")
    out = {
        "name": name,
        "sizes": {"train": len(train), "dev": len(dev), "test": len(test)},
        "family_overlap_train_test": len({w.family for w in train} & {w.family for w in test}),
        "dev_choices": {
            "temperature": T,
            "dev_exact_free": acc(dev_free, gold_dev),
            "dev_exact_constrained": acc(dev_con, gold_dev),
            "use_constraint": use_constraint,
            "fallback": fallback,
        },
        "constraint_changed_test_words": n_changed,
        "calibration": calibration,
        "test_ids": [w.spelling + "\t" + w.pronunciation for w in test],
        "correct": {k: v.tolist() for k, v in correct.items()},
        "correct_3class": {k: v.tolist() for k, v in correct3.items()},
        "logs": logs,
    }
    if job.get("save"):
        out["artefact"] = {
            "state_dicts": [m.state_dict() for m in models],
            "use_rule": [ur for v, ur in VARIANTS for _ in range(args["seeds"])],
            "vocab": vocab.itos,
            "labels": list(LABELS),
            "temperature": T,
            "use_constraint": use_constraint,
            "attested": {k: sorted(v) for k, v in attested.items()},
            "fallback_threshold": tau,
            "rule": {"prefixes": prefixes, "suffixes": suffixes, "allowed": sorted(allowed)},
            "trained_on": "v2.0 family-disjoint train split (seed 2026)",
        }
    return out


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def summarise(runs: list[dict], key: str = "correct") -> dict:
    names = list(runs[0][key])
    pooled = {k: np.concatenate([np.array(r[key][k]) for r in runs]) for k in names}
    out = {}
    for k, v in pooled.items():
        per_fold = [float(np.mean(r[key][k])) for r in runs]
        out[k] = {"pooled_word_exact": float(v.mean()), "ci95": bootstrap_ci(v),
                  "fold_mean": float(np.mean(per_fold)), "fold_std": float(np.std(per_fold)),
                  "per_fold": per_fold}
    return out, pooled


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=ROOT / "data/source_extra_large.csv")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--dev-frac", type=float, default=0.11)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--quick", action="store_true", help="1 seed, 2 epochs, 2 folds")
    ap.add_argument("--report", type=Path, default=ROOT / "reports/results_v21.json")
    ap.add_argument("--model", type=Path, default=ROOT / "models/bilstm_v21.pt")
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.epochs, args.folds = 1, 2, 2
    log = lambda m: print(m, flush=True)

    words, counts = load_words(args.source)
    log(f"loaded {len(words)} words")
    shared = {"seed": args.seed, "seeds": args.seeds, "epochs": args.epochs, "threads": args.threads}

    jobs = []
    tr, dv, te = split(words, "family", args.seed)
    jobs.append({"name": "v2.0-split", "train": tr, "dev": dv, "test": te, "args": shared, "save": True})
    folds = family_folds(words, args.folds, args.seed)
    for k, test in enumerate(folds):
        pool = [w for j, f in enumerate(folds) if j != k for w in f]
        train, dev = carve_dev(pool, args.dev_frac, args.seed + k)
        jobs.append({"name": f"fold{k}", "train": train, "dev": dev, "test": test, "args": shared})
    for j in jobs:
        log(f"{j['name']}: train {len(j['train'])} / dev {len(j['dev'])} / test {len(j['test'])}")

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(run_one, jobs))
    for r in results:
        for line in r.pop("logs"):
            log(line)
    log(f"all runs done in {time.time() - t0:.0f}s")

    fixed, cv = results[0], results[1:]
    art = fixed.pop("artefact")
    args.model.parent.mkdir(parents=True, exist_ok=True)
    torch.save(art, args.model)

    # sanity: every word tested exactly once across folds
    ids = [i for r in cv for i in r["test_ids"]]
    assert len(ids) == len(set(ids)) == len(words), "folds must partition the words"

    cv_summary, pooled = summarise(cv)
    cv_summary3, _ = summarise(cv, "correct_3class")
    comparisons = {
        "v2.1_vs_v2.0config(ens/rule_feature)": ("v2.1", "ens/rule_feature"),
        "v2.1_vs_logistic": ("v2.1", "logistic"),
        "v2.1_vs_ohala_1983": ("v2.1", "ohala_1983"),
        "all6_vs_rule_feature3": ("ens/all6", "ens/rule_feature"),
        "all6_vs_plain3": ("ens/all6", "ens/plain"),
        "temperature_effect": ("ens/all6+T", "ens/all6"),
        "constrained_vs_free": ("ens/all6+T+constrained", "ens/all6+T"),
    }
    sig_cv = {n: paired(pooled[a], pooled[b]) for n, (a, b) in comparisons.items()}
    fx = {k: np.array(v) for k, v in fixed["correct"].items()}
    sig_fixed = {n: paired(fx[a], fx[b]) for n, (a, b) in comparisons.items()}
    fixed_summary = {k: {"word_exact": float(v.mean()), "ci95": bootstrap_ci(v)} for k, v in fx.items()}

    def strip(r):
        return {k: v for k, v in r.items() if k not in ("correct", "correct_3class", "test_ids")}

    report = {
        "config": {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
                      if k not in ("source", "report", "model")}},
        "data": counts,
        "decision_rule": "3-class argmax per slot; binary DELETE iff argmax is DELETE (v2.0 used P(DEL)>=0.5)",
        "cv": {"folds": args.folds, "words_tested": len(ids), "systems": cv_summary,
               "systems_3class_word_exact": cv_summary3, "significance": sig_cv,
               "runs": [strip(r) for r in cv]},
        "v2.0_split": {"systems": fixed_summary, "significance": sig_fixed, "run": strip(fixed)},
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    show = ["ohala_1983", "logistic", "ens/rule_feature", "ens/plain", "ens/all6", "ens/all6+T",
            "ens/all6+T+constrained", "v2.1"]
    log(f"\n{'system':<26} {'CV pooled':>10} {'95% CI':>17} {'fold mean±std':>15} {'v2.0 split':>11}")
    for k in show:
        s = cv_summary[k]
        log(f"{k:<26} {s['pooled_word_exact']:>10.4f}   [{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}]"
            f"   {s['fold_mean']:.4f}±{s['fold_std']:.4f}   {fixed_summary[k]['word_exact']:.4f}")
    log("\npaired bootstrap on pooled CV words (A - B):")
    for n, s in sig_cv.items():
        log(f"  {n:<40} {s['mean_diff']:+.4f}  [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}]  p2={s['p_two_sided']:.4f}")
    log(f"\nsaved {args.report} and {args.model}")


if __name__ == "__main__":
    main()
