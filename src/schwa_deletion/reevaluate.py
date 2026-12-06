"""Re-evaluate every system against the faithful Ohala (1983) rule.

    python -m schwa_deletion.reevaluate             # rules + saved model + retrained BiLSTMs (~10 min)
    python -m schwa_deletion.reevaluate --no-train  # skip BiLSTM retraining

Same data, same family-disjoint split (seed 2026), same test words and metrics
as ``train.py``. Nothing is tuned on test:
* rule design is fixed from the sources (see ``ohala.py``);
* the prefix list and the attested-cluster list come from the *training* split;
* the headline BiLSTM is the saved ensemble (``models/bilstm_ensemble.pt``),
  whose rule feature is the OLD ``ohala_style`` rule, so its 95.5% is unchanged;
* the BiLSTM retrained with the NEW rule as its feature uses the same seeds and
  is compared with the plain BiLSTM on *dev* only.

Writes ``reports/results_ohala.json`` and ``reports/ohala_attested_clusters.txt``.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from .alignment import LABELS
from .data import DELETE, load_words, split
from .logistic import LogisticTagger
from .model import Vocab, token_symbol
from .ohala import (
    CANDIDATE_PREFIXES, CANDIDATE_SUFFIXES, CONDITIONS, ILLEGAL_CLUSTERS, MAX_CLUSTER,
    attested_clusters, ohala_1983, prefix_boundary, select_affixes, spelling_boundaries,
    suffix_boundary,
)
from .predict import load as load_ensemble
from .rules import ohala_style
from .train import (
    binary_metrics, bootstrap_ci, predict_probs, to_binary, train_bilstm,
)

ROOT = Path(__file__).resolve().parents[2]


def paired(a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 0) -> dict:
    """Paired bootstrap over test words of A's minus B's word accuracy."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    le, ge = float((diffs <= 0).mean()), float((diffs >= 0).mean())
    return {
        "mean_diff": float((a - b).mean()),
        "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "p_one_sided_A_gt_B": le,
        "p_two_sided": min(1.0, 2 * min(le, ge)),
        "resamples": n,
        "p_resolution": 1 / n,
        "A_right_B_wrong": int(((a == 1) & (b == 0)).sum()),
        "A_wrong_B_right": int(((a == 0) & (b == 1)).sum()),
    }


def three_class(words, pred3: list[list[int]]) -> dict:
    gold = [y for w in words for y in w.labels]
    pred = [y for p in pred3 for y in p]
    out = {"slot_accuracy_3class": float(np.mean([g == p for g, p in zip(gold, pred)]))}
    f1 = {}
    for k, name in enumerate(LABELS):
        tp = sum(g == k and p == k for g, p in zip(gold, pred))
        fp = sum(g != k and p == k for g, p in zip(gold, pred))
        fn = sum(g == k and p != k for g, p in zip(gold, pred))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1[name] = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    out["per_class_f1"] = f1
    out["macro_f1_3class"] = float(np.mean(list(f1.values())))
    out["word_exact_3class"] = float(np.mean([list(w.labels) == list(p) for w, p in zip(words, pred3)]))
    return out


def binary_to_3(pred: tuple[int, ...]) -> list[int]:
    return [DELETE if y else 0 for y in pred]


def position(w, k: int) -> str:
    """Same definition as train.error_analysis, for comparability."""
    p = w.schwa_positions[k]
    return "word-final" if p == len(w.tokens) - 1 else "first-syllable" if p <= 1 else "medial"


def show(w, preds: dict[str, tuple]) -> dict:
    lab = lambda ys: ["DEL" if y else "KEEP" for y in ys]
    return {"word": w.spelling, "source_pron": w.pronunciation, "gold": lab(w.binary),
            **{k: lab(v) for k, v in preds.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=ROOT / "data/source_extra_large.csv")
    ap.add_argument("--model", type=Path, default=ROOT / "models/bilstm_ensemble.pt")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--no-train", action="store_true")
    ap.add_argument("--report", type=Path, default=ROOT / "reports/results_ohala.json")
    args = ap.parse_args()
    args.report = args.report.resolve()
    log = lambda m: print(m, flush=True)

    words, _ = load_words(args.source)
    train, dev, test = split(words, "family", args.seed)
    log(f"train {len(train)} / dev {len(dev)} / test {len(test)}")
    gold = [w.binary for w in test]

    # ---- resources derived from the training split only --------------------
    prefixes, prefix_stats = select_affixes(train, CANDIDATE_PREFIXES, prefix_boundary)
    suffixes, suffix_stats = select_affixes(train, CANDIDATE_SUFFIXES, suffix_boundary)
    allowed = attested_clusters(w.pronunciation for w in train)
    log(f"prefixes kept: {prefixes}\nsuffixes kept: {suffixes}\nattested clusters: {len(allowed)}")

    def morph(w):
        return spelling_boundaries(w.spelling, prefixes, suffixes)

    def oracle(w):
        return w.extra.get("pron_boundaries", ())

    rules = {
        "ohala_style (old)": lambda w: ohala_style(w.tokens),
        "ohala_1983 core: VC(C)_CV, R-to-L": lambda w: ohala_1983(
            w.tokens, (), phonotactics=False, final_exceptions=False),
        "  + phonotactic filter": lambda w: ohala_1983(
            w.tokens, (), allowed_clusters=allowed, final_exceptions=False),
        "  + final-schwa exceptions": lambda w: ohala_1983(w.tokens, (), allowed_clusters=allowed),
        "ohala_1983 (new): + prefix morphology": lambda w: ohala_1983(w.tokens, morph(w), allowed_clusters=allowed),
        "ablation: literal VC_CV (single C)": lambda w: ohala_1983(
            w.tokens, morph(w), allowed_clusters=allowed, left_cluster=False),
        "ablation: phonotactics = printed list only": lambda w: ohala_1983(w.tokens, morph(w)),
        "oracle: dictionary morpheme marks": lambda w: ohala_1983(w.tokens, oracle(w), allowed_clusters=allowed),
    }
    NEW, OLD = "ohala_1983 (new): + prefix morphology", "ohala_style (old)"
    preds: dict[str, list[tuple]] = {"majority_keep": [tuple(0 for _ in w.binary) for w in test]}
    for name, fn in rules.items():
        preds[name] = [tuple(fn(w)) for w in test]
    three: dict[str, dict] = {name: three_class(test, [binary_to_3(p) for p in preds[name]]) for name in preds}

    logistic = LogisticTagger(seed=args.seed).fit(train)
    preds["logistic"] = [logistic.predict(w) for w in test]
    three["logistic"] = three_class(test, [binary_to_3(p) for p in preds["logistic"]])

    # ---- saved headline model: rule feature = OLD rule ----------------------
    models, vocab = load_ensemble(args.model)
    blob = torch.load(args.model, map_location="cpu", weights_only=False)
    assert blob["use_rule"], "saved ensemble is expected to be the rule-feature variant"
    probs = predict_probs(models, test, vocab)  # default rule_fn = old ohala_style
    HEAD = "bilstm_ensemble (reported; old-rule feature)"
    preds[HEAD] = [to_binary(p) for p in probs]
    three[HEAD] = three_class(test, [[int(np.argmax(r)) for r in p] for p in probs])

    bilstm_runs = {}
    if not args.no_train:
        new_rule = rules[NEW]
        vocab2 = Vocab(token_symbol(t) for w in train for t in w.tokens)
        for variant, use_rule in (("bilstm_plain (retrained)", False), ("bilstm_new_rule_feature", True)):
            ms, singles = [], []
            for s in range(args.seeds):
                seed = args.seed + s
                log(f"training {variant} seed {seed}")
                m, _ = train_bilstm(train, dev, vocab2, seed, use_rule, args.epochs, log=log, rule_fn=new_rule)
                ms.append(m)
                p = [to_binary(x) for x in predict_probs([m], test, vocab2, rule_fn=new_rule)]
                singles.append(binary_metrics(gold, p)["word_exact_match"])
            dev_p = predict_probs(ms, dev, vocab2, rule_fn=new_rule)
            test_p = predict_probs(ms, test, vocab2, rule_fn=new_rule)
            preds[variant] = [to_binary(x) for x in test_p]
            three[variant] = three_class(test, [[int(np.argmax(r)) for r in p] for p in test_p])
            bilstm_runs[variant] = {
                "single_seed_test_word_exact": singles,
                "dev_word_exact": float(np.mean([to_binary(p) == w.binary for p, w in zip(dev_p, dev)])),
            }
        best = max(bilstm_runs, key=lambda v: bilstm_runs[v]["dev_word_exact"])
        bilstm_runs["dev_selected_variant"] = best

    # ---- metrics -------------------------------------------------------------
    corr = {k: np.array([int(g == q) for g, q in zip(gold, p)]) for k, p in preds.items()}
    systems = {}
    for name, p in preds.items():
        systems[name] = binary_metrics(gold, p)
        systems[name]["word_exact_ci95"] = bootstrap_ci(corr[name])
        systems[name]["three_class"] = three[name]

    sig = {
        "bilstm_vs_ohala_1983": paired(corr[HEAD], corr[NEW]),
        "bilstm_vs_logistic": paired(corr[HEAD], corr["logistic"]),
        "bilstm_vs_ohala_style": paired(corr[HEAD], corr[OLD]),
        "logistic_vs_ohala_1983": paired(corr["logistic"], corr[NEW]),
        "ohala_1983_vs_ohala_style": paired(corr[NEW], corr[OLD]),
    }
    if bilstm_runs:
        alt = bilstm_runs["dev_selected_variant"]
        sig["alt_bilstm_vs_ohala_1983"] = paired(corr[alt], corr[NEW])
        sig["alt_bilstm_vs_logistic"] = paired(corr[alt], corr["logistic"])
        sig["new_rule_feature_vs_reported_bilstm"] = paired(corr["bilstm_new_rule_feature"], corr[HEAD])

    # ---- morphology approximation: how many test words it touches -----------
    no_morph = [tuple(rules["  + final-schwa exceptions"](w)) for w in test]
    with_b = [w for w in test if morph(w)]
    tp = sum(len(set(morph(w)) & set(oracle(w))) for w in test)
    n_pred = sum(len(morph(w)) for w in test)
    n_gold = sum(len(oracle(w)) for w in test)
    morphology = {
        "prefixes_used": prefixes,
        "suffixes_used": suffixes,
        "prefix_selection_on_train": prefix_stats,
        "suffix_selection_on_train": suffix_stats,
        "rule": "keep a candidate if >= 20 training matches and the dictionary marks the boundary in >= 50%",
        "test_words_with_spelling_boundary": len(with_b),
        "test_words_with_spelling_hyphen": sum("-" in w.spelling.strip("-") for w in test),
        "test_words_whose_rule_output_changes": sum(a != b for a, b in zip(no_morph, preds[NEW])),
        "test_words_changed_and_now_right": sum(a != b and b == g for a, b, g in zip(no_morph, preds[NEW], gold)),
        "test_words_changed_and_now_wrong": sum(a != b and a == g for a, b, g in zip(no_morph, preds[NEW], gold)),
        "boundary_precision_vs_dictionary_marks": tp / n_pred if n_pred else 0.0,
        "boundary_recall_vs_dictionary_marks": tp / n_gold if n_gold else 0.0,
        "test_words_with_dictionary_marks": sum(bool(oracle(w)) for w in test),
    }

    # ---- error analysis for the new rule ------------------------------------
    by_pos: dict[str, list[int]] = defaultdict(list)
    err_types: Counter = Counter()
    patterns: Counter = Counter()
    for w, new, old, mdl in zip(test, preds[NEW], preds[OLD], preds[HEAD]):
        for k, (g, r, o, m) in enumerate(zip(w.binary, new, old, mdl)):
            where = position(w, k)
            by_pos[f"ohala_1983/{where}"].append(int(g == r))
            by_pos[f"ohala_style/{where}"].append(int(g == o))
            by_pos[f"bilstm/{where}"].append(int(g == m))
            if g != r:
                kind = "missed deletion" if g else "false deletion"
                err_types[f"{where}: {kind}"] += 1
                p = w.schwa_positions[k]
                nxt = w.tokens[p + 1].symbol if p + 1 < len(w.tokens) else "#"
                gl = w.labels[k]
                patterns[f"{kind} after {w.tokens[p].context}, before {nxt}" + (" (gold WEAK)" if gl == 1 else "")] += 1
    acc_by_pos = {k: {"accuracy": float(np.mean(v)), "n": len(v)} for k, v in sorted(by_pos.items())}

    new_right_old_wrong = [i for i in range(len(test)) if corr[NEW][i] and not corr[OLD][i]]
    old_right_new_wrong = [i for i in range(len(test)) if corr[OLD][i] and not corr[NEW][i]]

    def cause(i):
        """Which added condition changed this word's output (first in the ladder)."""
        ladder = ["ohala_1983 core: VC(C)_CV, R-to-L", "  + phonotactic filter",
                  "  + final-schwa exceptions", NEW]
        prev = preds[OLD][i]
        for step in ladder:
            if preds[step][i] != prev:
                return step.strip(" +")
            prev = preds[step][i]
        return "unknown"

    ex = lambda idx: [dict(show(test[i], {"old": preds[OLD][i], "new": preds[NEW][i]}), changed_by=cause(i))
                      for i in idx]
    error_analysis = {
        "accuracy_by_position": acc_by_pos,
        "new_rule_wrong_words": int((corr[NEW] == 0).sum()),
        "new_rule_error_types": dict(err_types.most_common()),
        "new_rule_top_error_patterns": [{"pattern": k, "count": c} for k, c in patterns.most_common(15)],
        "new_right_old_wrong": len(new_right_old_wrong),
        "old_right_new_wrong": len(old_right_new_wrong),
        "new_right_old_wrong_by_cause": dict(Counter(cause(i) for i in new_right_old_wrong)),
        "old_right_new_wrong_by_cause": dict(Counter(cause(i) for i in old_right_new_wrong)),
        "examples_new_right_old_wrong": ex(new_right_old_wrong[:25]),
        "examples_old_right_new_wrong": ex(old_right_new_wrong[:25]),
        "bilstm_fixes_of_new_rule_errors": int(((corr[NEW] == 0) & (corr[HEAD] == 1)).sum()),
    }

    clusters_path = args.report.parent / "ohala_attested_clusters.txt"
    clusters_path.write_text(
        "# Consonant clusters attested between two vowels in the TRAINING-split pronunciations\n"
        "# (McGregor dictionary via Arora et al. 2020). Used as the 'allowed clusters' list of\n"
        f"# ohala_1983; also capped at {MAX_CLUSTER} consonants and minus the clusters printed as\n"
        "# illegal in Narasimhan et al. (2004): "
        + ", ".join("".join(c) for c in ILLEGAL_CLUSTERS) + "\n"
        + "\n".join(" ".join(c) for c in sorted(allowed)) + "\n", encoding="utf-8")

    report = {
        "split": "family", "seed": args.seed, "test_words": len(test),
        "conditions": CONDITIONS,
        "phonotactics": {"attested_clusters": len(allowed), "file": str(clusters_path.relative_to(ROOT)),
                         "max_cluster": MAX_CLUSTER, "illegal_printed_in_N04": ["".join(c) for c in ILLEGAL_CLUSTERS]},
        "systems": systems,
        "significance": sig,
        "bilstm_runs": bilstm_runs,
        "morphology_approximation": morphology,
        "error_analysis": error_analysis,
        "notes": {
            "reported_bilstm": "saved ensemble, selected on dev in train.py; rule feature = old ohala_style",
            "bootstrap": "word_exact_ci95: 2,000 resamples (as in train.py); paired tests: 10,000",
        },
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"\n{'system':<46} exact   [95% CI]        slot    delP    delR    delF1   3cls")
    for name, r in systems.items():
        lo, hi = r["word_exact_ci95"]
        log(f"{name:<46} {r['word_exact_match']:.4f} [{lo:.3f},{hi:.3f}]  {r['slot_accuracy']:.4f}  "
            f"{r['delete_precision']:.4f}  {r['delete_recall']:.4f}  {r['delete_f1']:.4f}  "
            f"{r['three_class']['slot_accuracy_3class']:.4f}")
    for k, v in sig.items():
        log(f"{k:<40} diff {v['mean_diff']:+.4f} CI [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] "
            f"p1={v['p_one_sided_A_gt_B']:.4f} p2={v['p_two_sided']:.4f}")
    log(json.dumps(bilstm_runs, indent=1))
    log(f"saved {args.report.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
