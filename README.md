# Hindi Schwa Deletion 2.0: where Ohala's rule fails, and a neural model that fixes it

Hindi spelling writes an inherent vowel /ə/ after every consonant, but speakers
delete many of them: कमरा is *kamrā*, not *kamarā*. Text-to-speech and
transliteration systems must decide, for every written schwa, whether it is
**kept**, **reduced** (weak), or **deleted**. This project measures how often
the classic linguistic rule (Ohala 1983) gets this wrong, and trains a PyTorch
BiLSTM sequence tagger that does much better.

v2 is a rewrite of [hindi-schwa-deletion-v1](https://github.com/trickcode-sanyam/hindi-schwa-deletion-v1),
a logistic-regression tagger in plain Python. Every
number below comes from `reports/results.json`, produced by one command.

## Results (held-out test set, 2,669 words, family-disjoint split)

| System | Words fully correct | Slot accuracy | DELETE P | DELETE R | DELETE F1 |
|---|---:|---:|---:|---:|---:|
| Majority class (always KEEP) | 24.5% | 51.6% | n/a | 0 | 0 |
| Ohala-style rule, v1 implementation (simplified) | 83.1% | 88.0% | 84.3% | 92.4% | 88.1% |
| Ohala-style rule, v2 implementation (simplified) | 85.8% | 89.8% | 85.4% | 95.1% | 90.0% |
| **Ohala's (1983) rule, approximate morpheme boundaries** | 89.2% | 92.3% | 90.3% | 94.3% | 92.2% |
| Logistic regression (v1's model) | 91.9% | 95.0% | 94.8% | 94.8% | 94.8% |
| **BiLSTM ensemble (v2)** | **95.5%** | **97.1%** | **96.5%** | **97.6%** | **97.1%** |

* 95% bootstrap CI for BiLSTM exact match: **94.8 – 96.3%** (logistic: 90.9 – 93.0%).
* Paired bootstrap, BiLSTM − logistic: **+3.6 points** [2.7, 4.5], p < 0.001.
  That is a **44% relative reduction in word error** (8.1% → 4.5%).
* BiLSTM − Ohala's (1983) rule: **+6.3 points** [5.2, 7.5], p < 0.0001 (paired bootstrap,
  10,000 resamples). Against the simplified Ohala-style rule: +9.7 [8.4, 11.0].
* Ohala's rule here follows the published statement (V C(C) _ C V, right to left, no morpheme
  boundary on the left, phonotactic filter). Morpheme boundaries are approximated from the
  spelling; with the dictionary's own boundary marks it reaches 90.5%. Sources, choices and
  full results: [reports/ohala_1983.md](reports/ohala_1983.md)
  (`python -m schwa_deletion.reevaluate`).
* Seed stability: the 3 single models of the selected variant score 94.8–95.4%
  (mean 95.1%, std 0.3 pts); averaging them (the ensemble) gives 95.5%.
* 3-class (KEEP / WEAK / DELETE) slot accuracy 96.4%; F1 KEEP 0.97, DELETE 0.97,
  WEAK 0.85. v1 could not predict WEAK at all.
* On the easier v1-style split by spelling the ranking is the same (BiLSTM 95.6%,
  logistic 92.1%).

The model was chosen on the **dev** set (BiLSTM with a rule-feature input, dev
96.2% vs 96.1% without). On test the plain BiLSTM did slightly better (95.8%),
but picking it by test score would be leakage, so the dev choice is reported.

### Where the rule fails (error analysis, family-disjoint test)

| Schwa position | Ohala-style rule | Ohala (1983) rule | BiLSTM accuracy |
|---|---:|---:|---:|
| First syllable | 100% | 100% | 100% |
| Medial | 81.9% | 83.4% | 93.6% |
| Word-final | 92.8% | 98.6% | 99.7% |

The Ohala (1983) rule gets 288 test words wrong, and the BiLSTM fixes 207 of them. The
figures below are for the simplified Ohala-style rule: it gets 379 test words wrong; the BiLSTM fixes **287** of them and breaks
only 28 words the rule got right. Two patterns stand out:

1. **Final schwa after य in Sanskrit-derived words** (प्रिय, आलोकनीय …): the
   most common single rule error (81 cases). The source marks these as a
   reduced schwa, and the model fixes 79 of the 81.
2. **Morpheme boundaries after prefixes** (अव-सादी, नी-रवता, आ-वरण): the
   rule deletes across the boundary; the dictionary keeps the schwa. The rule
   cannot see morphology, but the BiLSTM learns these prefixes from spelling.

Remaining model errors are mostly loanwords (ताज़गी, मुलाज़मी) and lexical
exceptions (महकमा, सूत्र).

## v2.1: stricter evaluation, and what did (not) help

v2.1 implements items 1, 2, 3, 5 and 6 of the roadmap
([`../schwa-deletion-roadmap.md`](../schwa-deletion-roadmap.md)). Code:
`src/schwa_deletion/v21.py` (experiment) and `src/schwa_deletion/decoding.py`
(decision rule, constrained decoding, calibration). Every number below is from
`reports/results_v21.json` (log: `reports/v21_log.txt`). Every v2.1 choice was
made on each fold's dev set, never on its test fold.

**5-fold cross-validation over word families** (each of the 26,699 words is
tested exactly once, by models that never saw its family; ~19K train words per
fold, so slightly less training data than the single split):

| System | Pooled word exact | 95% CI | Fold mean ± std |
|---|---:|---:|---:|
| Ohala (1983) rule, approx. morphology | 89.2% | 88.8 – 89.6 | 89.2 ± 0.2 |
| Logistic regression (v1 model) | 91.6% | 91.3 – 91.9 | 91.6 ± 0.6 |
| BiLSTM, 3 × plain | 95.5% | 95.2 – 95.7 | 95.5 ± 0.5 |
| BiLSTM, 3 × rule feature (= the v2.0 configuration) | 95.6% | 95.4 – 95.9 | 95.6 ± 0.5 |
| BiLSTM, all 6 | 95.6% | 95.4 – 95.9 | 95.6 ± 0.5 |
| all 6 + temperature | 95.6% | 95.4 – 95.9 | 95.6 ± 0.5 |
| all 6 + temperature + phonotactic constraint | 95.3% | 95.0 – 95.5 | 95.3 ± 0.5 |
| **v2.1** (dev-selected: all 6 + temperature, no constraint, fallback rarely) | **95.65%** | **95.4 – 95.9** | **95.65 ± 0.49** |

Paired bootstrap on the 26,699 pooled words (10,000 resamples):

* v2.1 − v2.0 configuration: **+0.03 pts [−0.08, +0.13], p = 0.66: no detectable gain.**
* v2.1 − logistic: +4.0 [3.7, 4.4]; v2.1 − Ohala (1983): +6.5 [6.1, 6.8]; both p < 0.0001.
* 6-model vs 3 × plain: +0.17 [0.07, 0.27]; vs 3 × rule feature: +0.01 (n.s.).
* Constrained vs free decoding: **−0.37 [−0.48, −0.25]**, and dev rejected it in all 5 folds.

On the original v2.0 test split, v2.1 scores 95.7% [95.0, 96.5] (v2.0 reported 95.5%).
The CV number is the one to quote: it rests on 10× more test words.

**What each item showed**

1. **Cross-validation (#1)** is the main contribution. The headline is now
   95.65% ± 0.49 across folds, with a pooled CI of ±0.25 pts instead of ±0.75.
   Fold-to-fold spread (95.0–96.5%) is as large as most model tweaks. A single
   split cannot rank them.
2. **6-model ensemble (#2)**: no gain over the v2.0 three. Seeds of one variant
   already agree, and the two variants make nearly the same errors.
3. **Phonotactic constraint (#3): a negative result.** When the model outputs a
   consonant cluster not attested in training, it is usually *right*. On the
   v2.0 test split the constraint changed 26 words: it broke 20, fixed 4. The
   blocked clusters are rare but real, mostly across compound seams (पत-झड़,
   नक-घिसनी, मुल-हठी) and in Perso-Arabic words (फ़ख़्र). The BiLSTM has already
   learned Hindi phonotactics; a hard list only adds false alarms. Kept in the
   code (dev would select it if it ever helped); off in the shipped model.
4. **Calibration (#5)**: the ensemble is already well calibrated. Slot ECE is
   0.3–0.9% before scaling; fitted temperatures are 1.0–1.25 and lower ECE
   slightly in 3 of 6 runs, with no accuracy change. **Rule fallback does not pay:**
   even on the 5% least confident words the model beats the rule (≈ 58% vs
   ≈ 50%), so dev picks no fallback, or 1% at most. Confidence is far more useful for
   **abstention / human review** (v2.0 split):

   | Coverage (most confident words) | 100% | 95% | 90% | 80% |
   |---|---:|---:|---:|---:|
   | Word exact | 95.7% | 97.7% | 98.5% | 99.3% |

5. **One decision rule (#6)**: binary labels are now derived from the 3-class
   argmax. That changes almost nothing: the v2.0 ensemble scores 95.4% under argmax vs
   95.5% under its old P(DELETE) ≥ 0.5 threshold. But every table now agrees with the
   predicted pronunciation.

**Bottom line:** v2.1 is a measurement release. The BiLSTM is saturated with
respect to ensembling, decoding and calibration; further gains have to come
from **new information** (spelling features, morphology, etymology, label
quality). That is the v2.2 / v3.0 plan in the roadmap.

## What changed from v1 (and why)

| Area | v1 | v2 |
|---|---|---|
| **Model** | Sparse logistic regression on a hand-built ±4-token window; each schwa scored independently | 2-layer **BiLSTM tagger in PyTorch** (symbol + position embeddings, optional Ohala-style-rule embedding, MLP head) reads the whole word in both directions; ensemble of 3 seeds |
| **Labels** | KEEP and WEAK merged (binary) | **3-class** KEEP / WEAK / DELETE; binary metrics derived from it for comparability |
| **Alignment** | Greedy matcher, failed on the first non-schwa mismatch: **1,115 entries (3.4%) discarded** | **Minimum-cost dynamic-programming alignment** with a capped budget of non-schwa repairs, plus transliteration fixes (nukta after vowel sign, ज्ञ → /gy/): **291 discarded (0.9%)**, all genuinely corrupted source rows |
| **Rule baseline** | Worked on consonant "slots" from a separate parser, so it could not see clusters or initial vowels | Simplified V C _ C V condition on the **same phone tokens the model sees**, right-to-left, compound-aware (hyphen = word boundary); 100% coverage, +2.7 pts. Plus Ohala's full rule with its morpheme and phonotactic conditions (`ohala.py`), +3.4 pts more |
| **Split** | By exact spelling: कमल in train, कमला in test (1,153 word families leaked across train/test) | **Family-disjoint**: words sharing a headword prefix (कमल, कमला, कमलनयन) stay together; 0 leaked families |
| **Evaluation** | Counted the 5,949 words with *no* schwa as automatically "correct", inflating exact match | Only words with at least one schwa; bootstrap CIs, paired significance tests, seed variance, dev-only model selection, error analysis by position and pattern |
| **Inference** | Per-slot KEEP/DELETE only | Full predicted pronunciation plus 3-class probabilities and a rule-disagreement flag |
| **Tests** | none | `unittest` suite for alignment, rule and split leakage |

v1 reported 92.6% exact match for its logistic model. Under v2's stricter
protocol (family split, no free no-schwa words) the same model scores 91.9%,
so the BiLSTM's gain is measured on harder conditions, against the same
baseline, on identical test words.

## Data

* `data/source_extra_large.csv` (not committed; run `./scripts/download_data.sh`,
  which fetches a pinned commit and verifies its checksum): 34,952 Hindi headwords with pronunciations
  from the public ACL 2020 schwa-deletion repository (Arora, Gessler &
  Schneider), derived from the McGregor *Oxford Hindi-English Dictionary*.
  After deduplication and alignment: **26,699 words with 46,323 labelled schwas**
  (KEEP 21,113 · WEAK 2,791 · DELETE 22,419).
* Labels come from automatic alignment against dictionary pronunciations, not
  from native-speaker verification. The scores therefore measure agreement with
  a dictionary standard, not with contemporary speech.
* Other files in the same repo were checked: `small_wiktionary.csv` has no
  pronunciations, and `extra_large_sanskrit_etym.csv` (romanised word →
  Sanskrit etymon) could later provide true root IDs and tatsama/tadbhava
  features. Both are leads for v3.
* Check the dictionary's reuse terms before redistributing derived rows.

## Run it

Requires Python 3.10–3.14 (PyTorch has no wheels for 3.15 yet).

```bash
python3.13 -m venv .venv && .venv/bin/pip install -e .
```

Download the dictionary (needed for training and tests, not for prediction):

```bash
./scripts/download_data.sh
```

Train every system and write `reports/results.json` and `models/bilstm_ensemble.pt` (about 10 min on a laptop CPU):

```bash
PYTHONPATH=src .venv/bin/python -m schwa_deletion.train
```

Predict:

```bash
PYTHONPATH=src .venv/bin/python -m schwa_deletion.predict कमरा समझना प्रिय
```

```
प्रिय  ->  /p r i y ə/
  #  after  model    P(KEEP) P(WEAK) P(DEL)  Ohala-style
  1  य      WEAK     0.00    0.99    0.01    DELETE  <- disagrees
```

Run the v2.1 experiment (5-fold CV + the v2.0 split, 36 BiLSTMs; about 16 min on a
10-core laptop with 3 parallel jobs). It writes `reports/results_v21.json` and
`models/bilstm_v21.pt`, which `predict` then uses by default:

```bash
PYTHONPATH=src .venv/bin/python -m schwa_deletion.v21 --jobs 3 --threads 3
```

Run the tests:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
```

## Layout

```
src/schwa_deletion/
  alignment.py   DP alignment of spelling ↔ pronunciation, transliteration
  rules.py       simplified token-level Ohala-style rule (v2) + wrapper for the v1 slot rule
  ohala.py       Ohala's (1983) rule with its conditions, from cited sources
  reevaluate.py  scores old vs new rule, logistic, BiLSTMs; writes reports/results_ohala.json
  rule.py        original v1 slot parser/rule (kept for comparison)
  data.py        loading, word families, leakage-free splits
  logistic.py    v1's logistic tagger, re-run as a baseline
  model.py       PyTorch BiLSTM tagger
  train.py       experiment runner: all systems, CIs, significance, error analysis
  predict.py     CLI: v2.1 model by default (calibrated, confidence, rule fallback); --model for v2.0
  decoding.py    v2.1: single decision rule, phonotactically constrained decoding, calibration
  v21.py         v2.1 experiment: 5-fold family CV, 6-model ensemble, dev-selected choices
reports/results.json, reports/train_log.txt (v2.0); reports/results_v21.json, reports/v21_log.txt (v2.1)
```

## Limitations and next steps (v3)

* **Verified labels.** Have native speakers verify a stratified sample (see
  v1's `review_sample.csv`) to measure how much the dictionary standard
  differs from current speech, and record pronunciation variants explicitly.
* **True morphology.** Family grouping by shared headword prefix approximates
  root IDs. Real lemma/morpheme annotation (or the etymology file) would allow
  a proper root-disjoint split and explicit boundary features.
* **Models.** A character-level Transformer or CRF output layer, and
  calibration of the probabilities, are natural next comparisons.

## References

* Ohala, M. (1983). *Aspects of Hindi Phonology*.
* Narasimhan, Sproat & Kiraz (2004). Schwa-deletion in Hindi text-to-speech synthesis.
* Arora, Gessler & Schneider (2020). Supervised grapheme-to-phoneme conversion of
  orthographic schwas in Hindi and Punjabi. ACL. <https://aclanthology.org/2020.acl-main.696/>

## License

Code is released under the [MIT License](LICENSE). Adapted third-party code is credited in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The license covers this repository's code, not the downloaded dictionary data, which keeps its original terms.
