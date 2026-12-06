# Ohala's (1983) schwa-deletion rule: sources, implementation, results

All numbers come from `reports/results_ohala.json`, produced by
`PYTHONPATH=src .venv/bin/python -m schwa_deletion.reevaluate`, on the same
family-disjoint test set as `reports/results.json` (2,669 words, 4,568 schwas).
The code is `src/schwa_deletion/ohala.py`. The old rule is kept as
`rules.ohala_style`, and `ohala_tokens` is still an alias for it.

## 1. The rule as stated in the sources

Ohala's book (*Aspects of Hindi Phonology*, Motilal Banarsidass, 1983) was not
available, so the rule below comes from papers that quote it.

**Choudhury, Basu & Sarkar (2004)**, "A Diachronic Approach for Schwa Deletion in Indo
Aryan Languages", ACL SIGPHON workshop, pp. 20–26, §2 (p. 21):

> Ohala (1983) has summarized the rule for schwa deletion in Hindi as
> ə → φ / VC __ CV
> Condition 1: There may be no morpheme boundary in the environment to the left.
> Condition 2: The output of the rule should not violate the phonotactic constraints of Hindi
> Convention: The rule applies from right to left

**Narasimhan, Sproat & Kiraz (2004)**, "Schwa-Deletion in Hindi Text-to-Speech
Synthesis", *Int. J. Speech Technology* 7:319–333:
* §3.3, p. 326: cites "Ohala (1983: 139–140)" and gives a "(slightly modified)" version,
  `a → ([NullV]|a⟨1.0⟩) / VC(C) ? [++]? C[++]? V`. In this version the left context may be
  a consonant cluster and optional morpheme boundaries appear only on the right. The rule
  "is marked to apply from right to left". A morpheme boundary "to the immediate left of the
  context" blocks it. It is filtered so that any cluster it creates "must satisfy the
  phonotactic constraints on consonant clusters in Hindi". Worked examples: maalatii →
  maaltii, mazabuut → mazbuut, ulajhan → uljhan, jangalii → janglii (cited to
  "Ohala, 1983:128"), namak++iin → namkiin, pra++gati and anu++karaN (blocked).
* p. 324: ajagar → ajgar; mahaa++nagar ↛ \*mahaangar. "every schwa in the final position
  of orthographic words is elided in Hindi".
* §3.5, pp. 327–328: a list of illegal clusters "derived ... from Ohala (1983)". Only part
  of it is printed (rgm, drk, lgm, rwṭ, rkṭ, drt; §5 adds stkṣ). Clusters that the paper
  removed from Ohala's list because they are attested: rthn, mt, rth, jn, hr.
* §3.4, p. 327: prefix boundaries come from a list (antar, anu, para, pari, ku, saha, ...),
  and only when at least three characters follow the prefix. §5: 59% of their errors came
  from wrongly inserted prefix boundaries (e.g. ni-paṭaanaa).

**Choudhury (2003)**, "Rule Based Grapheme to Phoneme Mapping for Hindi Speech
Synthesis", §3. This is not a statement of Ohala's rule; it is used here only for
word-final schwa:
* Context 2: schwa after y preceded by a high vowel is retained (priya).
* Context 3: schwa after a cluster ending in y, r, l or v is retained (kaavya, samprati,
  ashva, shukla).
* Context 6: other word-final schwas are deleted.

Choudhury et al. (2004, §5.2) give "the maximum length of allowable consonant clusters for
IAL is three".

**Also checked:**
* **Arora, Gessler & Schneider (2020, ACL):** does not state Ohala's rule. It quotes one of
  Narasimhan et al.'s rules with a two-consonant left context and the 89% figure.
* **Sitaram (2015, CMU thesis), §3.2.2:** describes Festvox's "simpler version" of
  Narasimhan et al.: delete final schwa; right to left; delete in VC_CV.
* **Tyson & Nagar (2009):** paywalled and not read. It is a prosodic, stress-based method,
  not Ohala's rule.

### Your five points, checked

| # | Your understanding | What the sources say |
|---|---|---|
| 1 | Schwa deletes in V C _ C V | Confirmed: the formula in Choudhury et al. (2004). Narasimhan et al. (2004) allow V C(C) on the left |
| 2 | Applies right to left, one deletion at a time | Confirmed: "Convention: The rule applies from right to left" (Choudhury et al. 2004); "marked to apply from right to left" (Narasimhan et al. 2004) |
| 3 | Not across a morpheme boundary | Partly right: only a boundary **in the left environment** blocks it. Boundaries on the right are allowed (namak++iin → namkiin; Narasimhan et al. 2004, p. 326–327) |
| 4 | Not if the result breaks phonotactics | Confirmed (Condition 2) |
| 5 | Word-final schwa handled separately, kept after some clusters | Not part of the quoted rule. Narasimhan et al. delete every final schwa; Choudhury (2003) keeps it after clusters ending in y/r/l/v and after high-vowel + y. Ohala's own word-final statement could not be checked |

### Where the sources disagree, and what I followed

1. **Left context: VC or VC(C)?** Choudhury et al. (2004) write VC. Narasimhan et al. (2004)
   write VC(C) and call their version "slightly modified". The only Ohala example with a
   cluster on the left (jangalii → janglii, Ohala 1983:128 as cited by Narasimhan et al.)
   needs VC(C), so I followed VC(C). The literal single-C reading is reported as an
   ablation (88.95% vs 89.21%).
2. **Right-hand V: can it be a schwa?** Narasimhan et al.'s prose says "(non-schwa) vowel".
   Their formula, their own ajagar → ajgar, and Choudhury et al.'s formula all need a
   surviving schwa to count. I followed the formula.
3. **Final schwa.** Narasimhan et al. delete every final schwa; Choudhury (2003) keeps
   some. I used Choudhury's contexts 2–3, because they are explicit and match your point 5.
   The ladder in §3 shows their effect separately.

All three choices were fixed before running the test evaluation, and none was changed
afterwards.

### What is implemented exactly and what approximately

| Condition | Status |
|---|---|
| V C(C) _ C V context | Exact formula; left cluster per Narasimhan et al. |
| Right to left, one deletion at a time; deletions feed and bleed later decisions | Exact |
| No morpheme boundary in the left environment | **Approximate.** The data has no morphology. Boundaries = spelling hyphens (compounds; Narasimhan et al. §4) plus a prefix list (below) |
| Output obeys Hindi phonotactics | **Approximate.** Ohala's cluster list is not available. Used instead: ≤ 3 consonants (Choudhury et al. 2004); the illegal clusters Narasimhan et al. print; and the cluster must occur between vowels in training-split pronunciations (767 clusters, `reports/ohala_attested_clusters.txt`, as Narasimhan et al. §6 suggest) |
| Word-final schwa | Not in the quoted rule. Choudhury (2003) contexts 2–3 |

**Prefix list.**
* **Candidates:** the Sanskrit upasargas, Narasimhan et al.'s printed prefixes, and common
  Hindi or Perso-Arabic prefixes.
* **Selection, on the training split only:** a candidate is kept if it matches at least 20
  training words and the dictionary's own hyphen in the pronunciation field (McGregor
  writes आलोक as `aa - l o k`) marks a boundary there at least 50% of the time.
* **Kept (23):** अति अधि अनु अप अभि अव आ उत् उद् उप निर् निष् परा परि प्र प्रति वि सम् सं सु सह अन स्व.
* **Dropped:** for example अ (32%), नि (24%), कु (21%), स (12%).
* **Suffixes:** no candidate passed. The dictionary almost never marks suffix boundaries, so
  none are used. By Condition 1, a suffix boundary could only matter for suffixes shaped
  C a C V.

**How many test words this approximation affects.**
* 271 test words get a prefix boundary; 22 have a spelling hyphen.
* The prefix boundaries change the rule's output for **54 words**: 29 become right, 21
  become wrong, and 4 change but stay wrong.
* Against the dictionary's marks on test (411 words have marks), the approximate
  boundaries have precision 72% and recall 44%.
* A separate **oracle** variant uses the dictionary's own marks. These come from the same
  field as the labels, so it is reported only as an upper bound.

## 2. Results (family-disjoint test, 2,669 words)

| System | Word acc. [95% CI] | Slot acc. | DEL P | DEL R | DEL F1 | 3-class slot acc. | WEAK F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority (KEEP) | 24.5 [22.9, 26.2] | 51.6 | – | 0 | 0 | 45.7 | 0 |
| Ohala-style rule (old) | 85.8 [84.5, 87.1] | 89.8 | 85.4 | 95.1 | 90.0 | 88.8 | 0 |
| **Ohala (1983) rule, approx. morphology (new)** | **89.2 [88.0, 90.4]** | 92.3 | 90.3 | 94.3 | 92.2 | 88.9 | 0 |
| Ohala (1983), oracle dictionary morphology | 90.5 [89.3, 91.6] | 93.1 | 90.9 | 95.3 | 93.0 | 89.8 | 0 |
| Logistic regression | 91.9 [90.9, 93.0] | 95.0 | 94.8 | 94.8 | 94.8 | 90.3 | 0 |
| **BiLSTM ensemble, as reported** (rule feature = old rule) | **95.5 [94.8, 96.3]** | 97.1 | 96.5 | 97.6 | 97.1 | 96.4 | 84.5 |
| BiLSTM, no rule feature (retrained, same seeds) | 95.8 [95.1, 96.6] | 97.3 | 96.9 | 97.5 | 97.2 | 96.5 | 85.2 |
| BiLSTM, rule feature = new rule (retrained, same seeds) | 95.4 [94.6, 96.2] | 97.1 | 97.0 | 97.1 | 97.0 | 96.4 | 84.8 |

The rules and logistic regression only output KEEP or DELETE, so their WEAK F1 is 0 by
construction.

Ladder of rule conditions (word accuracy): old 85.8 → core VC(C)_CV right to left, no
filters 84.5 → + phonotactic filter 86.2 → + final-schwa exceptions 88.9 → + prefix
morphology **89.2**.

Ablations of the new rule: literal single-C VC_CV 88.95; phonotactics from the printed
lists only, without the attested-cluster list, 87.5.

**Paired bootstrap** (10,000 resamples over test words; one-sided p = share of resamples
with difference ≤ 0; 0 of 10,000 means p < 0.0001):

| Comparison | Difference (points) [95% CI] | p (one-sided) | p (two-sided) |
|---|---:|---:|---:|
| BiLSTM (reported) − new Ohala rule | +6.3 [5.2, 7.5] | < 0.0001 | < 0.0001 |
| BiLSTM (reported) − logistic | +3.6 [2.7, 4.5] | < 0.0001 | < 0.0001 |
| BiLSTM (reported) − old rule | +9.7 [8.5, 11.0] | < 0.0001 | < 0.0001 |
| Logistic − new Ohala rule | +2.7 [1.5, 3.9] | < 0.0001 | < 0.0001 |
| New rule − old rule | +3.4 [2.4, 4.5] | < 0.0001 | < 0.0001 |
| BiLSTM with new-rule feature − BiLSTM (reported) | −0.07 [−0.60, +0.45] | 0.64 | 0.83 |

**Which BiLSTM number belongs to which setup**
* **Original setup (reported, unchanged):** the candidates were a plain BiLSTM and a BiLSTM
  with the old rule as a feature. Dev chose the rule-feature variant (96.18% vs 96.10%).
  Test: **95.5%**. This is the saved `models/bilstm_ensemble.pt`, re-scored here with no
  changes.
* **New-rule setup:** the candidates were a plain BiLSTM and a BiLSTM with the new rule as
  a feature, with the same seeds (2026–2028), epochs and early stopping. Dev chose the
  **plain** model (96.10% vs 95.88%). Test: 95.8%. The new-rule-feature model scores 95.4%
  on test (single seeds 94.6/95.1/95.5).
* The retrained plain model reproduces the original run exactly (seeds 95.32/95.73/95.13,
  dev 96.10).
* Choosing between the two setups by their test scores would be test-set selection, so the
  original 95.5% stays the headline.

## 3. Error analysis of the new rule

| Schwa position | Old rule | New rule | BiLSTM (reported) |
|---|---:|---:|---:|
| First syllable (n = 1,098) | 100% | 100% | 100% |
| Medial (n = 1,980) | 81.9% | 83.4% | 93.6% |
| Word-final (n = 1,490) | 92.8% | 98.6% | 99.7% |

* The new rule gets **288** test words wrong (old rule: 379); the BiLSTM gets 207 of those
  288 right.
* By schwa: 216 medial false deletions, 113 medial missed deletions, 13 word-final missed
  deletions and 8 word-final false deletions.
* Many medial false deletions are gold **WEAK** schwas (`(gold WEAK)` in
  `new_rule_top_error_patterns`). The rule has no reduced-schwa category, so it cannot get
  these right.
* The remaining errors are loanwords and lexical exceptions.

**The new rule is right where the old rule was wrong: 146 words.** By the condition that
made the difference: final-schwa exceptions 84, prefix morphology 28, VC(C) context 19,
phonotactic filter 15.

| Word | Source pronunciation | Old rule | New rule | Why |
|---|---|---|---|---|
| वाक्य, आदित्य, जातीय | `v aa k y @` … | final deleted | kept ✓ | final schwa after a cluster ending in y |
| नीरंध्र | `n ii - r a n dh r @` | final deleted | kept ✓ | cluster ending in r |
| आवरण | `aa - v @ r a n` | *āvraṇ* | *āvaraṇ* ✓ | prefix आ- blocks deletion |
| विगति | `v i - g a t i` | *vigti* | *vigati* ✓ | prefix वि- |
| चौंधला, मींचना | `c O n dh l aa` | kept | deleted ✓ | V C C _ C V (left cluster) |
| मरहठा | `m a r h a tth aa` | *marahṭhā* | *marhaṭhā* ✓ | right to left with the cluster filter |
| अवसादी | `a v @ - s aa d ii` | *avsādī* | *avasādī* ✓ | "vs" not attested between vowels |

**The old rule is right where the new rule is wrong: 55 words.** By the condition that made
the difference: prefix morphology 21 (false prefixes), final-schwa exceptions 13,
phonotactic filter 11, VC(C) context 10.

| Word | Source pronunciation | Old rule | New rule | Why |
|---|---|---|---|---|
| सुसरा, सुनना, सुनसार | `s u s r aa` | deleted ✓ | kept | false prefix सु- (the same failure as Narasimhan et al.'s ni-paṭaanaa) |
| सूत्र, पत्र, अक़्ल, उज़्र | `s uu t r` | deleted ✓ | kept | the dictionary deletes the final schwa after these clusters, in Perso-Arabic loans (अक़्ल, उज़्र) and some Sanskrit words (सूत्र, पत्र) |
| अंधकार, वसुंधरा | `a n dh @ k aa r` | kept ✓ | deleted | the VC(C) context over-applies |
| पतझड़, लगसी | `p a t jh a rr` | ✓ | wrong | cluster not attested in training pronunciations |
