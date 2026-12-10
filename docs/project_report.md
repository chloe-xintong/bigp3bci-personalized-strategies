# Toward Personalized P300 BCI Decoding: Project Report

*bigP3BCI StudyF, 10 subjects. Analyses 2026-11-24 to 2026-12-10. Repository state: `main` after PR #15.*

This report brings together every analysis in the repository: what was asked, how it was tested, and
what was found. Details, tables and code live in the linked notebooks and documents. Each run is listed
with its date, entry script, output directory, commit and Test access in
[`experiment_log.md`](experiment_log.md).

## 1. Summary

The project asks how three factors affect P300 speller decoding, as groundwork for personalized models:
- epoch rejection,
- the amount of current-session calibration data,
- data from a subject's earlier sessions.

It also compares a project-owned SWLDA with EEGNet-8,2 under a frozen protocol. All model development
used Train data only. The held-out Test split was read once, at the end, under a plan frozen beforehand.

Main findings:

1. **Adding rejection rules lowers accuracy.** With SWLDA on all StudyF Train data, character accuracy is:
   - 78.9% when only basic faults are rejected (policy A);
   - 76.7% with an added 150 µV peak-to-peak ceiling (B);
   - 68.9% with an added blink-overlap rule (C).

   Blink sensitivity checks show that A's accuracy comes mainly from the P300, not from blink artifacts.
2. **Earlier sessions help most when current calibration is scarce.** With 3 current characters, adding
   the subject's two earlier sessions raises SWLDA validation AUC from 0.749 to 0.823. With 12 current
   characters, it raises AUC only from 0.820 to 0.832. Pooling other subjects' data directly made results
   worse, and session-wise Euclidean alignment did not help on average.
3. **EEGNet ranks flashes better than SWLDA.** The gain is +0.016 to +0.052 AUC across all 7
   calibration-budget cells and +0.022 to +0.052 across all 27 historical-amount cells, and every
   interval excludes 0. The gain is largest with the least current data.
4. **The conclusions hold under a different artifact treatment.** Under AT (tanh soft clipping), all
   EEGNet > SWLDA cells hold. The history benefit holds where it was clear, and AT itself moves AUC by at
   most about 0.005.
5. **The conclusions replicate on the held-out Test split** (SE003, run once):
   - EEGNet > SWLDA replicates in 13 of 14 primary cells (Static, policies A and AT), and no cell reverses
     direction.
   - Every cell where history had a clear Train effect replicates.
   - The ranking of rejection policies replicates (C below A and B).
   - Test AUC is about 0.02 below validation for every model family.

## 2. Data and setup

- **Dataset**: PhysioNet bigP3BCI 1.0.0, StudyF row/column P300 speller, 10 subjects (F_03, F_05, F_06,
  F_07, F_08, F_20, F_21, F_23, F_24, F_25) from two sites (Duke, ETSU), 3 sessions each (SE001–SE003).
- **Train split**: 90 EDFs, 18 characters per session, 756 flashes per 6-character file. These are
  the only data used for development.
- **Test split**: SE003 only, read once. Static (primary) and Dyn (blind check) conditions; DynBigram is
  not used.
- **Personalized design**: every model is fitted for one subject.
  - In the calibration-budget design, SE003 Train characters 1–12 form the current-session calibration
    pool, and the last six characters are a fixed validation set that is evaluated once.
  - "History" means the subject's SE001 and SE002 Train data, 36 characters.

## 3. Methods

**Preprocessing** (`src/bigp3bci_preprocessing.py`, [notebook 02](../notebooks/02_preprocessing.ipynb))
- Causal 60 Hz notch and 0.5–30 Hz Butterworth bandpass, run as streaming SOS filters.
- A 10 s startup period at the start of each file is excluded.
- Epochs are 0–800 ms after flash onset: 205 samples at 256 Hz, no baseline correction.
- Continuous fixed-threshold QC flags channels but never drops or interpolates them.

**Epoch policies** ([notebook 05](../notebooks/05_epoch_policy_comparison.ipynb))
- **A**: reject basic hard faults only.
- **B**: A plus a 150 µV peak-to-peak ceiling.
- **C**: A plus overlap with a blink candidate. The blink detector is frozen, see
  [`blink_detector_freeze.md`](blink_detector_freeze.md).

**SWLDA** ([notebook 06](../notebooks/06_swlda_comparison.ipynb))
- Project-owned stepwise OLS: enter at p < 0.10, remove at p > 0.15, at most 60 features.
- Features are 256 fixed window means (16 channels × 16 windows).
- Scaling and feature selection use only each model's retained training epochs.

**EEGNet-8,2** ([`eegnet_protocol.md`](eegnet_protocol.md), frozen at `c1f7398` before the first
training run)
- Input: 16 channels × 205 samples in µV, standardized with statistics from the training epochs.
- Training: Adam (1e-3), batch 64, class-weighted cross-entropy, deterministic algorithms, 5 seeds.
- The epoch count is the median best epoch of 3 inner folds (early stopping on flash log-loss). The
  historical-amount design instead uses a fixed E_k, set before training.

**Character decoding**: for each of the 36 characters, the mean score of flashes in which that character
is lit minus the mean score of flashes in which it is not. Flashes rejected by the policy get no score.

**Metrics and statistics**
- Primary metric: flash ROC-AUC, computed per subject and macro-averaged.
- Secondary metrics: class-weighted flash log-loss and character accuracy.
- Paired differences use a 10,000-replicate subject bootstrap (percentile 95% interval).
- Policy comparisons on character accuracy use an exact binomial test on discordant characters.
- No correction for multiple comparisons. Analyses not in the main design are labelled exploratory.

**Safeguards**
- Protocols for EEGNet, AT, the sensitivity analyses and Test were committed before their runs.
- `src/bigp3bci_data_policy.py` rejects any Test path in development code, and a unit test fails if
  code names a Test folder.
- Every output directory records its configuration and input hashes. Existing outputs are never
  overwritten.

## 4. Results

### 4.1 Epoch rejection (SWLDA v3, [notebook 06](../notebooks/06_swlda_comparison.ipynb))

![Character accuracy by rejection strategy](figures/character_accuracy_by_strategy.png)

Across all 10 subjects × 3 sessions, the first 2/3 of each session's characters train the model and the
last 1/3 (180 characters) validate it:

| | A | B | C |
|---|---|---|---|
| Correct characters (of 180) | 142 (78.9%) | 138 (76.7%) | 124 (68.9%) |
| Characters with no output | 0 | 1 | 6 |

Each added rule removes epochs that still carry usable P300 information. Rule C also has to wait
1.34 s for blink confirmation.

### 4.2 Blink sensitivity ([protocol](blink_sensitivity_protocol.md))

![Character accuracy for A, B, C, A8 and AT](figures/blink_sensitivity_accuracy.png)

C's loss relative to A comes almost entirely from F_05 and F_25, the two subjects with the most blink
overlap. Two variants keep every policy-A epoch:
- **A8** uses 8 channels, with Fz as the only frontal channel;
- **AT** applies a per-channel tanh soft clip.

Results:
- A8 reaches 145/180 characters (80.6%) and AT 143/180 (79.4%), against 142/180 for A.
- Neither differs from A on the paired binomial test (p = 0.55 and 1.0).
- F_05 stays at 18/18 under both.

By the pre-specified rule, A's accuracy is therefore mainly P300 driven, and A stays the main design.

### 4.3 Calibration budget (SWLDA, [notebook 07](../notebooks/07_swlda_calibration_budget.ipynb))

![Calibration-budget curves](figures/calibration_budget_auc.png)

Macro validation flash AUC:

| Training data | AUC |
|---|---|
| History only (k = 0) | 0.809 |
| Current only, k = 3 | 0.749 |
| Current only, k = 12 | 0.820 |
| History + current, k = 3 | 0.823 |
| History + current, k = 12 | 0.832 |

- With history, 3 current characters do better than 12 current characters without it.
- The benefit of history shrinks as k grows.
- Without history, a small budget also gives badly calibrated probabilities: log-loss is 2.47 at k = 1.

### 4.4 Historical data amount (SWLDA, exploratory, [notebook 08](../notebooks/08_history_amount_exploratory.ipynb))

![Macro mean by historical amount](figures/history_amount_macro.png)

Every subset of the six earlier-session files was fitted (H = 0–6 files, 6 characters each), giving
2,550 models.
- Gains are largest at small k and flatten after about 3 files (18 characters).
- At k = 3, macro AUC (averaged over all subsets) rises from 0.749 (H = 0) to 0.814 (H = 3) and 0.823
  (H = 6).

### 4.5 Euclidean alignment (exploratory, [notebook 09](../notebooks/09_ea_sensitivity.ipynb))

![EA condition AUC](figures/ea_condition_auc.png)

Session-wise EA changes history + current by +0.001, +0.005 and +0.007 AUC at k = 3, 6 and 12. All
intervals include 0, and only 5–6 of 10 subjects are positive. F_07, the subject with the largest session
drift, gains 0.04–0.07. The main design is unchanged.

### 4.6 Cross-subject pooling (exploratory, [`cross_subject_swlda_pr.md`](cross_subject_swlda_pr.md))

Adding the other nine subjects' S1/S2 data, unweighted, to a subject's current calibration lowers AUC
compared with current only:

| k | Change in AUC | 95% interval |
|---|---|---|
| 3 | −0.042 | [−0.074, −0.005] |
| 6 | −0.080 | [−0.121, −0.036] |
| 12 | −0.092 | [−0.130, −0.044] |

In this setup, history helps only when it comes from the same subject.

### 4.7 EEGNet vs SWLDA: calibration budget ([notebook 10](../notebooks/10_eegnet.ipynb))

![EEGNet vs SWLDA by calibration budget](figures/eegnet_calibration_budget_auc.png)

The data, splits and epochs are identical to §4.3. 350 EEGNet models were trained (7 cells × 10
subjects × 5 seeds).

| Scheme | k | SWLDA | EEGNet | EEGNet − SWLDA [95% CI] |
|---|---|---|---|---|
| Current only | 3 | 0.749 | 0.801 | +0.052 [+0.027, +0.077] |
| Current only | 6 | 0.795 | 0.821 | +0.026 [+0.013, +0.042] |
| Current only | 12 | 0.820 | 0.846 | +0.026 [+0.016, +0.037] |
| History + current | 0 | 0.809 | 0.827 | +0.018 [+0.009, +0.027] |
| History + current | 3 | 0.823 | 0.839 | +0.016 [+0.007, +0.025] |
| History + current | 6 | 0.822 | 0.842 | +0.019 [+0.001, +0.036] |
| History + current | 12 | 0.832 | 0.857 | +0.026 [+0.015, +0.036] |

- Within EEGNet, history + current minus current only is +0.038, +0.021 and +0.012 at k = 3, 6 and 12.
  8–9 of 10 subjects are positive, but every interval includes 0.
- F_07's history does not transfer: inner validation stops after 1–4 epochs, and its AUC falls below
  current only.

### 4.8 EEGNet historical data amount (exploratory, [notebook 10](../notebooks/10_eegnet.ipynb))

![EEGNet vs SWLDA by historical data amount](figures/eegnet_history_amount_auc.png)

1,350 models were trained with a fixed E_k and compared with SWLDA on the same subsets.
- EEGNet is higher in all 27 cells, by +0.022 to +0.052.
- The EEGNet gain from six history files (H6 − H0) is +0.054 at k = 3, +0.027 at k = 6 and +0.012 at
  k = 12.
- With six files and no current data, EEGNet reaches 0.840. That lies between current-only k = 6 (0.831)
  and k = 12 (0.856).
- EEGNet keeps gaining from H = 3 to H = 6, while SWLDA levels off.

A post hoc comparison found that fixed E_k beats inner validation by +0.010 to +0.017 AUC in six of seven
cells. The difference comes from inner folds that stopped very early, mostly for F_07. Because this was
found after the run, no rule was changed, and the main-run EEGNet results are somewhat conservative.

### 4.9 AT robustness (secondary, [notebook 11](../notebooks/11_at_robustness.ipynb), [results](at_robustness_results.md))

![A vs AT verdict comparisons](figures/at_robustness_verdicts.png)

Both designs were rerun with AT, the tanh soft clip, for SWLDA and for EEGNet. The EEGNet runs used a
GPU, with a same-device control for policy A.

| Comparison | Result under AT |
|---|---|
| EEGNet − SWLDA | Holds in all 7 budget cells and all 27 history cells |
| History + current − current only | SWLDA holds at k = 3 and weakens at k = 6 (interval includes 0, same direction) |
| H − H0 | Holds in 21 of 22 testable cells |
| AT − A, per cell | −0.003 to +0.004 |
| A on GPU − A on CPU, per cell | −0.003 to +0.005 (same size as AT − A) |

No cell reverses direction under AT.

### 4.10 Test evaluation (run once, [notebook 12](../notebooks/12_test_evaluation.ipynb), [results](test_evaluation_results.md))

![Test vs Train validation](figures/test_evaluation_verdicts.png)

**Plan and checks**
- The plan, code and model manifest were frozen at `f370b56` before any Test EEG was read.
- All 1,230 saved models were rebuilt and checked against their stored Train-validation scores. The
  maximum difference was 1.1e-16.
- The 40 Test files match PhysioNet's published SHA-256.
- The formal run scored the models without fitting anything on Test.

**Valid characters**
- Static: 119 of 120. One F_21 character has only 36 flashes and was excluded under the
  pre-specified rule.
- Dyn: 120 of 120.

**Verdict rule**: a comparison is judged only where its Train interval excludes 0.
- **Replicates**: same direction on Test, and the Test interval excludes 0.
- **Not confirmed**: same direction, but the Test interval includes 0.
- **Inconsistent**: opposite direction.

| Condition | Replicates | Not confirmed | Inconsistent | Not judged |
|---|---|---|---|---|
| Static (primary; seen in an earlier experiment) | 16 | 1 | 0 | 9 |
| Dyn (blind check) | 13 | 4 | 0 | 9 |

- **EEGNet − SWLDA**: under A, 6 of 7 cells replicate. The exception is current-only k = 6: +0.018,
  with a lower bound of −0.001. Under AT, 7 of 7 replicate.
- **History + current − current only**: all three judged cells replicate on both Static and Dyn (SWLDA A
  at k = 3 and 6, SWLDA AT at k = 3). All 9 cells that were not judged are positive on Test.
- **AT and device effects** stay within ±0.006.
- **Test AUC** is 0.015–0.033 below validation for every model family, so the gaps between models are
  preserved.
- **v3 policies on Static**:
  - Character accuracy: A 78.2%, B 74.8%, C 63.9%, A8 73.9%.
  - C − A (p = 1.5e-5) and C − B (p = 0.0023) replicate.
  - B − A and A8 − A were not significant on Train and were not judged.

![Test secondary results](figures/test_evaluation_secondary.png)

## 5. Implications for personalized decoding

- **Reject as little as possible.** The P300 survives moderate artifacts, and rejection costs
  characters. Basic fault checks (policy A) are the best of the policies tested, on both Train and Test.
- **Reuse a subject's own earlier sessions.** They can stand in for most of the current-session
  calibration: history plus 3 characters matches 12 characters without history. Other subjects' data
  should not be pooled naively, and alignment alone does not fix that.
- **Prefer EEGNet when calibration is short.** It gives the largest gain at small budgets and keeps
  using more history than SWLDA. Its probabilities are also better calibrated across sessions.
- **Watch individual subjects.** A minority of subjects stay weak with both decoders (F_06, F_23), and
  one subject's history does not transfer (F_07). A personalized system needs a per-subject check before
  it relies on old data.

## 6. Limitations

- Ten subjects from a single study. Each subject has 6 validation characters per session, so character
  accuracy is coarse.
- The Test Static data had been read in an earlier experiment, so the primary Test analysis is not
  blind. Dyn is blind but is reported as AUC only. Only SE003 Test was used.
- There is no correction for multiple comparisons. The history-amount, EA and cross-subject analyses are
  exploratory.
- EEGNet used one architecture with fixed hyperparameters. The epoch-rule comparison (§4.8) suggests the
  frozen inner-validation rule can stop too early for some subjects.
- All results are offline. Online feedback (SelectedTarget) was not used as a metric.

## 7. Reproducibility

- **Environments**: `bigp3bci` (CPU) and `bigp3bci-gpu` (CUDA PyTorch for the GPU EEGNet runs and Test
  inference).
- **Commands**: the README's Reproduction section lists the command for each analysis.
- **Reports**: notebooks 01–12 read saved outputs only, and each has a `scripts/build_*_notebook.py`
  builder.
- **Excluded from git**: `outputs/` and `data/`. A verified copy of `outputs/` from 2026-12-10 exists
  outside the repository, with SHA-256 for every file.
- **Protocols**:
  - [`eegnet_protocol.md`](eegnet_protocol.md)
  - [`at_robustness_protocol.md`](at_robustness_protocol.md)
  - [`blink_sensitivity_protocol.md`](blink_sensitivity_protocol.md)
  - [`history_amount_exploratory_protocol.md`](history_amount_exploratory_protocol.md)
  - [`ea_sensitivity_protocol.md`](ea_sensitivity_protocol.md)
  - [`cross_subject_swlda_protocol.md`](cross_subject_swlda_protocol.md)
  - [`test_evaluation_plan.md`](test_evaluation_plan.md)
