# Toward Personalized P300 BCI Decoding: Project Report

*bigP3BCI StudyF, 10 subjects. Analyses 2026-11-24 to 2026-12-11. Updated against `main` at
`ee78b05` (after PR #21); reporting revision 2026-12-11.*

This report brings together every analysis in the repository: what was asked, how it was tested, and
what was found. Details, tables and code live in the linked notebooks and documents. Each run is listed
with its date, entry script, output directory, commit and Test access in
[`experiment_log.md`](experiment_log.md).

## 1. Summary

The project asks how three factors affect P300 speller decoding, as groundwork for personalized models:
- epoch rejection,
- the amount of current-session calibration data,
- data from a subject's earlier sessions.

It also compares a project-owned SWLDA with EEGNet-8,2 under a frozen protocol. Model fitting used
Train data only. Test/Static had already been inspected in an earlier experiment, so the formal Static
evaluation is not blind. The formal evaluation ran once under a frozen plan; Test/Dyn EEG was unseen
before that run and serves as a blind check. A later history-amount analysis reused the saved Static
epochs after the formal results were seen. It is reported separately as post hoc, a second use of Test.

Main findings:

1. **Blink-overlap rejection reduces character accuracy in this setup.** With SWLDA on all StudyF
   Train data, character accuracy is:
   - 78.9% when only basic faults are rejected (policy A);
   - 76.7% with an added 150 µV peak-to-peak ceiling (B);
   - 68.9% with an added blink-overlap rule (C).

   C is below A and B; B versus A is not significant. A8 and AT sensitivity checks reduce concern about
   dependence on large frontal artifacts, but do not identify the physiological source of the scores.
2. **Mean history gains are larger when current calibration is scarce.** With 3 current characters, adding
   the subject's two earlier sessions raises SWLDA validation AUC from 0.749 to 0.823. With 12 current
   characters, it raises AUC only from 0.820 to 0.832. Pooling other subjects' data directly made results
   worse in the tested unweighted SWLDA setup. Within-subject session-wise Euclidean alignment showed
   small positive mean changes, with all intervals including 0.
3. **EEGNet ranks flashes better than SWLDA.** The gain is +0.016 to +0.052 AUC across all 7
   calibration-budget cells and +0.022 to +0.052 across all 27 historical-amount cells, and every
   interval excludes 0. The gain is largest with the least current data.
4. **EEGNet's AUC advantage persists under soft clipping.** Under AT (tanh soft clipping), all
   EEGNet > SWLDA cells hold. SWLDA's budget-design history benefit holds at k = 3 and weakens at k = 6.
   Per-cell AT effects are within about 0.005 AUC, similar in size to device and epoch-rule effects.
5. **The formal Test evaluation supports most eligible comparisons**, using the predeclared verdict rule:
   - On previously seen Static, EEGNet > SWLDA replicates in 6/7 primary policy-A cells and 7/7
     secondary AT cells. On blind Dyn, each comparison replicates in 5/7 cells; none reverses direction.
   - All three history comparisons eligible for a verdict replicate on both conditions; all are SWLDA.
   - C below A and B replicates on Static. Static AUC is 0.015–0.033 below Train validation.
6. **Benefits differ across subjects.** At k = 3, 9/10 subjects gain from history with SWLDA. A
   current-minus-historical within-class EEG fluctuation gap correlates with gain (Spearman's
   ρ = +0.709). This is an exploratory association in the same ten subjects, requiring independent
   validation before prospective use.
7. **Post hoc Test history curves show similar descriptive trends.** In the committed Static figure,
   history gains are larger at k = 3 and 6 than at k = 12, and EEGNet is above matched-subset SWLDA in
   all 27 cells. These results are a second use of Test, not additional confirmatory replications.

## 2. Data and setup

- **Dataset**: PhysioNet bigP3BCI 1.0.0, StudyF row/column P300 speller, 10 subjects (F_03, F_05, F_06,
  F_07, F_08, F_20, F_21, F_23, F_24, F_25) from two sites (Duke, ETSU), 3 sessions each (SE001–SE003).
- **Train split**: 90 EDFs, 18 characters per session, 756 flashes per 6-character file. These supply
  the model-fitting and EEG feature-analysis data; earlier Test exposure is disclosed separately.
- **Test evaluation scope**: SE003 Static (primary condition, previously seen) and Dyn (blind check).
  The formal evaluation ran once; the subsequent post hoc analysis reused only saved Static epochs.
  DynBigram is not used. Earlier Test access is recorded in the experiment log.
- **Personalized design**: the main models use only the target subject's training data. Cross-subject
  pooling is a separate exploratory comparison.
  - In the calibration-budget design, SE003 Train characters 1–12 form the current-session calibration
    pool, and the last six characters are fixed report-only validation. Each fitted model is evaluated
    on that set; it is reused across the reported comparisons, not used to select its checkpoint.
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

B and C are separate additions to A; C does not include B's 150 µV ceiling.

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
- EEGNet uses class-weighted training loss; SWLDA's Platt calibration uses the natural training prior.
  Lower class-weighted log-loss reflects both discrimination and calibration under that metric; it
  does not by itself establish better probability calibration under the natural class prior.
- Paired differences use a 10,000-replicate subject bootstrap (percentile 95% interval).
- Policy comparisons on character accuracy use an exact binomial test on discordant characters.
- No correction for multiple comparisons. Analyses not in the main design are labelled exploratory.
  Grid cells reuse subjects and validation characters, so their counts are not independent replications.

**Safeguards**
- Protocols for EEGNet, AT, the sensitivity analyses and the formal Test evaluation were committed
  before their respective runs. The post hoc Test plan was committed before its run, after the formal
  Test results had been seen; this does not make it confirmatory.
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

The lower accuracy under C is consistent with losing useful decoding evidence through rejection;
this comparison does not isolate its physiological source. B's accuracy is numerically lower than A's,
but the paired comparison is not significant. Rule C also waits about 1.34 s for blink confirmation.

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

These checks reduce concern that A's accuracy depends on large frontal artifacts, and A remains the
main design. The nonsignificant comparisons do not establish equivalence. AT preserves timing
information and A8 retains Fz, so blink contributions cannot be excluded. The original protocol's
stronger source-attribution wording is qualified in its reporting note.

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

- History plus 3 current characters has a similar macro AUC to 12 current characters alone (0.823
  versus 0.820). No equivalence or noninferiority comparison was specified, so this suggests potential
  to reduce calibration rather than proving replacement of nine calibration characters.
- The mean benefit of history shrinks as k grows. Paired history gains are +0.074 [+0.029, +0.108]
  at k = 3, +0.028 [+0.001, +0.052] at k = 6 and +0.012 [−0.017, +0.041] at k = 12.
- Without history, class-weighted log-loss is 2.47 at k = 1. This indicates poor probabilistic
  performance under the metric, not a separate calibration-only assessment.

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

Direct unweighted donor pooling did not help in this SWLDA setup. This does not rule out other
cross-subject transfer methods. The EA analysis in §4.5 concerns within-subject sessions and does not
test alignment of donor subjects.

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
found after the run, no rule was changed. The comparison suggests sensitivity to the stopping rule;
it does not establish that a fixed E_k would generalize better to new subjects or sessions.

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

### 4.10 Formal Test evaluation (one formal run, [notebook 12](../notebooks/12_test_evaluation.ipynb), [results](test_evaluation_results.md))

![Test vs Train validation](figures/test_evaluation_verdicts.png)

**Plan and checks**
- The plan, code and model manifest were frozen at `f370b56` before EEG was read for this formal
  evaluation. Static had been seen in an earlier experiment; only Dyn was blind before this run.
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
  with a lower bound of −0.001. Under secondary AT, 7 of 7 replicate. On blind Dyn, A and AT each
  replicate in 5 of 7 cells; the other cells remain positive with intervals including 0. These
  comparison labels (primary A, secondary AT) are separate from the primary condition (Static).
- **History + current − current only**: all three judged cells replicate on both Static and Dyn (SWLDA A
  at k = 3 and 6, SWLDA AT at k = 3). All 9 cells that were not judged are positive on Test.
- **AT and device effects** stay within ±0.006.
- **Static Test AUC** is 0.015–0.033 below validation across model families. EEGNet − SWLDA remains
  positive in every cell, although effect sizes and intervals differ from validation. This range
  describes Static, not Dyn.
- **v3 policies on Static**:
  - Character accuracy: A 78.2%, B 74.8%, C 63.9%, A8 73.9%.
  - C − A (p = 1.5e-5) and C − B (p = 0.0023) replicate.
  - B − A and A8 − A were not significant on Train and were not judged.

![Test secondary results](figures/test_evaluation_secondary.png)

### 4.11 Individual differences in history benefit (exploratory, [report](individual_differences_report.md))

![Individual differences in history benefit and EEG fluctuation](figures/individual_differences_auc_gain.png)

The analysis relates each subject's SWLDA history gain to features extracted only from historical and
current calibration Train characters. It uses the same final six SE003 Train validation characters
as §4.3 for the outcome, and no official Test data. At k = 3, 9/10 subjects improve; gains range from
−0.091 (F_07) to +0.127 (F_03).

The within-class fluctuation measure is the square root of the mean flash variance within target and
non-target classes, weighted equally across classes, 16 channels, five 100 ms windows (100–600 ms)
and characters. The gap is current fluctuation minus historical fluctuation. Its Spearman correlation
with AUC gain is +0.709 at k = 3, +0.382 at k = 6 and +0.491 at k = 12. At the matched k = 3 scope,
ERP waveform similarity has a weak association (ρ = −0.115), while historical-minus-current ERP
separability has a positive association (ρ ≈ +0.60).

Sensitivity checks at k = 3:

- Removing one validation character from one subject at a time leaves ρ between +0.600 and +0.806.
- Partial Pearson r with History + Current AUC, adjusting for Current-only AUC, is +0.750.
- In leave-one-subject-out fits conditional on knowing Current-only validation AUC, adding the gap
  reduces mean absolute error from 0.0614 to 0.0487. It increases error at k = 6 and 12.
- With the same eight subjects available under all feature-extraction policies, ρ is +0.643 for A,
  +0.548 for B and +0.571 for C. B and C are separate additions to A. The original SWLDA outcomes stay
  fixed; only feature-extraction masks change. Two subjects lack enough target flashes under stricter QC.

The gap is a candidate marker, not a validated rule for deciding whose history to use. Feature
selection and checks reuse the same ten subjects, and the adjusted prediction requires labeled
validation outcomes. The measure can reflect neural activity, artifacts and other variability;
independent participants are needed to assess prospective prediction.

### 4.12 Historical data amount on Test (post hoc, second use of Test, [results](test_history_amount_results.md))

![Historical data amount on Test Static, post hoc second use of Test](figures/test_history_amount_auc.png)

This analysis was decided after the formal Test results were seen. Its plan and code were committed
at `fc92aa2` before execution on 2026-12-11. It scores 2,550 saved SWLDA models and 1,350 saved
fixed-E_k EEGNet models under policy A on the formal evaluation's saved SE003 Static epochs and masks.
It opens no Test EDF and fits no parameters on Test; reusing Test epochs still counts as using Test.
As in the formal evaluation, 119/120 Static characters are valid. Dyn is not reused here. Here,
"second use" refers to reuse after the formal evaluation; the earlier Static experiment remains
part of the access history.

The experiment log records that all 3,900 models reproduced their saved Train-validation scores with
maximum difference 0, and all 40 anchor models reproduced the formal Test scores with difference 0.
For each (H, k), the figure averages five EEGNet (subset, seed) models within each subject; its SWLDA
curve uses the same five subsets, with repeats retained. Macro means and paired intervals then use
the ten subjects. The SWLDA mean over all subsets is saved separately.

Descriptively, the committed figure shows:

- Both decoders gain as historical amount increases at k = 0, 3 and 6, with a flatter curve at k = 12.
- EEGNet is above matched-subset SWLDA in all 27 H × k cells; the displayed subject-bootstrap 95%
  intervals of those differences are above 0.
- More history can still improve EEGNet beyond H = 3 at k = 3 and 6, although the curves are not
  uniformly increasing at every adjacent point.

These are descriptive trends after Test exposure. No replication verdict is assigned, and these
27 cells do not extend the formal evaluation's replication counts. The displayed intervals compare
EEGNet with SWLDA; they do not test H − H0 or establish that calibration can be replaced. The fixed-E_k
models also differ from the inner-validation models in §4.10, so their endpoints should not be equated.

## 5. Implications for personalized decoding

- **Evaluate rejection against decoding outcomes.** With the present detector, rejecting blink-overlap
  epochs reduces character accuracy. A's point estimate exceeds B's, but that difference is not
  significant. These results support A for this pipeline, not a general rule to minimize all rejection.
- **Consider a subject's own earlier sessions when calibration is scarce.** SWLDA shows a larger mean
  benefit at small k. History plus 3 current characters and 12 current characters alone have similar
  macro AUC, suggesting potential calibration savings. Equivalence, user time and online utility
  remain untested. Direct unweighted cross-subject pooling did not help; within-subject EA showed no
  clear average benefit. Cross-subject alignment was not tested.
- **Consider EEGNet for flash discrimination.** It has higher AUC across the tested budgets, with the
  largest main-run gain at current-only k = 3. Its lower class-weighted log-loss is additional evidence
  about probabilistic performance under that metric, not proof of superior calibration. Character
  accuracy, latency and online feedback require separate evaluation.
- **Assess individual transfer before relying on history.** F_06 and F_23 remain weak with both
  decoders, and F_07 can lose from history. The fluctuation gap offers an exploratory candidate for
  further study; it does not yet support an automatic per-subject history-selection policy.

## 6. Limitations

- Ten subjects from a single study. Each subject has 6 validation characters per session, so character
  accuracy is coarse.
- The Test Static data had been read in an earlier experiment, so the primary Test analysis is not
  blind. Dyn was blind before the formal run and is reported as AUC only. Both current Test analyses
  are limited to SE003; the scope of earlier Static exposure was not fully recorded. The later history
  curves reuse Static after formal results were seen, and are post hoc rather than confirmatory.
- There is no correction for multiple comparisons. The history-amount, EA, cross-subject and individual
  differences analyses are exploratory. Grid cells share subjects, models and outcomes.
- The individual-differences features were explored in the same ten-person cohort. Their associations
  do not establish mechanism, and the adjusted prediction analysis needs labeled validation outcomes.
- Nonsignificant differences do not establish equivalence. Blink sensitivity does not exclude residual
  artifact timing information, and lower log-loss alone does not isolate probability calibration.
- EEGNet used one architecture with fixed hyperparameters. The epoch-rule comparison (§4.8) suggests the
  frozen inner-validation rule can stop too early for some subjects.
- All results are offline. Online feedback (SelectedTarget) was not used as a metric.

## 7. Reproducibility

- **Environments**: `bigp3bci` (CPU) and `bigp3bci-gpu` (CUDA PyTorch for the GPU EEGNet runs and Test
  inference).
- **Commands**: the README's Reproduction section lists the command for each analysis.
- **Reports**: the experiment-report notebooks read saved outputs; raw inventory and manual QC also
  have interactive sections. Builders are listed in the README. The individual-differences report links
  its analysis notebooks; the post hoc Test history figure is drawn by `scripts/plot_test_history_amount.py`.
- **Excluded from git**: `outputs/` and `data/`. The previously documented output backup is dated
  2026-12-10; it does not by itself establish coverage of the later runs. The committed notebooks,
  figures and experiment log provide report evidence; full numeric and hash audits require the
  corresponding saved outputs. This reporting revision did not rerun or rescore Test data.
- **Protocols**:
  - [`eegnet_protocol.md`](eegnet_protocol.md)
  - [`at_robustness_protocol.md`](at_robustness_protocol.md)
  - [`blink_sensitivity_protocol.md`](blink_sensitivity_protocol.md)
  - [`history_amount_exploratory_protocol.md`](history_amount_exploratory_protocol.md)
  - [`ea_sensitivity_protocol.md`](ea_sensitivity_protocol.md)
  - [`cross_subject_swlda_protocol.md`](cross_subject_swlda_protocol.md)
  - [`test_evaluation_plan.md`](test_evaluation_plan.md)
  - [`test_history_amount_plan.md`](test_history_amount_plan.md) (post hoc)
- **Additional results**: [`individual_differences_report.md`](individual_differences_report.md) and
  [`test_history_amount_results.md`](test_history_amount_results.md).
