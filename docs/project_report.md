# Toward Personalized P300 BCI Decoding: Epoch Rejection, Calibration Budget and Historical Data in bigP3BCI StudyF

*Xintong Xu, Tianju He, Ke Xu. ECE 590 Brain–Computer Interfaces, project report, December 2026.
Data: bigP3BCI StudyF, 10 participants, 3 sessions each.*

## Abstract

P300 spellers let people with severe motor impairment communicate, but every session usually begins
with several minutes of calibration, and decoders trained on one session degrade on the next. We ask
three practical questions for a personalized P300 decoder on the public bigP3BCI StudyF dataset
(10 participants, including target end users, 3 sessions each): (1) how strictly should noisy and
blink-contaminated epochs be rejected, (2) how much current-session calibration is needed, and
(3) can a participant's own earlier sessions replace part of it? We compare a stepwise linear
discriminant (SWLDA) baseline with the convolutional network EEGNet-8,2.

All models were fitted on Train data with a chronological, character-level validation split.
Protocols were frozen before each run, and a code-level guard blocked access to the Test split.
Rejecting blink-overlap epochs lowered character accuracy from 78.9% to 68.9% (180 validation
characters). Adding two earlier sessions raised SWLDA flash AUC from 0.749 to 0.823 with three
current characters, matching twelve current characters alone (0.820). EEGNet exceeded SWLDA in every
calibration-budget cell (+0.016 to +0.052 AUC). Naive pooling of other participants' data hurt (−0.042
to −0.092 AUC). A single, preregistered Test evaluation confirmed most eligible comparisons, including
the history benefit and the EEGNet advantage. Results are offline and based on ten participants;
history gains vary across individuals.

## 1. Introduction

### 1.1 Problem and motivation

The P300 speller [1] presents a grid of characters and flashes groups of them in random order. When
the character the user is attending to flashes, the brain produces a positive deflection about
250–500 ms later, the P300 event-related potential. A classifier detects these responses and infers
the intended character. Because it needs no muscle control, the speller is one of the few
communication options for people with advanced amyotrophic lateral sclerosis (ALS) [2, 5].

Three practical problems limit daily use:

- **Calibration burden.** Each session usually starts with supervised copy-spelling to train the
  classifier. In StudyF, one character takes 126 flashes at a 250 ms stimulus onset asynchrony, about
  32 s of stimulation. Twelve calibration characters therefore take more than 6 minutes before any free
  communication. For users who tire quickly, every calibration minute counts.
- **Nonstationarity across sessions.** EEG changes between sessions with electrode placement,
  impedance, fatigue and disease progression. A classifier trained on yesterday's data may not
  transfer [9].
- **Artifacts.** Eye blinks and movement produce large frontal potentials. Rejecting contaminated
  epochs is common practice, but each rejected epoch also removes evidence about the attended
  character.

A *personalized* decoder that reuses a participant's own earlier sessions, needs little new
calibration and handles artifacts sensibly would directly reduce setup time. This project builds the
groundwork for such a decoder on a public, multi-site dataset that includes target end users [6].

### 1.2 Research questions and hypotheses

| | Question | Hypothesis tested |
|---|---|---|
| RQ1 | How strictly should epochs be rejected? | Strict blink-overlap rejection lowers character accuracy compared with rejecting only hard faults |
| RQ2 | How much current-session calibration is needed, and can earlier sessions replace part of it? | Adding the participant's own earlier sessions improves flash AUC, most when current calibration is scarce |
| RQ3 | Does a compact CNN outperform the classical SWLDA baseline at small budgets? | EEGNet-8,2 ranks flashes better than SWLDA across calibration budgets |
| RQ4 | Do the benefits hold on held-out data and across individuals? | Validated comparisons replicate on the Test split; history benefit varies by participant |

Secondary questions, reported as exploratory: how history gains scale with the amount of historical
data, whether Euclidean alignment [11] or other participants' data help, and which participant
characteristics relate to history benefit.

### 1.3 Contributions

1. A causal, Train-only preprocessing and evaluation pipeline for bigP3BCI StudyF, with a code-level
   guard against Test access and frozen protocols for every confirmatory analysis.
2. A controlled comparison of three epoch-rejection policies and two artifact sensitivity variants.
3. Calibration-budget and historical-amount curves for SWLDA and EEGNet-8,2. Experiments E1–E5
   (Table 1) fit about 4,650 models in total.
4. A single preregistered Test evaluation with a predeclared replication rule.

## 2. Literature review

**The P300 speller and its paradigms.** Farwell and Donchin introduced the P300 speller with a 6 × 6
matrix whose rows and columns flash in turn [1]. Sellers and Donchin showed that people with ALS can
produce a usable P300 response [2]. The row/column paradigm suffers from adjacency errors and
double flashes. Townsend et al. proposed the checkerboard paradigm, which flashes quasi-random groups
of characters that are not adjacent in the grid. It raised online accuracy from 77% to 92% in 18
participants [4]. StudyF, the data used here, comes from Mainsah et al. [5]. That study compared
"static" data collection, a fixed number of flashes per character, with Bayesian dynamic stopping,
which halts flashing once the classifier is confident. In online tests with ALS participants, dynamic
stopping raised communication rates by 100–300% at similar accuracy. The bigP3BCI dataset [6]
releases this and other Duke University and East Tennessee State University (ETSU) P300 studies in a
common EDF+ format, recorded with BCI2000 [14].

**Classifiers.** Krusienski et al. compared five P300 classifiers and found SWLDA and Fisher's linear
discriminant to be the most effective and practical [3]. SWLDA has since become the standard baseline,
and it was the online classifier in the source studies [4, 5]. Lotte et al. reviewed a decade of EEG
classification research [7]. They found adaptive and Riemannian methods strong, while deep learning had not
yet convincingly improved on the state of the art at that time. EEGNet [8] is a compact convolutional
network built from depthwise and separable convolutions. Its layers mirror classical EEG feature
extraction, and it has few parameters, so it is suited to the limited training data typical of BCI. Cecotti and Gräser were the first to apply convolutional networks to P300 detection in a speller
[15]. Whether a compact CNN beats a well-implemented SWLDA in the low-calibration, within-subject
regime is therefore an open, practical question.

**Artifact handling.** Epochs with large artifacts are commonly excluded from ERP analysis by a fixed
peak-to-peak threshold. Jas et al. showed that such thresholds are better chosen from the data, by
cross-validation, than set by hand, and that bad epochs can often be repaired rather than discarded
[16]. For decoding, the question is different. A rejected epoch removes noise, but it also removes
evidence about the attended character. Whether rejection helps a P300 classifier must therefore be
judged by decoding accuracy, which is what our E1 experiment does.

**Reducing calibration.** Jayaram et al. framed calibration reduction as transfer learning across
sessions and subjects [9]. Lu et al. started a P300 speller from a subject-independent model trained
on other users and adapted it online. After 10–20 spelled characters, their adapted model approached
a fully supervised subject-specific model [10]. He and Wu proposed Euclidean alignment (EA). EA whitens
each session or subject by its mean covariance so that data from different sources share a common
reference, and it improved cross-subject transfer for motor imagery and ERP classification [11].
These studies motivate two strategies we test: reusing a participant's own earlier sessions, and
pooling or aligning data across participants.

**Gap addressed here.** Most calibration-reduction work studies cross-subject transfer or online
adaptation, often in healthy users and with one classifier. We provide, on a public multi-site dataset
with target end users, a joint and controlled study of three things: epoch rejection, current
calibration amount and same-subject historical data. We use both a classical and a deep decoder,
run a leakage-controlled validation, and add a single preregistered Test evaluation.

## 3. Data and signal-processing approach

### 3.1 Dataset

- **Source.** PhysioNet bigP3BCI 1.0.0 [6], StudyF [5]: 10 participants (F_03, F_05, F_06, F_07,
  F_08, F_20, F_21, F_23, F_24, F_25) from two sites, Duke (4) and ETSU (6). The dataset lists target
  end users for this study. Each participant has 3 sessions (SE001–SE003).
- **Acquisition.** EEG was recorded with BCI2000 [14] and g.tec amplifiers at 256 Hz [6]. We used 16
  channels: F3, Fz, F4, T7, C3, Cz, C4, T8, CP3, CP4, P3, Pz, P4, PO7, PO8 and Oz. The stored signals
  already include each site's acquisition filters. The EDF headers list 0.1–60 Hz with a 60 Hz notch
  at Duke, and 0.5–30 Hz with a 58–62 Hz notch at ETSU.
- **Paradigm.** PhysioNet lists StudyF as a checkerboard-paradigm study [6]. In the Train files used
  here, the speller has 36 characters (6 × 6). Each flash lights a group of 3–5 characters, and flashes
  start every 250 ms. Each character is spelled with 126 flashes, 14 of which contain the target. The
  target-to-non-target ratio is therefore 1 : 8, a strong class imbalance.
- **Train split.** 90 EDF files (10 participants × 3 sessions × 3 files). Each file holds 6 characters
  and 756 flashes, so each session has 18 calibration-phase characters.
- **Test split.** Each session also has online test-phase files with feedback. Only SE003 was used: the
  Static condition (fixed 126 flashes) as the primary held-out condition, and the Dyn condition
  (dynamic stopping [5]) as a check. DynBigram and earlier sessions' Test files were not used.

### 3.2 Preprocessing

All preprocessing is causal, so it can run unchanged in an online system:

1. **Filtering.** A 60 Hz notch (Q = 30) followed by a 4th-order Butterworth 0.5–30 Hz bandpass,
   applied as streaming second-order sections. The band keeps the P300 and slower ERP components and
   removes drift and line noise. The notch matters for ETSU, whose stored signals retain a residual
   60 Hz peak despite the acquisition notch. Filter state starts from the first sample's steady state.
   The first 10 s of each file are a startup period whose epochs are excluded.
2. **Epoching.** 0–800 ms after each flash onset, 205 samples. No baseline correction is applied,
   because at a 250 ms onset asynchrony any pre-stimulus window contains the response to the
   previous flash.
3. **Continuous quality control.** Fixed thresholds on 2 s windows flag non-finite, flat, constant or
   extreme segments. Channels are flagged but never dropped or interpolated, so every model sees the
   same 16 channels.

Figure 1 shows the continuous signals before and after filtering for one file per site. Figure 2 shows
the resulting grand-average ERP.

![Figure 1](figures/filter_by_site.png)

*Figure 1. Continuous EEG (16 channels, 30–40 s) and Welch power spectra before and after the causal
filter, for one Train file per site (Duke F_05 SE001, ETSU F_03 SE001). Waveform scales are identical
within a site.*

![Figure 2](figures/erp_target_nontarget.png)

*Figure 2. Target versus non-target ERP at Pz (Train, 10 participants, policy A, no baseline
correction). Top: subject-level mean ± SE. Bottom: target − non-target difference with a subject
bootstrap 95% interval. The largest positive difference occurs at about 203 ms (1.49 µV).*

### 3.3 Epoch-rejection policies

After preprocessing, every flash epoch is either kept or rejected under one of three policies, fixed
in advance:

- **A (main design):** reject only basic hard faults. These are incomplete epochs, epochs in the
  filter startup or recovery period, non-finite values, and constant or all-zero raw channels.
- **B:** A plus a 150 µV peak-to-peak ceiling.
- **C:** A plus rejection of any epoch that overlaps a detected blink.

B and C are separate additions to A; C does not include B's ceiling. The blink detector's thresholds
were frozen before any decoding comparison. Two sensitivity variants keep every policy-A epoch but
limit the influence of frontal artifacts:

- **A8:** an 8-channel montage with Fz as the only frontal channel.
- **AT:** a per-channel tanh soft clip, which compresses extreme amplitudes instead of removing epochs.

## 4. Machine-learning approach

### 4.1 SWLDA (classical baseline)

- **Features.** For each channel, the mean of each of sixteen 50 ms windows over 0–800 ms, giving 256
  features (16 channels × 16 windows).
- **Model.** Stepwise ordinary least squares on the target label. A feature enters at p < 0.10 and is
  removed at p > 0.15, with at most 60 features. These are the settings used by Krusienski et al.
  [17], and they follow the standard P300 practice [3]. The selected features define a linear
  discriminant. The implementation is the project's own.
- **Probabilities.** Platt scaling [12] fitted on the training scores. It is used only for log-loss
  and never changes the ranking of flashes.
- **Fitting scope.** Feature scaling, feature selection and Platt calibration use only the model's
  own retained training epochs.

### 4.2 EEGNet-8,2 (deep model)

- **Architecture** [8]. The input is 16 channels × 205 samples in µV, standardized per channel with
  training-epoch statistics. The network has:
  - a temporal convolution (F1 = 8 filters, kernel 128 samples = 0.5 s);
  - a depthwise spatial convolution (D = 2 per filter, max-norm 1);
  - average pooling (4);
  - a separable convolution (F2 = 16, kernel 32);
  - average pooling (8);
  - a dense softmax layer (max-norm 0.25).

  It uses batch normalization, ELU activations and dropout 0.5. Kernel lengths were doubled from the
  original 128 Hz design to keep the same durations at 256 Hz. No hyperparameters were tuned. The
  network has 2,322 trainable parameters, against at most 60 weights for SWLDA. With history (36 + k
  characters, at least 4,536 collected flashes), the training flashes outnumber the parameters. With
  current data only at k = 3, there are just 378 collected flashes. That is the regime where dropout, max-norm
  constraints and the small architecture matter most.
- **Training.** Adam (learning rate 1e-3), batch size 64, class-weighted cross-entropy to handle the
  1 : 8 imbalance, deterministic algorithms and 5 random seeds per condition. Results are averaged over
  seeds within each participant.
- **Number of epochs.** Chosen without validation data: 3 inner folds, grouped by character, use early
  stopping on flash log-loss, and the final model trains for the median best epoch on all training
  characters. In the historical-amount design, each budget k instead uses a fixed epoch count E_k.
  E_k was set before training from the main run's inner-validation medians, which were 78–87 epochs.

### 4.3 From flash scores to characters

For each of the 36 characters, the evidence is the mean score of flashes in which the character was lit
minus the mean score of flashes in which it was not. The predicted character has the highest
evidence. Rejected flashes receive no score. If a character's decision data are incomplete, no output
is produced, and the character counts as an error.

### 4.4 Why these two models

SWLDA is the established, interpretable, data-efficient baseline used online in the source studies
[3–5]. EEGNet is a widely used compact deep model that can learn spatial and temporal filters jointly
from raw epochs [8]. Comparing them under identical data, splits and rejection masks isolates the
effect of the model class.

## 5. Experimental design

### 5.1 Splits within Train

- **Design V (epoch rejection).** For each participant and session, a model is trained on the first
  12 of the 18 Train characters and validated on the last 6. This gives 30 models and 180 validation
  characters per policy.
- **Budget and history designs.** SE003 Train characters 1–12 form the current-session calibration
  pool, and characters 13–18 are a fixed validation set. "History" means the participant's SE001 and
  SE002 Train data: 36 characters in 6 files. The budget k is the number of current calibration
  characters used, always the first k in time order.

### 5.2 Experiments

Table 1. Experiments, their factors and their status. "Primary" analyses had preregistered protocols
or were part of the main design; "exploratory" analyses are descriptive.

| # | Experiment | Factor(s) varied | Models | Status |
|---|---|---|---|---|
| E1 | Epoch rejection | Policy A / B / C (SWLDA) | 90 | Primary |
| E2 | Blink sensitivity | A vs A8 vs AT (SWLDA) | 60 | Secondary, protocol frozen |
| E3 | Calibration budget | Current only (k = 1–12) vs history + current (k = 0–12), SWLDA | 250 | Primary |
| E4 | EEGNet vs SWLDA, budget | Decoder × 7 cells (current only k = 3, 6, 12; history + current k = 0, 3, 6, 12) | 350 EEGNet | Primary, protocol frozen |
| E5 | Historical amount | H = 0–6 history files × k ∈ {0, 3, 6, 12}; SWLDA all 64 subsets, EEGNet 5 seeded subsets | 2,550 SWLDA, 1,350 EEGNet | Exploratory |
| E6 | Euclidean alignment | Session-wise EA on history + current (SWLDA) | — | Exploratory |
| E7 | Cross-subject pooling | Other nine participants' S1/S2 data + current (SWLDA) | — | Exploratory |
| E8 | AT robustness | E3–E5 repeated with AT, plus a same-device GPU control | — | Secondary, protocol frozen |
| E9 | Formal Test evaluation | Saved E1/E3/E4/E8 models scored on SE003 Static (primary) and Dyn (check) | 1,230 scored | Confirmatory, run once |
| E10 | Individual differences | Participant features vs history gain | — | Exploratory |
| E11 | Historical amount on Test | Saved E5 models scored on SE003 Static | 3,900 scored | Post hoc |

**Controls.** Every comparison is paired within participant, and only one factor changes at a time:
- E1 and E2 compare policies on the same models' training and validation characters, with policy A
  as the reference.
- E3 compares history + current against current only at the same budget k.
- E4 compares the two decoders on identical data, splits and rejection masks.
- E5–E7 compare against current only at the same k.

**Sample size.** The unit of inference is the participant (n = 10). This is enough to detect the
larger effects reported here, such as the history gain at k = 3 or the EEGNet advantage, but small
effects may go undetected. Intervals of that kind are reported as "including 0", not as evidence of
no effect.

### 5.3 Metrics and statistics

- **Primary metric:** flash ROC-AUC, computed per participant and then macro-averaged across the ten
  participants. AUC is threshold-free, robust to the 1 : 8 imbalance and less coarse than the 6
  validation characters per participant.
- **Secondary metrics:** character accuracy (§4.3) and class-weighted flash log-loss. Log-loss
  reflects both discrimination and calibration. Because EEGNet is trained with class weights and SWLDA's
  Platt scaling uses the natural prior, a lower log-loss does not by itself show better calibrated
  probabilities.
- **Uncertainty:** paired differences between conditions use a subject-level bootstrap with 10,000
  resamples and percentile 95% intervals [13]. Participants, not flashes, are the resampling unit.
- **Policy comparisons:** character accuracy is compared with an exact binomial test on discordant
  characters.
- **Multiplicity:** no correction for multiple comparisons. Grid cells share participants and
  validation characters, so they are not independent replications.

## 6. Validation and data-leakage strategy

Leakage control was treated as a design requirement, not an afterthought. The safeguards fall into
five groups.

**1. Held-out Test split, enforced in code.**
- All model fitting and model selection used Train data only.
- A data-policy module rejects any Test path in development code. A unit test fails if any script
  names a Test folder, and only the final evaluation script may open Test EDFs, behind an explicit
  confirmation flag.
- *Disclosure:* Test/Static had been inspected in an earlier experiment whose outputs were deleted, so
  the Static evaluation is not blind. Dyn EEG was never read before the formal run and serves as the
  blind check.

**2. Chronological, character-level splits.**
- Validation characters always come after the training characters in time, as they would in use.
- Flashes are never split at random. All flashes of a character stay on one side of every split,
  including EEGNet's inner folds, because flashes within a character overlap in time and share the
  same target.

**3. Every fitted quantity comes from training data only.** This includes:
- SWLDA scaling, feature selection and Platt calibration;
- EEGNet standardization;
- AT soft-clip parameters;
- the EA reference covariance. For the current session, it comes only from the k calibration
  characters, never from the validation flashes.

Preprocessing is causal, so no epoch uses future samples.

**4. No tuning on the validation set.**
- EEGNet hyperparameters were fixed from the original paper. Its epoch count comes from inner folds,
  and the fixed E_k of E5 comes from those inner folds too.
- SWLDA thresholds and blink-detector thresholds were fixed in advance.
- The validation set is reused across comparisons but never selects a model or a checkpoint.
- *Disclosure:* two manually blink-annotated files later became SWLDA validation files (12 of 180
  characters). The annotations marked blinks, not targets, and did not change the detector thresholds.

**5. Preregistration and a single Test run.**
- Protocols for EEGNet, AT, blink sensitivity and the Test evaluation were committed before their
  runs.
- The Test plan, code and model manifest were frozen before any Test EEG was read. All 1,230 saved
  models were rebuilt and reproduced their stored validation scores (maximum difference 1.1e-16).
- The Test files match PhysioNet's published SHA-256 hashes. Test was scored once, without fitting
  anything.
- A replication rule was declared in advance. A comparison is judged only if its Train interval
  excludes 0.
  - It **replicates** if the Test effect has the same direction and its interval excludes 0.
  - It is **not confirmed** if the direction is the same but the interval includes 0.
  - It is **inconsistent** if the direction reverses.
- E11 was decided after the formal results were seen. Its plan was frozen before it ran, but it
  counts as a second use of Test and is reported as post hoc only.
- Every output directory records its configuration and input hashes, and outputs are never
  overwritten. Each run is logged with its date, script, output, commit and Test access in the
  experiment log.

**Remaining risk.** One validation set per participant serves many comparisons, and no multiplicity
correction is applied. The Test evaluation is the main protection against overfitting to these
choices.

## 7. Results

### 7.1 RQ1: epoch rejection (E1, E2)

Table 2. Character accuracy on 180 validation characters (SWLDA), validation flashes kept, and paired
exact binomial tests on discordant characters.

| | A | B | C |
|---|---|---|---|
| Correct characters | 142 (78.9%) | 138 (76.7%) | 124 (68.9%) |
| Characters with no output | 0 | 1 | 6 |
| Validation flashes kept (of 22,680) | 21,963 (96.8%) | 21,433 (94.5%) | 18,944 (83.5%) |

| Comparison | Accuracy difference | Discordant characters | p |
|---|---|---|---|
| B − A | −2.2 points | A only 5, B only 1 | 0.22 |
| C − A | −10.0 points | A only 21, C only 3 | 0.00028 |
| C − B | −7.8 points | B only 21, C only 7 | 0.013 |

![Figure 3](figures/character_accuracy_by_strategy.png)

*Figure 3. Character accuracy by rejection policy.*

- C is significantly below A and B; B versus A is not significant. C keeps only 83.5% of validation
  flashes, against 96.8% for A, so the accuracy loss follows the loss of evidence.
- Rule C also delays each decision by about 1.34 s while it waits for blink confirmation.
- C's loss comes almost entirely from F_05 and F_25, the two participants with the most blink overlap.
- **Sensitivity.** A8 reached 145/180 characters (80.6%) and AT 143/180 (79.4%), against 142/180 for
  A. Neither differs from A (p = 0.55 and 1.0), and F_05 stays at 18/18 under both. A's accuracy
  therefore does not appear to depend on large frontal artifacts. However, AT keeps timing information
  and A8 keeps Fz, so a residual blink contribution cannot be excluded.

![Figure 4](figures/blink_sensitivity_accuracy.png)

*Figure 4. Character accuracy for A, B, C and the A8 and AT sensitivity variants.*

### 7.2 RQ2: calibration budget and historical data (E3)

![Figure 5](figures/calibration_budget_auc.png)

*Figure 5. SWLDA macro validation flash AUC by current calibration budget k, with and without the
participant's two earlier sessions.*

Table 3. SWLDA macro validation flash AUC.

| Training data | AUC |
|---|---|
| History only (k = 0) | 0.809 |
| Current only, k = 3 | 0.749 |
| Current only, k = 12 | 0.820 |
| History + current, k = 3 | 0.823 |
| History + current, k = 12 | 0.832 |

- **History helps most when calibration is scarce.** The paired gains from history are:
  - +0.074 [+0.029, +0.108] at k = 3;
  - +0.028 [+0.001, +0.052] at k = 6;
  - +0.012 [−0.017, +0.041] at k = 12.
- **History plus 3 current characters matches 12 current characters alone** (0.823 vs 0.820). The
  difference is nine characters, about 4.7 minutes of stimulation. No equivalence test was specified,
  so this indicates potential savings rather than proven replacement.
- **Without history, small budgets give poor probabilities:** class-weighted log-loss is 2.47 at k = 1.

### 7.3 RQ3: EEGNet vs SWLDA (E4, E8)

![Figure 6](figures/eegnet_calibration_budget_auc.png)

*Figure 6. EEGNet-8,2 and SWLDA by calibration budget; identical data, splits and epochs.*

Table 4. Macro validation flash AUC with paired differences (subject bootstrap 95% CI), and character
accuracy on the 60 validation characters (EEGNet: mean of 5 seeds; descriptive).

| Scheme | k | SWLDA AUC | EEGNet AUC | EEGNet − SWLDA AUC | Char. acc. SWLDA | Char. acc. EEGNet |
|---|---|---|---|---|---|---|
| Current only | 3 | 0.749 | 0.801 | +0.052 [+0.027, +0.077] | 65.0% | 76.3% |
| Current only | 6 | 0.795 | 0.821 | +0.026 [+0.013, +0.042] | 70.0% | 76.7% |
| Current only | 12 | 0.820 | 0.846 | +0.026 [+0.016, +0.037] | 76.7% | 81.7% |
| History + current | 0 | 0.809 | 0.827 | +0.018 [+0.009, +0.027] | 76.7% | 81.3% |
| History + current | 3 | 0.823 | 0.839 | +0.016 [+0.007, +0.025] | 80.0% | 81.3% |
| History + current | 6 | 0.822 | 0.842 | +0.019 [+0.001, +0.036] | 80.0% | 83.3% |
| History + current | 12 | 0.832 | 0.857 | +0.026 [+0.015, +0.036] | 81.7% | 85.7% |

- **EEGNet is higher in all 7 cells, and every interval excludes 0.** The gain is largest with the
  least current data.
- **Character accuracy follows the same order.** EEGNet is higher in every cell, most at current-only
  k = 3 (76.3% vs 65.0%). With 6 characters per participant, these accuracies are coarse and are
  reported descriptively.
- **Within EEGNet, history + current minus current only is +0.038, +0.021 and +0.012** at k = 3, 6
  and 12. 8–9 of 10 participants are positive, but every interval includes 0.
- **F_07's history does not transfer.** Inner validation stops after 1–4 epochs, and AUC falls below
  current only.
- **Robustness to AT (E8).** All 7 budget cells and all 27 historical-amount cells keep EEGNet > SWLDA.
  The SWLDA history benefit holds at k = 3 and weakens at k = 6, where the interval includes 0 but the
  direction is unchanged. Per-cell AT − A effects (−0.003 to +0.004) are the same size as GPU − CPU
  device effects (−0.003 to +0.005). No cell reverses.

![Figure 7](figures/at_robustness_verdicts.png)

*Figure 7. Policy A versus AT for each comparison.*

### 7.4 RQ4: formal Test evaluation (E9)

![Figure 8](figures/test_evaluation_verdicts.png)

*Figure 8. Each predeclared comparison on Train validation (open grey), Test Static (blue diamonds,
primary, previously seen) and Test Dyn (orange triangles, blind check). Light cells had Train
intervals including 0 and were not judged.*

**Valid characters.** On Static, 119 of 120 characters were valid; one F_21 character had only 36
flashes and was excluded under the prespecified rule. On Dyn, all 120 were valid.

Table 5. Verdicts under the predeclared rule (26 comparisons per condition).

| Condition | Replicates | Not confirmed | Inconsistent | Not judged |
|---|---|---|---|---|
| Static (primary; previously seen) | 16 | 1 | 0 | 9 |
| Dyn (blind check) | 13 | 4 | 0 | 9 |

- **EEGNet − SWLDA.**
  - Under A on Static, 6 of 7 cells replicate. The exception is current-only k = 6: +0.018, with a
    lower bound of −0.001.
  - Under AT on Static, 7 of 7 replicate.
  - On Dyn, A and AT each replicate in 5 of 7 cells; the remaining cells stay positive.
- **History + current − current only.** All three judged cells replicate on both Static and Dyn:
  SWLDA under A at k = 3 and 6, and SWLDA under AT at k = 3. The 9 cells that were not judged are all
  positive on Test.
- **AT and device effects** stay within ±0.006 AUC.
- **Static AUC is 0.015–0.033 below validation for every model family.** The gaps between models are
  preserved.
- **Rejection policies on Static.**
  - Character accuracy: A 78.2%, B 74.8%, C 63.9%, A8 73.9%.
  - C − A (p = 1.5e-5) and C − B (p = 0.0023) replicate.
  - B − A and A8 − A were not significant on Train and were not judged.

![Figure 9](figures/test_evaluation_secondary.png)

*Figure 9. (a) Test Static minus Train-validation AUC per model family. (b) Character accuracy of the
rejection policies on Train validation and Test Static.*

### 7.5 Exploratory analyses (E5–E7, E10)

**Historical amount (E5).** Figures 10 and 11 show how AUC grows as history files are added.

![Figure 10](figures/history_amount_macro.png)

*Figure 10. SWLDA macro AUC by number of history files H (6 characters each), averaged over all
subsets, for k = 0, 3, 6 and 12.*

![Figure 11](figures/eegnet_history_amount_auc.png)

*Figure 11. EEGNet versus SWLDA on the same five subsets per H (top), and their paired difference with
a subject bootstrap 95% interval (bottom).*

- **SWLDA gains flatten after about 3 files (18 characters).** At k = 3, AUC rises from 0.749 (H = 0)
  to 0.814 (H = 3) and 0.823 (H = 6).
- **EEGNet is higher in all 27 cells** (+0.022 to +0.052). It keeps gaining from H = 3 to H = 6:
  H6 − H0 is +0.054 at k = 3, +0.027 at k = 6 and +0.012 at k = 12.
- **With six files and no current data, EEGNet reaches 0.840.** That lies between current-only k = 6
  (0.831) and k = 12 (0.856).
- **The epoch rule matters, post hoc.** Fixed E_k beat inner validation by +0.010 to +0.017 AUC in six
  of seven cells. The gap comes mostly from inner folds that stopped very early, mostly for F_07.
  Because this was found after the run, no rule was changed.

**Euclidean alignment (E6).** Session-wise EA changed history + current by +0.001, +0.005 and +0.007
AUC at k = 3, 6 and 12. All intervals include 0, and only 5–6 of 10 participants were positive. F_07,
the participant with the largest session drift, gained 0.04–0.07.

**Cross-subject pooling (E7).** Adding the other nine participants' S1/S2 data, unweighted, to a
participant's current calibration lowered AUC compared with current only.

Table 6. Change in AUC from cross-subject pooling.

| k | Change in AUC | 95% interval |
|---|---|---|
| 3 | −0.042 | [−0.074, −0.005] |
| 6 | −0.080 | [−0.121, −0.036] |
| 12 | −0.092 | [−0.130, −0.044] |

**Individual differences (E10).** At k = 3, 9 of 10 participants gain from history (SWLDA). Gains range
from −0.091 (F_07) to +0.127 (F_03).

- **Fluctuation gap.** We defined a within-class EEG fluctuation measure: the root mean flash variance
  within each class, over 16 channels, 100–600 ms and characters. The gap is current fluctuation minus
  historical fluctuation. Its Spearman correlation with history gain is +0.709 at k = 3, +0.382 at
  k = 6 and +0.491 at k = 12.
- **Robustness.** Leaving out one validation character at a time keeps ρ between +0.600 and +0.806.
  The partial correlation, adjusted for current-only AUC, is +0.750.
- **Prediction.** In leave-one-subject-out fits that already know current-only AUC, adding the gap
  lowers the mean absolute error of the predicted gain from 0.0614 to 0.0487 at k = 3. It increases
  the error at k = 6 and 12.
- **ERP measures.** ERP waveform similarity between sessions is only weakly associated with gain
  (ρ = −0.115). The historical-minus-current ERP separability is moderately associated (ρ ≈ +0.60).
- **Interpretation.** These features were explored in the same ten participants. The gap is a
  candidate marker, not a validated rule.

![Figure 12](figures/individual_differences_auc_gain.png)

*Figure 12. Per-participant history gain and its relation to the current-minus-historical fluctuation
gap.*

### 7.6 Post hoc: historical amount on Test (E11)

After the formal results were seen, the saved E5 models were scored on the saved SE003 Static epochs
under policy A. No Test EDF was reopened, and nothing was fitted on Test. All 3,900 models first
reproduced their saved validation scores exactly. Forty anchor models also reproduced the formal Test
scores exactly.

- **The curves show the same pattern as on Train:**
  - History gains are large at k = 3: SWLDA rises from 0.726 to 0.802 and EEGNet from 0.767 to 0.822.
  - Gains are smaller at k = 6 and near zero at k = 12.
- **EEGNet is above matched-subset SWLDA in all 27 cells.**
- These results are descriptive, a second use of Test. They do not add to the replication counts.

![Figure 13](figures/test_history_amount_auc.png)

*Figure 13. Historical-amount curves on Test Static (post hoc, second use of Test), in the same layout as
Figure 11.*

## 8. Discussion

### 8.1 Interpretation

**Epoch rejection (RQ1).** Rejecting blink-overlap epochs cost about 10 percentage points of
character accuracy, and the loss replicated on Test. In a P300 speller, every flash carries evidence
about the target. With 126 flashes per character and a classifier that averages over flashes, the
noise added by a moderately contaminated epoch appears to cost less than the information lost by
discarding it. Participants who blink often (F_05, F_25) are exactly those whose characters lose the
most flashes under rule C. Rule C also adds about 1.3 s of latency per decision. The A8 and AT
results argue against the alternative explanation that policy A works only because the decoder
exploits blink artifacts, but they cannot rule it out completely. For this pipeline, the evidence
supports rejecting only hard faults. It does not support a general rule against all artifact
handling.

**Historical data (RQ2).** Same-subject history acts like a prior that current data refine. When
current data are scarce (k = 3), history dominates and adds +0.074 AUC. With 12 current characters,
the current session already provides enough data, and history adds little. Session-to-session
nonstationarity is real [9], but within a participant it is small enough that earlier sessions
transfer well. The exception is F_07, whose drift is largest, and that is also the participant EA
helped most. In contrast, pooling other participants' data without adaptation hurt at every budget.
This is consistent with the large between-subject variability that motivated adaptive and aligned
transfer methods [9–11]. Lu et al. obtained good cross-subject performance only after online
adaptation [10]. EA [11] gave little average benefit here. A plausible reason is that within-subject
drift is modest for most participants, and window-mean features already average out much of the
covariance change.

**EEGNet vs SWLDA (RQ3).** Lotte et al. found that deep learning had not yet convincingly beaten
classical BCI methods [7]. Here, the compact EEGNet [8] outperformed a carefully implemented SWLDA in
every cell, by the most at the smallest budget. This matters because SWLDA was the most effective
classical method in Krusienski et al.'s comparison [3] and was used online in the source studies
[4, 5]. EEGNet's advantage also persisted under AT and on held-out Test data. Two caveats limit the
claim. First, AUC measures flash ranking, not online spelling performance. Second, the advantage came
with fixed hyperparameters and an epoch rule that sometimes stopped too early. A tuned EEGNet could do
better, and a regularized SWLDA variant might close part of the gap.

**Generalization and individuals (RQ4).** The Test AUC drop of 0.015–0.033 is expected. Test files
come from the online phase with feedback, recorded after the calibration characters, and the
validation set was reused across many comparisons. That the model gaps survived this shift is
reassuring. Agreement on the blind Dyn condition, where stopping is dynamic [5], adds evidence that
the conclusions are not specific to the static condition. Individual results vary, however. F_06 and
F_23 remain weak with both decoders, and F_07 loses from history. The fluctuation gap is a candidate
marker for deciding whose history to trust, but it was discovered and checked in the same ten
participants.

**Comparison with published performance.** Townsend et al. reported 92% online accuracy with the
checkerboard paradigm and SWLDA [4]. Our SWLDA reaches 78.9% offline (Table 2) and 78.2% on Test
Static. The numbers are not directly comparable, for four reasons:
- we train on only 12 characters per session, against roughly 9–12 minutes of calibration in [4];
- each character is decoded from one fixed block of 126 flashes;
- our participants include target end users, whereas [4]'s main sample was 18 participants, with three
  people with advanced ALS tested separately;
- our pipeline was frozen without per-participant tuning.

Within those constraints, EEGNet with history reaches 81–86% on the validation characters (Table 4).
Mainsah et al. [5] showed that dynamic stopping can raise communication rate while keeping accuracy.
Combining it with history-based calibration is a natural next step.

### 8.2 Implications for personalized decoding

- **Reject as little as possible.** Use basic fault checks and keep moderately contaminated epochs.
  Evaluate any rejection rule by its effect on decoding, not by signal cleanliness alone.
- **Reuse a participant's own earlier sessions when calibration must be short.** Three new characters
  plus history performed like twelve without history, which would save about 4–5 minutes of
  stimulation per session. Do not pool other users' data naively.
- **Prefer EEGNet when calibration is short,** after checking character accuracy, latency and online
  behavior.
- **Check transfer per participant before relying on history,** for example by monitoring whether
  history lowers performance on the first new characters.

### 8.3 Limitations

- **Small sample.** Ten participants from one study, with 6 validation characters per participant
  per session, so character accuracy is coarse.
- **Not fully blind.** Test/Static had been inspected earlier, so the primary Test analysis is not
  blind. Dyn was blind but reported as AUC only. The post hoc Test curves are not confirmatory.
- **Multiplicity.** No correction for multiple comparisons. The historical-amount, EA, cross-subject
  and individual-differences analyses are exploratory.
- **Equivalence not tested.** A nonsignificant difference does not establish equivalence. The
  "3 + history ≈ 12" result is not a formal noninferiority test.
- **One EEGNet configuration.** One architecture with fixed hyperparameters. The epoch-rule
  comparison shows sensitivity to the stopping rule.
- **Offline only.** Online feedback, dynamic stopping and user experience were not evaluated.

### 8.4 Future work

1. Test "history + few current characters" online, together with dynamic stopping [5], and measure
   time to a usable speller.
2. Replace naive pooling with adaptive or aligned cross-subject transfer [9–11], and test whether
   this helps participants with weak or non-transferring history, such as F_07.
3. Validate the fluctuation-gap marker prospectively on other bigP3BCI studies or new participants.
4. Tune EEGNet with nested, character-grouped cross-validation, and compare it with Riemannian
   classifiers [7].

## 9. Conclusion

On bigP3BCI StudyF, a personalized P300 decoder works best with three ingredients:

- **minimal epoch rejection:** only basic fault checks;
- **the participant's own earlier sessions as training data:** three new characters plus history
  matched twelve characters without it;
- **EEGNet-8,2:** better flash ranking than SWLDA in every calibration cell.

These conclusions come from a leakage-controlled, Train-only development process. A single
preregistered Test evaluation confirmed the main comparisons. The remaining steps toward practical
use are online validation and per-participant checks of history transfer.

## References

[1] L. A. Farwell and E. Donchin, "Talking off the top of your head: toward a mental prosthesis
utilizing event-related brain potentials," *Electroencephalography and Clinical Neurophysiology*,
vol. 70, no. 6, pp. 510–523, 1988. doi:10.1016/0013-4694(88)90149-6

[2] E. W. Sellers and E. Donchin, "A P300-based brain–computer interface: initial tests by ALS
patients," *Clinical Neurophysiology*, vol. 117, no. 3, pp. 538–548, 2006.
doi:10.1016/j.clinph.2005.06.027

[3] D. J. Krusienski, E. W. Sellers, F. Cabestaing, S. Bayoudh, D. J. McFarland, T. M. Vaughan and
J. R. Wolpaw, "A comparison of classification techniques for the P300 Speller," *Journal of Neural
Engineering*, vol. 3, no. 4, pp. 299–305, 2006. doi:10.1088/1741-2560/3/4/007

[4] G. Townsend, B. K. LaPallo, C. B. Boulay, D. J. Krusienski, G. E. Frye, C. K. Hauser,
N. E. Schwartz, T. M. Vaughan, J. R. Wolpaw and E. W. Sellers, "A novel P300-based brain–computer
interface stimulus presentation paradigm: moving beyond rows and columns," *Clinical
Neurophysiology*, vol. 121, no. 7, pp. 1109–1120, 2010. doi:10.1016/j.clinph.2010.01.030

[5] B. O. Mainsah, L. M. Collins, K. A. Colwell, E. W. Sellers, D. B. Ryan, K. Caves and
C. S. Throckmorton, "Increasing BCI communication rates with dynamic stopping towards more practical
use: an ALS study," *Journal of Neural Engineering*, vol. 12, no. 1, 016013, 2015.
doi:10.1088/1741-2560/12/1/016013

[6] B. Mainsah, C. Fleeting, T. Balmat, E. Sellers and L. Collins, "bigP3BCI: An Open, Diverse and
Machine Learning Ready P300-based Brain-Computer Interface Dataset" (version 1.0.0), PhysioNet, 2025.
doi:10.13026/0byy-ry86

[7] F. Lotte, L. Bougrain, A. Cichocki, M. Clerc, M. Congedo, A. Rakotomamonjy and F. Yger, "A review
of classification algorithms for EEG-based brain–computer interfaces: a 10 year update," *Journal of
Neural Engineering*, vol. 15, no. 3, 031005, 2018. doi:10.1088/1741-2552/aab2f2

[8] V. J. Lawhern, A. J. Solon, N. R. Waytowich, S. M. Gordon, C. P. Hung and B. J. Lance, "EEGNet: a
compact convolutional neural network for EEG-based brain–computer interfaces," *Journal of Neural
Engineering*, vol. 15, no. 5, 056013, 2018. doi:10.1088/1741-2552/aace8c

[9] V. Jayaram, M. Alamgir, Y. Altun, B. Schölkopf and M. Grosse-Wentrup, "Transfer learning in
brain–computer interfaces," *IEEE Computational Intelligence Magazine*, vol. 11, no. 1, pp. 20–31,
2016. doi:10.1109/MCI.2015.2501545

[10] S. Lu, C. Guan and H. Zhang, "Unsupervised brain computer interface based on intersubject
information and online adaptation," *IEEE Transactions on Neural Systems and Rehabilitation
Engineering*, vol. 17, no. 2, pp. 135–145, 2009. doi:10.1109/TNSRE.2009.2015197

[11] H. He and D. Wu, "Transfer learning for brain–computer interfaces: a Euclidean space data
alignment approach," *IEEE Transactions on Biomedical Engineering*, vol. 67, no. 2, pp. 399–410, 2020.
doi:10.1109/TBME.2019.2913914

[12] J. C. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized
likelihood methods," in A. Smola, P. Bartlett, B. Schölkopf and D. Schuurmans (eds.), *Advances in
Large Margin Classifiers*. MIT Press, 2000.

[13] B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*, Monographs on Statistics and
Applied Probability 57. Chapman & Hall, 1993.

[14] G. Schalk, D. J. McFarland, T. Hinterberger, N. Birbaumer and J. R. Wolpaw, "BCI2000: a
general-purpose brain–computer interface (BCI) system," *IEEE Transactions on Biomedical
Engineering*, vol. 51, no. 6, pp. 1034–1043, 2004. doi:10.1109/TBME.2004.827072

[15] H. Cecotti and A. Gräser, "Convolutional neural networks for P300 detection with application to
brain–computer interfaces," *IEEE Transactions on Pattern Analysis and Machine Intelligence*,
vol. 33, no. 3, pp. 433–445, 2011. doi:10.1109/TPAMI.2010.125

[16] M. Jas, D. A. Engemann, Y. Bekhti, F. Raimondo and A. Gramfort, "Autoreject: automated artifact
rejection for MEG and EEG data," *NeuroImage*, vol. 159, pp. 417–429, 2017. doi:10.1016/j.neuroimage.2017.06.030

[17] D. J. Krusienski, E. W. Sellers, D. J. McFarland, T. M. Vaughan and J. R. Wolpaw, "Toward enhanced
P300 speller performance," *Journal of Neuroscience Methods*, vol. 167, no. 1, pp. 15–21, 2008.
doi:10.1016/j.jneumeth.2007.07.017

## Appendix A. Reproducibility and supporting documents

- **Code and environments.** All code is in this repository. Environments: `bigp3bci` (CPU) and
  `bigp3bci-gpu` (CUDA PyTorch, used for the GPU EEGNet runs and Test inference). The README's
  Reproduction section lists the command for each analysis.
- **Run records.** [`experiment_log.md`](experiment_log.md) lists every run with its date, entry
  script, output directory, commit and Test access. `outputs/` and `data/` are excluded from git.
- **Frozen protocols.**
  - EEGNet: [`eegnet_protocol.md`](eegnet_protocol.md), frozen before the first training run.
  - AT robustness: [`at_robustness_protocol.md`](at_robustness_protocol.md).
  - Blink sensitivity: [`blink_sensitivity_protocol.md`](blink_sensitivity_protocol.md) and
    [`blink_detector_freeze.md`](blink_detector_freeze.md).
  - Historical amount: [`history_amount_exploratory_protocol.md`](history_amount_exploratory_protocol.md).
  - Euclidean alignment: [`ea_sensitivity_protocol.md`](ea_sensitivity_protocol.md).
  - Cross-subject pooling: [`cross_subject_swlda_protocol.md`](cross_subject_swlda_protocol.md).
  - Formal Test evaluation: [`test_evaluation_plan.md`](test_evaluation_plan.md); results in
    [`test_evaluation_results.md`](test_evaluation_results.md).
  - Post hoc Test analysis: [`test_history_amount_plan.md`](test_history_amount_plan.md); results in
    [`test_history_amount_results.md`](test_history_amount_results.md).
- **Additional results.** [`individual_differences_report.md`](individual_differences_report.md) and
  [`cross_subject_swlda_pr.md`](cross_subject_swlda_pr.md).
- **Notebooks.** The analyses map to the notebooks as follows:

  | Notebooks | Content | Experiments |
  |---|---|---|
  | 01–02 | Data inventory and preprocessing | — |
  | 05–06 | Epoch policies | E1 |
  | 07 | Calibration budget | E3 |
  | 08 | Historical amount | E5 |
  | 09 | Euclidean alignment | E6 |
  | 10 | EEGNet | E4, E5 |
  | 11 | AT robustness | E8 |
  | 12 | Test evaluation | E9 |
