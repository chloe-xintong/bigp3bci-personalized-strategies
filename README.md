# Toward Personalized P300 BCI Decoding

Development pipeline for the bigP3BCI dataset (StudyF, checkerboard-paradigm P300 speller): causal
preprocessing, epoch-level quality control, blink-candidate detection, and a project-owned SWLDA
classifier. The analyses ask how epoch rejection, current-session calibration data and historical
sessions affect decoding, as groundwork for personalized models, and compare SWLDA with EEGNet-8,2
under a frozen protocol.

For an overview of all analyses and findings, see the [project report](docs/project_report.md).

Model fitting uses Train data only. The formal Test evaluation ran once under a frozen plan:
Static had been seen in an earlier experiment, while Dyn was unseen before the formal run. A later
history-amount analysis reused saved Static epochs after the formal results were seen; it is post hoc,
a second use of Test ([formal results](docs/test_evaluation_results.md),
[post hoc results](docs/test_history_amount_results.md); see [Test-set policy](#test-set-policy)).

![Character accuracy by rejection strategy](docs/figures/character_accuracy_by_strategy.png)

*SWLDA on all StudyF Train data: 10 subjects × 3 Sessions, chronological 2/3 → 1/3 split of complete
characters within each Session. A = basic faults only, B = + 150 µV PTP ceiling, C = + blink overlap.
Validation accuracy: A 78.9%, B 76.7%, C 68.9% (180 characters).*

## Results at a glance

| Analysis | Notebook | Main finding (validation flash ROC-AUC unless stated) |
|---|---|---|
| Epoch rejection A/B/C, all StudyF (v3) | [06](notebooks/06_swlda_comparison.ipynb) | Character accuracy A 78.9%, B 76.7%, C 68.9%; C is below A and B, while B versus A is not significant |
| Calibration budget | [07](notebooks/07_swlda_calibration_budget.ipynb) | History S1+S2 alone (k=0) 0.809; current only rises from 0.749 (k=3) to 0.820 (k=12); history + current 0.823 at k=3 and 0.832 at k=12 |
| Historical data amount | [08](notebooks/08_history_amount_exploratory.ipynb) | Gains from history are largest at small k and flatten after about 18 historical characters (exploratory) |
| Euclidean alignment | [09](notebooks/09_ea_sensitivity.ipynb) | Macro B−A +0.001 / +0.005 / +0.007 at k=3/6/12, all intervals include 0; F_07 +0.04 to +0.07 (exploratory) |
| Blink sensitivity | — | Character accuracy A 78.9%, A8 (8 channels) 80.6%, AT (tanh soft clip) 79.4%; F_05 stays at 18/18; these checks reduce concern about large frontal artifacts but do not exclude blink contributions (see [protocol](docs/blink_sensitivity_protocol.md)) |
| EEGNet calibration budget | [10](notebooks/10_eegnet.ipynb) | EEGNet above SWLDA at every budget: +0.052 at current-only k=3 (0.801 vs 0.749), +0.026 at history + current k=12 (0.857 vs 0.832); all subject-bootstrap intervals exclude 0 (see [protocol](docs/eegnet_protocol.md)) |
| EEGNet historical data amount | [10](notebooks/10_eegnet.ipynb) | EEGNet above SWLDA on the same subsets in all 27 H × k cells (+0.022 to +0.052); six history files add +0.054 at k=3 and +0.012 at k=12; EEGNet keeps gaining beyond three files at k ≤ 6 (exploratory) |
| AT robustness (secondary) | [11](notebooks/11_at_robustness.ipynb) | With tanh soft clipping, EEGNet stays above SWLDA in all 7 budget and 27 history cells; history + current − current only holds for SWLDA at k=3 and weakens at k=6 (interval includes 0); AT moves cell AUCs by at most 0.005 (see [results](docs/at_robustness_results.md)) |
| Formal Test evaluation (SE003, one formal run) | [12](notebooks/12_test_evaluation.ipynb) | On previously seen Static, EEGNet > SWLDA replicates in 6/7 primary A cells and 7/7 secondary AT cells; blind Dyn gives 5/7 for each, none reversed. Three eligible SWLDA history comparisons replicate on both conditions; C below A and B replicates on Static ([results](docs/test_evaluation_results.md)) |
| Individual differences (exploratory) | [summary](notebooks/individual_differences/09_individual_differences_updated_summary.ipynb) | At k=3, 9/10 subjects gain with SWLDA; the within-class fluctuation gap correlates with gain (Spearman ρ=+0.709). Candidate marker in the same cohort, not a validated prediction rule ([report](docs/individual_differences_report.md)) |
| Test historical data amount (post hoc, second use of Test) | — | Saved SE003 Static epochs scored by 3,900 Train models; the committed figure shows larger history gains at small k and EEGNet above matched-subset SWLDA in all 27 cells. Descriptive only ([results](docs/test_history_amount_results.md)) |

## Repository layout

```
configs/    frozen JSON configurations, one per experiment
src/        reusable modules (data policy, preprocessing, QC, blink detection, SWLDA, analyses, figures)
scripts/    run_*  -> run an experiment and write outputs/<name>/
            build_*_notebook.py -> regenerate the matching report notebook
            plot_* / audit_* -> redraw figures / independently check saved results
notebooks/  notebooks 01–12, individual_differences/ analyses and appendix A1
learning/   MNE tutorial notebook (not part of the analysis)
tests/      unittest suite
docs/       protocols, experiment log, detector freeze note, figures shown here
data/       (not tracked) raw EDFs
outputs/    (not tracked) generated results; recreate with scripts/
```

## Setup

```bash
conda create -n bigp3bci python=3.12
conda activate bigp3bci
pip install -r requirements.txt
python -m ipykernel install --user --name bigp3bci   # kernel used by the notebooks
```

Download the bigP3BCI dataset from PhysioNet (https://physionet.org/content/bigp3bci/) so that the
StudyF EDFs sit at `data/raw/bigP3BCI-data/StudyF/<subject>/SE00x/Train/<run>/*.edf`. In restricted
Windows environments, set `$env:_MNE_FAKE_HOME_DIR=$PWD.Path` before running scripts.

Notebooks 01 and 04 are committed without outputs. Register the output filter once per clone
(`.gitattributes` applies it to those two files only):

```bash
git config filter.nbstripout.clean "python -m nbstripout"
git config filter.nbstripout.smudge cat
git config filter.nbstripout.required true
```

The AT robustness EEGNet runs used a second environment, `bigp3bci-gpu`, with the same packages and
PyTorch 2.15.0+cu132 (NVIDIA RTX 4070); everything else runs on CPU in `bigp3bci`.

Run the tests:

```bash
python -m unittest discover -s tests -v
```

## Test-set policy

Development runners require Train EDFs (`<subject>/<session>/Train/CBCol/*.edf`) and verify cached
provenance with `src/bigp3bci_data_policy.py`. The tests check Test-split references and permitted
reader entry points. The access history in [`docs/experiment_log.md`](docs/experiment_log.md) is:

1. Raw inventory (notebook 01) read Test headers and state channels, not EEG. An early Static experiment
   also read Test/Static EEG and its results were seen; its outputs were deleted. Static therefore
   cannot be described as an unseen holdout throughout development. The history-amount, EA and
   cross-subject analyses are exploratory.
2. The formal evaluation followed [`docs/test_evaluation_plan.md`](docs/test_evaluation_plan.md),
   frozen at `f370b56` before EEG was read for that evaluation. It ran once on 2026-12-10, using SE003
   Static (primary condition, previously seen) and Dyn (blind before this run). Only
   `scripts/run_test_evaluation.py` may list and open these Test EDFs, with `--confirm-test-read`.
   Results are in [`docs/test_evaluation_results.md`](docs/test_evaluation_results.md).
3. On 2026-12-11, `scripts/run_test_history_amount.py` used saved SE003 Static epochs with the same
   confirmation flag and verified provenance. It opens no Test EDF and fits nothing on Test, but this
   still counts as Test reuse. It was decided after the formal results were seen and is labelled
   **post hoc, second use of Test** relative to the formal run; the earlier Static exposure remains
   part of the history. Its [plan](docs/test_history_amount_plan.md) and
   [results](docs/test_history_amount_results.md) are separate from the formal verdicts.

The current Test analyses use SE003 only and do not use DynBigram. The individual-differences analysis
uses Train data only. Document corrections dated 2026-12-11 clarify this history and C = A + blink
overlap (no 150 µV ceiling); they do not change frozen run code or comparison rules.

## Notebooks

| Notebook | Topic | Script / config |
|---|---|---|
| [01](notebooks/01_data_inventory.ipynb) | Data inventory and raw inspection, EDF inspection, artifact QC (no outputs) | interactive |
| [02](notebooks/02_preprocessing.ipynb) | Duke/ETSU filter examples; preprocessing and candidate detection (expanded pilot, causal pilot) | `plot_filter_site_examples.py`, `build_expanded_pilot_notebook.py`, `build_causal_pilot_notebook.py` |
| [03](notebooks/03_blink_review.ipynb) | Blink detection summary, candidate review, false positives, threshold validation | each builder updates its own chapter |
| [04](notebooks/04_blink_boundaries_secondary.ipynb) | Blink main-wave / recovery localization and bounded-prominence confirmation (no outputs) | `refine_blink_boundaries.py`, `run_bounded_prominence_secondary.py` |
| [05](notebooks/05_epoch_policy_comparison.ipynb) | Three epoch policies A/B/C | `compare_epoch_policies.py`, `configs/three_policy_comparison.json` |
| [06](notebooks/06_swlda_comparison.ipynb) | SWLDA main result (all StudyF, v3); v2 and v1 in the appendix | `build_three_session_experiment_notebook.py --all-studyf` |
| [07](notebooks/07_swlda_calibration_budget.ipynb) | SWLDA calibration budget, last-six SE003 Train validation | `run_swlda_calibration_budget.py`, `configs/swlda_calibration_budget.json` |
| [08](notebooks/08_history_amount_exploratory.ipynb) | Historical-file amount H × current budget k (exploratory) | `run_history_amount_exploratory.py`, `configs/history_amount_exploratory.json` |
| [09](notebooks/09_ea_sensitivity.ipynb) | Session-wise Euclidean alignment sensitivity (exploratory) | `run_ea_sensitivity.py`, `configs/ea_sensitivity.json` |
| [10](notebooks/10_eegnet.ipynb) | EEGNet calibration budget; EEGNet historical data amount (exploratory); fixed epochs vs inner validation | `build_eegnet_notebook.py`; runs: `run_eegnet_calibration_budget.py`, `run_eegnet_history_amount.py`, [`docs/eegnet_protocol.md`](docs/eegnet_protocol.md) |
| [11](notebooks/11_at_robustness.ipynb) | AT (tanh soft clip) robustness, secondary | `build_at_robustness_notebook.py`; summary: `summarize_at_robustness.py`, [`docs/at_robustness_protocol.md`](docs/at_robustness_protocol.md) |
| [12](notebooks/12_test_evaluation.ipynb) | Formal Test evaluation (SE003, one formal run) | `build_test_evaluation_notebook.py`; run: `run_test_evaluation.py`, [`docs/test_evaluation_plan.md`](docs/test_evaluation_plan.md) |
| [individual differences](notebooks/individual_differences/09_individual_differences_updated_summary.ipynb) | Exploratory history-benefit associations and sensitivity checks | [report and notebook links](docs/individual_differences_report.md) |
| [A1](notebooks/A1_continuous_eeg_manual_qc.ipynb) | Appendix: continuous EEG manual QC record | interactive (Qt) |

Notebooks 01–04 and 06 combine related reports: the main result comes first and earlier experiments
follow as appendix chapters. Each `build_*_notebook.py` rebuilds only its own chapter (unexecuted) and
keeps the others. To run one chapter, restart the kernel and start from that chapter's initialization
cell. `python scripts/notebook_reports.py` merges any report files that are not yet consolidated.

## Reproduction

Run from the repository root with the `bigp3bci` environment. Each run writes to its own directory under
`outputs/` and records configuration and input hashes; use a new `--output` directory to rerun an
experiment whose results should be kept.

```bash
# Preprocessing and blink detection
python scripts/run_causal_pilot.py                      # notebook 02
python scripts/run_expanded_pilot.py                    # notebook 02
python scripts/plot_filter_site_examples.py             # notebook 02 filter figure
python scripts/compare_epoch_policies.py                # notebook 05
python scripts/refine_blink_boundaries.py               # notebook 04
python scripts/run_bounded_prominence_secondary.py      # notebook 04
python scripts/measure_local_plateau_excursions.py

# SWLDA main result (v3)
python scripts/run_all_studyf_preprocessing.py
python scripts/run_swlda_rejection_experiment.py --config configs/swlda_all_studyf.json --output outputs/swlda_all_studyf_v3
python scripts/audit_swlda_saved_experiment.py outputs/swlda_all_studyf_v3
python scripts/plot_swlda_all_studyf_accuracy.py
python scripts/build_three_session_experiment_notebook.py --all-studyf   # notebook 06

# Blink sensitivity (A/B/C must reproduce v3; adds A8 and AT)
python scripts/run_swlda_rejection_experiment.py --config configs/swlda_all_studyf_blink_sensitivity.json --output outputs/swlda_all_studyf_blink_sensitivity_v1
python scripts/audit_swlda_saved_experiment.py outputs/swlda_all_studyf_blink_sensitivity_v1 --reference outputs/swlda_all_studyf_v3
python scripts/plot_swlda_all_studyf_accuracy.py --output outputs/swlda_all_studyf_blink_sensitivity_v1

# Calibration budget and exploratory analyses
python scripts/run_swlda_calibration_budget.py          # notebook 07 (includes weighted log-loss)
python scripts/add_weighted_logloss.py                  # only for runs saved before log-loss was added
python scripts/plot_swlda_calibration_budget.py
python scripts/check_session_drift.py
python scripts/run_history_amount_exploratory.py        # notebook 08
python scripts/audit_history_amount_exploratory.py
python scripts/plot_history_amount.py
python scripts/run_ea_sensitivity.py                    # notebook 09
python scripts/plot_ea_sensitivity.py
python scripts/summarize_blink_label_association.py

# EEGNet calibration budget (CPU, one thread per process; about 140 CPU-hours)
python scripts/run_eegnet_calibration_budget.py --subjects F_03     # one process per subject, same --output
python scripts/run_eegnet_calibration_budget.py --subjects F_05 --seeds 0 --output outputs/<smoke-name>   # quick check
python scripts/plot_eegnet_calibration_budget.py

# EEGNet historical data amount (fixed E_k from the main run; about 195 CPU-hours)
python scripts/run_eegnet_history_amount.py --subjects F_03 --seeds 0   # one process per (subject, seed), same --output
python scripts/run_eegnet_history_amount.py                             # after all jobs exist: writes the summary
python scripts/plot_eegnet_history_amount.py

# AT robustness (docs/at_robustness_protocol.md); EEGNet runs in the bigp3bci-gpu environment
python scripts/run_swlda_calibration_budget.py --config configs/at_swlda_calibration_budget.json --output outputs/at_swlda_calibration_budget_v1
python scripts/run_history_amount_exploratory.py --config configs/at_swlda_history_amount.json --output outputs/at_swlda_history_amount_v1
python scripts/run_eegnet_calibration_budget.py --config configs/eegnet_calibration_budget_a_gpu.json --output outputs/eegnet_calibration_budget_a_gpu_v1 --subjects F_03 F_05 F_06 F_07 F_08   # second process: the other five subjects
python scripts/run_eegnet_calibration_budget.py --config configs/eegnet_calibration_budget_at_gpu.json --output outputs/eegnet_calibration_budget_at_gpu_v1 --subjects F_03 F_05 F_06 F_07 F_08
python scripts/run_eegnet_history_amount.py --config configs/eegnet_history_amount_a_gpu.json --main-config configs/eegnet_calibration_budget_a_gpu.json --output outputs/eegnet_history_amount_a_gpu_v1 --subjects F_03 F_05 F_06 F_07 F_08
python scripts/run_eegnet_history_amount.py --config configs/eegnet_history_amount_at_gpu.json --main-config configs/eegnet_calibration_budget_at_gpu.json --output outputs/eegnet_history_amount_at_gpu_v1 --subjects F_03 F_05 F_06 F_07 F_08
python scripts/summarize_at_robustness.py               # paired comparisons C1–C5 and verdicts
python scripts/plot_at_robustness.py                    # figures from the summary CSVs
```

Rebuild a report with its `build_*_notebook.py` script, then execute it with the `bigp3bci` kernel.
`run_all_studyf_preprocessing.py` reuses cached per-EDF results and can be restarted after an
interruption.

## Experiments

### Continuous EEG filter examples by site (notebook 02)

![Continuous EEG and power spectra before and after filtering](docs/figures/filter_by_site.png)

The figure uses the alphabetically first Train EDF in the preprocessing manifest for each site: Duke
F_05_SE001_CBCol_Train02 and ETSU F_03_SE001_CBCol_Train01. Each row shows all 16 channels at
30–40 s before and after the causal 60 Hz notch and 0.5–30 Hz bandpass, with identical waveform scales
within a site. Welch spectra use the full recording after the 10 s startup period, averaging channels
in linear power before conversion to dB. The stored signals already include each site's acquisition
filters. `plot_filter_site_examples.py` writes `outputs/filter_site_examples/` (figure, PSD tables,
provenance) and updates the figure in notebook 02.

### Causal preprocessing (notebook 02)

Configuration `configs/causal_pilot.json`, implementation `src/bigp3bci_preprocessing.py`.

- **Filtering:** 16 EEG channels; 60 Hz notch (Q=30) and Butterworth 0.5–30 Hz bandpass (order 4,
  band-pass order 8) as causal SOS filters. Each EDF starts from the steady state of its first sample
  and keeps filter state across 1 s blocks; state is not carried across EDFs. The first 10 s of each
  EDF are a startup period and their epochs are invalid. Event channels are not filtered and events are
  not moved.
- **Epochs:** `[onset, onset + ceil(0.8·fs))`, 205 samples at 256 Hz, baseline=None. StimulusType 0 is
  non-target and 1 is target; a character ends at the SelectedTarget rising edge.
- **Continuous QC:** fixed-threshold 2 s windows with 1 s steps, checking non-finite, zero, constant,
  low PTP/STD, large amplitude and large swings. A channel with at least 10 s of history and 20%
  abnormal windows is a persistent candidate: its epochs get `epoch_qc_status=pending_channel_policy`
  and the file `classification_eligible=false`, so downstream code checks both `valid_epoch` and
  `classification_eligible`. Channels are never dropped or interpolated.
- **PTP candidates:** (0.5, 150), (0.5, 250) and (0.2, 350) µV after filtering, fixed in advance.
- **Outputs:** per EDF under `outputs/causal_pilot/<edf_stem>/`: continuous EEG, all epochs, event
  metadata and QC, per-channel PTP, window metrics, channel candidates, threshold comparisons, valid
  flashes per character, and `report.html` with PSDs, waveforms, filter response and ERPs.

Pilot (2026-11-24): F_05_SE001_CBCol_Train02 and F_03_SE001_CBCol_Train01, 756 flashes and 6 characters
each; 734 kept (97.09%), all 22 exclusions in the startup period; no persistent channel candidates.

### SWLDA epoch rejection: v1, v2 and v3 (notebook 06)

Policies: A = basic hard-fault and technical checks; B = A + 150 µV PTP ceiling; C = A + overlap with
an `old_candidate_overlap_v1` blink candidate. SWLDA is a project-owned forward/backward stepwise OLS
implementation (enter p<0.10, remove p>0.15, at most 60 features) on 256 fixed window-mean features;
scaling and feature selection use each policy's retained training epochs. Rejected flashes get no
score; character evidence is the mean score when lit minus the mean score when unlit.

| Version | Data | Config / output | Validation accuracy A / B / C |
|---|---|---|---|
| v1 | 12 Train EDFs, 6 subjects, 11 subject/session models | `swlda_rejection_experiment.json` → `outputs/swlda_rejection_experiment_v1` | 75.0% / 70.8% / 50.0% (24 characters) |
| v2 | 54 Train EDFs, 6 subjects × 3 Sessions | `swlda_three_sessions.json` → `outputs/swlda_three_sessions_v2` | see notebook 06 appendix |
| v3 | 90 Train EDFs, all 10 StudyF subjects × 3 Sessions | `swlda_all_studyf.json` → `outputs/swlda_all_studyf_v3` | 78.9% / 76.7% / 68.9% (180 characters) |

Each subject/Session is a model group with a chronological 2/3 calibration split of complete
characters. In v1, policy C waits an additional 1.34 s after character completion to confirm blink
candidates, and four of its characters have no output (counted as errors). v2 runs with
`run_full_three_session_preprocessing.py` and `build_three_session_experiment_notebook.py` without the
`--all-studyf` flag; v1 is built with `build_swlda_experiment_notebook.py`.

### Blink sensitivity

Policy C's drop from A (78.9% → 68.9%) comes almost entirely from F_05 and F_25, the two subjects with the
most blink-candidate overlap. Following the [protocol](docs/blink_sensitivity_protocol.md), the v3 run is
repeated with two extra conditions that keep every policy-A epoch and change one thing each:
**A8** uses only Fz, Cz, P3, Pz, P4, PO7, PO8 and Oz (Fz is the only frontal channel), and **AT** applies
per-channel `m + c·tanh((x − m)/c)` to the filtered epoch samples before window means, with m the median
and c = 3 × 1.4826 × MAD estimated from that model's retained training epochs only. A/B/C must match v3
exactly (checked by the audit's `--reference`). Implementation: `src/bigp3bci_feature_variants.py`;
the runner builds variants from the optional `variants` config key and leaves v3 configs unchanged.

![Character accuracy for A, B, C, A8 and AT](docs/figures/blink_sensitivity_accuracy.png)

*Validation character accuracy for the three v3 policies plus A8 (8 channels) and AT (tanh soft clip),
overall (left) and per subject (right, 18 characters each).*

Results (2026-12-07, `outputs/swlda_all_studyf_blink_sensitivity_v1`): the audit reproduced all 90 v3
A/B/C models and their character predictions exactly. Correct characters out of 180:

| | A | B | C | A8 | AT |
|---|---|---|---|---|---|
| All subjects | 142 (78.9%) | 138 (76.7%) | 124 (68.9%) | 145 (80.6%) | 143 (79.4%) |
| No output | 0 | 1 | 6 | 0 | 0 |
| F_05 (of 18) | 18 | 16 | 6 | 18 | 18 |
| F_25 (of 18) | 17 | 16 | 11 | 15 | 17 |
| Macro validation flash AUC | 0.820 | 0.814 | 0.793 | 0.813 | 0.817 |

Paired with A: A8 is correct on 7 characters that A misses and misses 4 that A gets (exact binomial
p = 0.55); for AT the counts are 3 and 2 (p = 1.0). Both conditions stay close to A, and F_05 keeps
18/18 in both. These checks reduce concern about dependence on large frontal artifacts, and A remains
the main design. They do not establish equivalence or identify the physiological source of the scores;
the original protocol's stronger attribution is qualified in its dated reporting note. F_25 loses two characters with A8, both in SE001 (6 → 4); with 18 validation
characters per subject one character is 5.6 points, so this is descriptive only. Limits from the
protocol: AT reduces amplitude but not timing, and A8 still includes Fz.

### Calibration budget (notebook 07)

![Calibration-budget curves](docs/figures/calibration_budget_auc.png)

*Macro-mean validation flash ROC-AUC over 10 subjects against k current-session calibration
characters. Left: full 0–1 range; right: zoomed comparison. Dashed: history S1+S2 only (k=0, 0.809);
dotted: all training data (36 + 12 characters, 0.832).*

Each subject has its own models. History is all 36 SE001/SE002 Train characters. SE003 Train has 18
characters: the first 12 are the calibration pool and the last six are fixed validation, so k runs from
0 to 12. Curves: current only, history S1+S2 + current (main design), history S1 + current, and
history S2 + current; the all-data reference uses 36 + 12 characters. Features are the fixed 16 channels
and 256 window means with policy A; scaling and feature selection use each model's training epochs.

The primary metric is per-subject validation flash ROC-AUC, macro-averaged. Weighted flash log-loss is
computed after a training-only Platt sigmoid fitted on whole-character out-of-fold scores (current-only
k=1 uses in-sample scores); the two class means are weighted equally (constant p=0.5 gives ln 2 ≈
0.693). Current only falls from 2.47 at k=1 to 0.75 at k=12; history + current starts at 0.77 at
k=0 and is 0.75 at k=3. Character accuracy is secondary (6 validation characters per subject).
`add_weighted_logloss.py` adds log-loss to an existing run; `plot_swlda_calibration_budget.py` redraws
the figures from saved CSVs. A quick check run:
`--subjects F_05 --k-values 0 1 12 --output outputs/<new-name>`.

`src/bigp3bci_flash_early_stopping.py` provides flash-AUC and weighted-log-loss checkpoint selection
for EEGNet, and `bigp3bci_probability.binary_class_weights` computes training class weights; the rules
are fixed in [`docs/eegnet_protocol.md`](docs/eegnet_protocol.md).

### EEGNet calibration budget

![EEGNet vs SWLDA by calibration budget](docs/figures/eegnet_calibration_budget_auc.png)

*Left: macro-mean validation flash ROC-AUC over 10 subjects, EEGNet solid (mean of 5 seeds) and SWLDA
dashed. Middle and right: per-subject EEGNet − SWLDA AUC for each k, with the macro mean and its
subject-bootstrap 95% interval in the shaded row.*

EEGNet-8,2 follows the [protocol](docs/eegnet_protocol.md) frozen at `c1f7398` and reuses the
SWLDA calibration-budget design exactly: same policy-A epochs from `outputs/swlda_all_studyf_v3`, same
training characters, and the same last six SE003 Train characters as report-only validation for each
fitted model; the set is reused across comparisons.
Schemes are current only (k = 3, 6, 12) and history S1+S2 + current (k = 0, 3, 6, 12), each with 5
seeds: 350 models. Input is all 16 channels × 205 samples in µV, standardized per channel with
training-epoch statistics only. Training uses Adam (1e-3), batch 64 and class-weighted cross-entropy on
CPU with one thread and deterministic algorithms. The epoch count E is the median of the best epochs from
three inner folds (training character i of each Session goes to fold i mod 3; flash log-loss early
stopping, patience 30, at most 300 epochs), and the final model trains E epochs on all training characters.
Implementation: `src/bigp3bci_eegnet.py`, `scripts/run_eegnet_calibration_budget.py`.

Results (2026-12-08, `outputs/eegnet_calibration_budget_v1`, code `51ab73c`). Macro validation flash
ROC-AUC, paired difference with subject-bootstrap 95% interval, and correct validation characters out of
60 (EEGNet: mean over seeds):

| Scheme | k | SWLDA | EEGNet | EEGNet − SWLDA | Subjects higher | Correct characters SWLDA → EEGNet |
|---|---|---|---|---|---|---|
| Current only | 3 | 0.749 | 0.801 | +0.052 [0.027, 0.077] | 8/10 | 39 → 45.8 |
| Current only | 6 | 0.795 | 0.821 | +0.026 [0.013, 0.042] | 10/10 | 42 → 46.0 |
| Current only | 12 | 0.820 | 0.846 | +0.026 [0.016, 0.037] | 10/10 | 46 → 49.0 |
| History + current | 0 | 0.809 | 0.827 | +0.018 [0.009, 0.027] | 8/10 | 46 → 48.8 |
| History + current | 3 | 0.823 | 0.839 | +0.016 [0.007, 0.025] | 8/10 | 48 → 48.8 |
| History + current | 6 | 0.822 | 0.842 | +0.019 [0.001, 0.036] | 8/10 | 48 → 50.0 |
| History + current | 12 | 0.832 | 0.857 | +0.026 [0.015, 0.036] | 10/10 | 49 → 51.4 |

EEGNet is higher at every budget and the gain is largest with the least current data (k = 3). Character
accuracy is secondary and descriptive; many subjects are at 6/6 with both models. EEGNet's weighted
log-loss is lower for every subject (0.40–0.52 against SWLDA's 0.74–0.93 after its Platt step), but
this does not isolate a calibration advantage. EEGNet uses class-weighted training loss, while SWLDA's
Platt sigmoid is fitted under the natural training prior; the evaluation metric weights classes equally.
Discrimination and calibration both affect log-loss, and a common-prior calibration assessment would be
needed to compare calibration specifically. Within EEGNet, history + current minus current only is +0.038 / +0.021 /
+0.012 AUC at k = 3 / 6 / 12, with 8–9 of 10 subjects higher, and every interval includes 0.

![EEGNet vs SWLDA per subject](docs/figures/eegnet_calibration_budget_subjects.png)

*Per-subject validation flash ROC-AUC against k. Gray: current only; blue: history S1+S2 + current.
Solid: EEGNet mean of 5 seeds (faint dots are single seeds); dashed with open markers: SWLDA; dotted: 0.5.*

Subject notes: F_07's history does not transfer. In 19 of its 20 history + current runs, the inner folds
select E = 1–4 and validation AUC is 0.49–0.65, below its current-only AUC (0.69–0.72); SWLDA shows
the same direction. F_06 and F_23 stay weak with both models (AUC 0.51–0.76). Of 1,050 inner folds, 11
reached the 300-epoch cap; one F_23 current-only k = 3 run selected E = 1, as the protocol's known
limitation for k = 3 anticipates.

Checks: training and validation character and flash counts equal the SWLDA run for every subject,
scheme and k; no fixed validation character entered training or selection; the F_05 seed-0 smoke run
and the full run give identical flash probabilities. The run took 139 CPU-hours (19 h with 10
processes). `plot_eegnet_calibration_budget.py` redraws both figures from saved CSVs.

### Historical data amount (notebook 08, exploratory)

![Macro mean by historical amount](docs/figures/history_amount_macro.png)

Following the [protocol](docs/history_amount_exploratory_protocol.md), every subset of each subject's
six SE001/SE002 Train EDFs is fitted (H = 0–6 files, 6 characters each) with k ∈ {0, 3, 6, 12} current
characters: 2,550 SWLDA models, all retained. Results are averaged over subsets within subject, then
over subjects, with 10,000-replicate subject bootstrap intervals. Tables include paired differences from
current only and pure-S2 minus pure-S1 contrasts at H = 1–3. `eegnet_subset_plan.csv` fixes five seeded
subsets per H for EEGNet. Runs resume from checkpointed models when configuration and inputs are
unchanged.

### EEGNet historical data amount (exploratory)

![EEGNet vs SWLDA by historical data amount](docs/figures/eegnet_history_amount_auc.png)

*Top: macro-mean validation flash ROC-AUC over 10 subjects against historical characters, one panel per
k; EEGNet solid, SWLDA dashed, on the same subsets. Bottom: EEGNet − SWLDA with its subject-bootstrap 95%
interval.*

EEGNet-8,2 is refitted on the five seeded subsets per H from `eegnet_subset_plan.csv` (H = 0–6 files,
k ∈ {0, 3, 6, 12}, H = 0 with k = 0 undefined; the network seed equals the plan seed): 1,350 models.
Everything else follows the [EEGNet protocol](docs/eegnet_protocol.md) except the epoch count. To keep the
cost down, there is no inner validation: each model trains a fixed E_k = 78 / 87 / 80 / 84 epochs for
k = 0 / 3 / 6 / 12. E_k is the median of the 50 history + current epoch counts of the main run, rounded
half up. It was fixed in the protocol before any training here and comes only from inner folds on
calibration data. Each fitted model is evaluated on the same final six SE003 Train characters, reused
across the reported comparisons. SWLDA values
are the notebook 08 models for the same subsets. Implementation:
`scripts/run_eegnet_history_amount.py`, `configs/eegnet_history_amount.json`.

Results (2026-12-09, `outputs/eegnet_history_amount_v1`, code `49f2ad4`). Macro validation flash
ROC-AUC (SWLDA → EEGNet) at the smallest and largest H, the EEGNet − SWLDA range over all H, and the
EEGNet gain from six history files (H = 6 minus H = 0, subject-bootstrap 95% interval). Correct
validation characters out of 60 are in brackets (EEGNet: mean over subsets):

| k | Smallest H | H = 6 | EEGNet − SWLDA over H | Subjects higher | EEGNet H6 − H0 |
|---|---|---|---|---|---|
| 0 | H = 1: 0.760 → 0.781 [39.4 → 41.0] | 0.809 → 0.840 [46 → 50.2] | +0.022 to +0.031 | 8–10/10 | — |
| 3 | H = 0: 0.749 → 0.800 [39 → 45.8] | 0.823 → 0.854 [48 → 52.2] | +0.024 to +0.052 | 8–9/10 | +0.054 [0.027, 0.081], 9/10 |
| 6 | H = 0: 0.795 → 0.831 [42 → 50.4] | 0.822 → 0.858 [48 → 52.6] | +0.025 to +0.036 | 9–10/10 | +0.027 [0.010, 0.044], 9/10 |
| 12 | H = 0: 0.820 → 0.856 [46 → 51.4] | 0.832 → 0.868 [49 → 54.4] | +0.028 to +0.037 | 9–10/10 | +0.012 [−0.000, 0.026], 6/10 |

EEGNet is above SWLDA in all 27 cells, and every interval for the difference excludes 0. History helps
most when current data is scarce. With six files and no current characters (k = 0), EEGNet reaches
0.840, between current-only k = 6 (0.831) and k = 12 (0.856). From H = 3 to H = 6, EEGNet gains +0.021 /
+0.016 / +0.009 / +0.004 at k = 0 / 3 / 6 / 12, and SWLDA gains +0.014 / +0.012 / +0.001 / +0.001.
EEGNet therefore keeps benefiting from more history for longer. At k = 12 history adds little, and F_21 and F_25 drop
slightly (0.948 → 0.939 and 0.853 → 0.840). Character accuracy is secondary and descriptive. These are
exploratory comparisons over 27 cells, with no correction for multiple comparisons.

![EEGNet vs SWLDA per subject by historical data amount](docs/figures/eegnet_history_amount_subjects.png)

*Per-subject validation flash ROC-AUC against historical characters for k = 3 and k = 12. Solid: EEGNet;
dashed with open markers: SWLDA; each point is the mean of five seeded subsets (one model each);
dotted: 0.5.*

Subject notes: F_05 and F_08 sit near 0.99 throughout. F_06 stays at 0.53–0.64 and F_23 gains most
(k = 3: 0.578 → 0.724). For F_07, history again does not transfer: at k = 3, one file lowers EEGNet from
0.707 to 0.647, and H = 6 is still below H = 0 (0.685); SWLDA falls from 0.637 to 0.546.

#### Fixed epochs vs inner validation (post hoc, descriptive)

![EEGNet epoch rule: fixed E_k vs inner validation](docs/figures/eegnet_fixed_vs_inner_epochs.png)

*Left: macro AUC of the seven main-run cells under each epoch rule (open: inner-validation E from the main
run; filled: fixed E_k from this run). Right: one point per model, the AUC difference against the epoch
count that inner validation chose; the gray band marks E_k.*

The H = 0 and H = 6 cells repeat the main run's current-only and history + current models with the same
training data, validation flashes and seeds. Only the epoch rule differs, so the 350 models pair one to
one. With fixed E_k, macro AUC is higher by +0.010 to +0.017 in six of seven cells (current-only
k = 3: −0.001).

The difference comes from models where inner validation stopped well before E_k (right panel). Models
whose chosen E is within ±10 of E_k differ by only +0.0003. The 97 models with at least 30 fewer epochs
than E_k gain +0.040 on average. Two sources make up almost all of the gap:

- **F_07, history + current.** In 19 of its 20 runs the inner folds chose E = 1–4 (see the subject notes
  of the main run). Trained for E_k epochs instead, F_07 gains +0.10 to +0.17 AUC per cell. Without F_07,
  the history + current gap is −0.001 to +0.003. F_07's history still does not help with E_k (H = 6 stays
  below H = 0 at k = 3 and k = 12), but the large drop seen in the main run came mostly from this
  early stop.
- **Current only, k = 6 and 12.** 31 runs stopped at E < 40, all from the four weaker subjects (F_06,
  F_07, F_23, F_25). F_06,
  F_23 and F_25 gain +0.017 to +0.048, and the other seven subjects stay within ±0.013 (F_07 up to
  +0.021). Without F_07 the gap is still +0.009 and +0.011.

The single large loss is F_23 current-only k = 3, seed 3: inner validation chose E = 1, which did
0.063 better there than E_k.

One reading: with only a few characters per inner fold, the validation log-loss is noisy and can reach
its best value early. For F_07, the folds also mix sessions that disagree with each other. A single
median epoch count avoids these early stops but cannot adapt to the subject. This was observed after the
run, so it changes no rule. The main protocol, and the AT analysis planned next, keep inner validation.
This suggests sensitivity to the stopping rule; better generalization of fixed E_k requires independent evaluation.

Checks (independent audit): all 1,350 jobs have their model, flash and history files. For every job:
- the subset and history files match the plan;
- E equals E_k and the training character count is 6H + k;
- no validation character was used in training;
- the 756 validation flashes and labels equal the SWLDA validation manifest;
- the training and scored flash counts equal the notebook 08 SWLDA model for the same subset.

Macro means and paired differences recomputed from the job files match the summary to 1e-16. The F_05
seed-0 smoke run (27 models) and the full run give identical flash probabilities and weights. The run
took 195 CPU-hours (about 8.5 h with 24–25 processes); the one job cut off when the launcher's session
ended was rerun alone.

### Individual differences in history benefit (exploratory)

![Individual history gains and their association with EEG fluctuation](docs/figures/individual_differences_auc_gain.png)

At k=3, SWLDA history gains range from −0.091 (F_07) to +0.127 (F_03); 9/10 subjects improve. The
current-minus-historical within-class fluctuation gap uses historical and calibration characters only
and correlates with gain (Spearman ρ=+0.709). Correlations are +0.382 at k=6 and +0.491 at k=12.
On the same eight subjects with complete stricter-QC features, correlations stay positive under A, B
and C (+0.643/+0.548/+0.571); the original model outcomes remain fixed.

This is an association explored in the same ten subjects. The adjusted leave-one-subject-out analysis
requires knowing Current-only validation AUC; it is not a prospective calibration-only prediction
rule. Independent subjects are needed. See the [report](docs/individual_differences_report.md) and
[summary notebook](notebooks/individual_differences/09_individual_differences_updated_summary.ipynb).

### Historical data amount on Test (post hoc, second use of Test)

![Test Static history curves, post hoc second use of Test](docs/figures/test_history_amount_auc.png)

After seeing the formal Test results, 2,550 saved SWLDA and 1,350 fixed-E_k EEGNet models were scored
on saved SE003 Static epochs under A. No Test EDF was reopened and no Test parameter was fitted.
The log records exact reconstruction of all 3,900 Train-validation models and all 40 Test anchors.
The committed figure shows larger gains from history at small k, flatter curves at k=12, and EEGNet
above SWLDA on matched subsets in all 27 cells, with the displayed difference intervals above 0.

This is descriptive, post hoc reuse, not an extension of the formal replication counts. The intervals
compare EEGNet with SWLDA, not H with H0. The fixed-E_k endpoints differ from the formal evaluation's
inner-validation models. This checkout has the figure and log but no source CSVs for a fresh numeric
audit; see [results and limitations](docs/test_history_amount_results.md) and
[plan](docs/test_history_amount_plan.md). No calibration equivalence or user-time saving is established.

### AT robustness (secondary)

Following the [protocol](docs/at_robustness_protocol.md), the calibration-budget and historical-amount
designs are repeated with AT, the tanh soft clip from the blink sensitivity analysis. AT is applied per
model: m and c are estimated from that model's retained training epochs only (for EEGNet, also per inner
fold), then applied to its training and validation epochs. SWLDA computes window means afterwards;
EEGNet standardizes afterwards. SWLDA AT is paired with the existing A runs. EEGNet runs on a GPU, so A is
rerun there as A-GPU and AT is compared with it. A on CPU stays the main result. Totals: 70 + 2,550
SWLDA models and 2 × (350 + 1,350) EEGNet models. Fixed epochs for the history design come from each
condition's own budget run: A-GPU 74/79/73/83, AT-GPU 82/76/69/77 at k = 0/3/6/12.

![A vs AT verdict comparisons](docs/figures/at_robustness_verdicts.png)

Results (2026-12-10, [details](docs/at_robustness_results.md), `outputs/at_robustness_summary_v1`):
- **EEGNet − SWLDA (C1):** intervals exclude 0 in all 7 budget cells and all 27 same-subset history
  cells under AT, as under A. Budget cells range from +0.018 to +0.053.
- **History + current − current only (C2):**
  - SWLDA holds at k=3 (+0.073 [+0.036, +0.103]). It weakens at k=6, from +0.028 [+0.001, +0.052] to
    +0.022 [−0.008, +0.050]; this is driven by F_07 and F_23, not by the blink-heavy F_05 and F_25.
  - For EEGNet the intervals already include 0 under A at all three k, and they still do under AT.
- **H − H0 (C3):** of the 22 cells whose A interval excludes 0, 21 hold under AT. The one that weakens is
  the same SWLDA cell, H=6 at k=6. No cell reverses direction, and gains are still largest at k=3.
- **AT − A (C4):** cell differences range from −0.0028 to +0.0044 for SWLDA and from −0.0030 to +0.0037
  for EEGNet.
- **A-GPU − A on CPU (C5):** cell differences range from −0.0032 to +0.0050. This is the same size as
  C4, so the EEGNet C4 differences cannot be attributed to AT alone.

![Size of the AT change next to the GPU-only change](docs/figures/at_robustness_effect_size.png)

Checks:
- training characters, flash counts and subsets match the A runs model by model;
- AT clip scales have median 22.5 µV, and 0.7% of training samples (median) lie beyond c;
- `summarize_at_robustness.py` reproduces every runner's stored paired differences exactly.

The EEGNet runs took about 8–9 GPU-hours per condition and design, compared with 139 and 195 CPU-hours
for A.

### Euclidean alignment sensitivity (notebook 09, exploratory)

![EA condition AUC](docs/figures/ea_condition_auc.png)

Following the [protocol](docs/ea_sensitivity_protocol.md), each session is aligned with
R_s^(−1/2), where R_s is the mean trial covariance (shrinkage 0.001) of that session's allowed data:
all SE001/SE002 Train characters and the first k SE003 calibration characters. EA is applied after
preprocessing and before feature extraction; window means commute with channel-space linear maps, so it
is applied to cached features (verified against raw epochs). k = 3, 6, 12. Conditions: A (history +
current, no EA; reproduces notebook 08 H=6), B (history + current, EA), current only, and C (current
only, EA).

Macro B−A is +0.001 / +0.005 / +0.007 at k = 3 / 6 / 12, all subject-bootstrap intervals include 0, and
5–6 of 10 subjects are positive, so results are reported per subject. F_07, the subject with the largest
session-drift asymmetry, improves by 0.04–0.07. The predeclared EEGNet follow-up rule was not met.

### Blink candidates and flash labels

`summarize_blink_label_association.py` (after all-StudyF preprocessing) summarizes all 68,004 Train
flashes by subject and subject/Session under `outputs/blink_label_association/`. A flash is
candidate-positive if its 0–800 ms epoch overlaps an `old_candidate_overlap_v1` interval. The
subject-stratified Mantel–Haenszel target/non-target odds ratio is 1.52 (95% interval 0.85–3.58,
50,000 whole-subject bootstrap samples, seed 20261125). F_05 has candidate overlap in 685/756 target
and 3,470/6,048 non-target flashes; F_25 in 275/756 and 2,109/6,048.

## Reference

### Other scripts

| Script | Purpose |
|---|---|
| `run_expanded_pilot.py` | Expanded Train pilot; writes `outputs/expanded_pilot`, part of the preprocessing input manifest |
| `check_session_drift.py` | Session covariance and amplitude drift (`configs/session_drift_descriptive.json`), used to choose EA subjects |
| `measure_local_plateau_excursions.py` | Local plateau metrics (`configs/local_plateau_metrics.json`) |
| `audit_history_amount_exploratory.py` | Independent audit of the history-amount analysis, shown in notebook 08 |
| `audit_studyf_abc_strategies.py` | Independent audit of the v3 A/B/C experiment |
| `plot_swlda_calibration_budget.py` | Redraw notebook 07 figures (AUC, accuracy, log-loss curves and small multiples) from saved CSVs without refitting |
| `plot_eegnet_calibration_budget.py` | Redraw the EEGNet vs SWLDA figures (macro and per subject) from saved CSVs |
| `plot_eegnet_history_amount.py` | Redraw the EEGNet vs SWLDA historical-amount figures (macro and per subject) and the fixed-vs-inner epoch comparison from saved CSVs |
| `plot_history_amount.py`, `plot_ea_sensitivity.py` | Redraw notebook 08 / 09 figures from saved results |
| `summarize_at_robustness.py` | AT robustness comparisons C1–C5 and verdicts from saved A/AT outputs (`outputs/at_robustness_summary_v1`) |
| `plot_at_robustness.py` | AT robustness figures (A vs AT per cell; size of AT − A next to GPU-only change) from the summary CSVs |
| `plot_test_evaluation.py` | Test evaluation figures (Train vs Test Static vs Test Dyn per cell; Test − validation AUC; v3 policy accuracy) from `outputs/test_evaluation_v1`, no rescoring |
| `plot_filter_site_examples.py` | Duke/ETSU continuous EEG and PSD filter examples; updates notebook 02 |
| `build_double_blind_review.py`, `score_double_blind_review.py` | Double-blind blink review: anonymous packets and comparison of two independent forms |
| `export_blink_candidates.py`, `export_unmatched_blink_context.py` | Export candidate annotations and unmatched-candidate context for manual review |
| `audit_main_false_positive_reviews.py` | Audit saved main-wave false-positive reviews |

### Modules (`src/bigp3bci_*.py`)

| Purpose | Modules |
|---|---|
| Data access | `data_policy` |
| Preprocessing and QC | `preprocessing`, `continuous_qc`, `policy_comparison` |
| Blink detection and review | `expanded_pilot`, `candidate_review`, `blink_boundaries`, `boundary_review`, `blind_review`, `bounded_prominence`, `plateau_metrics` |
| SWLDA and evaluation | `swlda`, `feature_variants`, `probability`, `flash_early_stopping` |
| EEGNet | `eegnet` |
| Exploratory analyses | `calibration_budget`, `history_amount`, `euclidean_alignment` |
| Figures | `budget_plot`, `figure_style` |

### Configurations

| Config | Entry script | Output |
|---|---|---|
| `causal_pilot.json` | `run_causal_pilot.py` | `outputs/causal_pilot` |
| `expanded_pilot.json` | `run_expanded_pilot.py` | `outputs/expanded_pilot` |
| `three_policy_comparison.json` | `compare_epoch_policies.py` | `outputs/three_policy_comparison` |
| `blink_boundary_localization.json` | `refine_blink_boundaries.py` | `outputs/blink_boundary_localization_v1` |
| `bounded_prominence_secondary.json` | `run_bounded_prominence_secondary.py` | `outputs/bounded_prominence_secondary_v1` |
| `local_plateau_metrics.json` | `measure_local_plateau_excursions.py` | `outputs/local_plateau_metrics_v1` |
| `swlda_rejection_experiment.json` | `run_swlda_rejection_experiment.py` | `outputs/swlda_rejection_experiment_v1` |
| `swlda_three_sessions.json` | `run_swlda_rejection_experiment.py --config` | `outputs/swlda_three_sessions_v2` |
| `swlda_all_studyf.json` | `run_swlda_rejection_experiment.py --config` | `outputs/swlda_all_studyf_v3` |
| `swlda_all_studyf_blink_sensitivity.json` | `run_swlda_rejection_experiment.py --config` | `outputs/swlda_all_studyf_blink_sensitivity_v1` |
| `swlda_calibration_budget.json` | `run_swlda_calibration_budget.py` | `outputs/swlda_calibration_budget_train_validation_v1` |
| `eegnet_calibration_budget.json` | `run_eegnet_calibration_budget.py` | `outputs/eegnet_calibration_budget_v1` |
| `eegnet_history_amount.json` | `run_eegnet_history_amount.py` | `outputs/eegnet_history_amount_v1` |
| `at_swlda_calibration_budget.json` | `run_swlda_calibration_budget.py --config` | `outputs/at_swlda_calibration_budget_v1` |
| `at_swlda_history_amount.json` | `run_history_amount_exploratory.py --config` | `outputs/at_swlda_history_amount_v1` |
| `eegnet_calibration_budget_a_gpu.json`, `eegnet_calibration_budget_at_gpu.json` | `run_eegnet_calibration_budget.py --config` | `outputs/eegnet_calibration_budget_{a_gpu,at_gpu}_v1` |
| `eegnet_history_amount_a_gpu.json`, `eegnet_history_amount_at_gpu.json` | `run_eegnet_history_amount.py --config … --main-config` | `outputs/eegnet_history_amount_{a_gpu,at_gpu}_v1` |
| `session_drift_descriptive.json` | `check_session_drift.py` | `outputs/session_drift_descriptive_v1` |
| `history_amount_exploratory.json` | `run_history_amount_exploratory.py` | `outputs/history_amount_exploratory_v1` |
| `ea_sensitivity.json` | `run_ea_sensitivity.py` | `outputs/ea_sensitivity_v1` |
| `test_evaluation.json` | `run_test_evaluation.py` (formal evaluation, completed) | `outputs/test_evaluation_v1` |
| `test_history_amount.json` | `run_test_history_amount.py` (post hoc second use, completed) | `outputs/test_history_amount_v1` |

### Documents

- [`docs/history_amount_exploratory_protocol.md`](docs/history_amount_exploratory_protocol.md), [`docs/ea_sensitivity_protocol.md`](docs/ea_sensitivity_protocol.md), [`docs/blink_sensitivity_protocol.md`](docs/blink_sensitivity_protocol.md): rules fixed before each exploratory or sensitivity run.
- [`docs/eegnet_protocol.md`](docs/eegnet_protocol.md): EEGNet rules, frozen at `c1f7398` before the first training run.
- [`docs/at_robustness_protocol.md`](docs/at_robustness_protocol.md), [`docs/at_robustness_results.md`](docs/at_robustness_results.md): AT robustness rules (frozen at `348953d`, E_k added at `b630f75`) and results.
- [`docs/project_report.md`](docs/project_report.md): project report including individual differences, formal Test evaluation, post hoc Test history curves and limitations (English).
- [`docs/test_evaluation_plan.md`](docs/test_evaluation_plan.md), [`docs/test_evaluation_results.md`](docs/test_evaluation_results.md): formal Test plan (frozen at `f370b56`) and results of one formal run; Static previously seen, Dyn blind before the run.
- [`docs/test_history_amount_plan.md`](docs/test_history_amount_plan.md), [`docs/test_history_amount_results.md`](docs/test_history_amount_results.md): post hoc history-amount Test plan and descriptive results, second use of Test relative to the formal run.
- [`docs/individual_differences_report.md`](docs/individual_differences_report.md): exploratory associations between EEG features and subject-level history benefit, with sensitivity checks and notebook links.
- [`docs/blink_detector_freeze.md`](docs/blink_detector_freeze.md): frozen detector version, parameters and development files.
- [`docs/experiment_log.md`](docs/experiment_log.md): date, commit and Test access of every run.
- [`docs/reorganization_checklist.md`](docs/reorganization_checklist.md): repository reorganization plan.
