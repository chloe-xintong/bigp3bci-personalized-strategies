# Individual Differences in the Benefit of Historical EEG

This exploratory analysis uses the same ten-person Train cohort as the calibration-budget experiment.

Adding historical EEG to SWLDA increased mean validation flash ROC AUC from **0.749 to 0.823** with three current-session calibration characters. **Nine of ten participants improved.** Participants tended to gain more when their current EEG fluctuated more relative to their own historical EEG. The association was strongest at the three-character budget (Spearman’s ρ = **+0.709**, N = 10).

## Study design and feature definition

The study used cached Train data for ten Study F participants. Each participant contributed 36 historical Train characters from Sessions 1 and 2. For Session 3, the first *k* characters from the 12-character calibration pool were used for training. Both subject-specific SWLDA models were evaluated on the same final six Session 3 Train characters. AUC gain is the validation flash ROC AUC of **History + Current** minus that of **Current only** for the same participant and budget. The focal exploratory analysis used Policy A (technical quality control) and *k* = 3, with *k* = 6 and *k* = 12 used for comparison. The official Test split was excluded.

For each flash, the analysis averaged EEG amplitude in five consecutive 100 ms windows spanning 100–600 ms across 16 channels. Within each character, sample variance across flashes was calculated separately for target and non-target flashes. The variances were averaged with equal weight across classes, channels, time windows, and characters. Taking the square root gave a fluctuation measure in µV. The **within-class fluctuation gap** is current minus historical fluctuation. Fluctuation features use only historical and calibration characters, excluding internal validation waveforms.

## Exploratory results

![Participant-level SWLDA AUC gains and their association with the within-class EEG fluctuation gap at k = 3](figures/individual_differences_auc_gain.png)

**Figure 1.** Panel A shows the paired AUC gain for each participant. Gains ranged from −0.091 (F_07) to +0.127 (F_03). Panel B shows the same gains against the within-class fluctuation gap. A positive gap means the participant’s current EEG fluctuated more than their historical EEG.

Historical-to-current ERP waveform similarity had a weak negative association with gain at the matched three-character scope (ρ = −0.115), and its direction varied across budgets. The historical-minus-current gap in ERP target versus non-target separability was positively associated with gain (ρ ≈ +0.60). The corresponding gap in ERP difference strength had a weaker association (ρ ≈ +0.35). The current-minus-historical fluctuation gap showed the clearest positive association in this cohort.

## Sensitivity checks

At *k* = 3, removing one validation character from one participant at a time left the Spearman correlation between +0.600 and +0.806. The partial Pearson correlation between the fluctuation gap and History + Current AUC, adjusting for Current-only AUC, was +0.750. In leave-one-participant-out fits conditional on knowing the participant’s Current-only validation AUC, adding the fluctuation gap reduced mean absolute error from 0.0614 to 0.0487 at *k* = 3. At *k* = 6 and *k* = 12, the Spearman correlations with gain were +0.382 and +0.491, respectively, and adding the feature increased mean absolute error.

For the QC sensitivity check, the same eight participants had complete features under all three policies. The original SWLDA AUCs remained fixed while the flashes used for EEG feature extraction changed. B adds the amplitude ceiling to A; C separately adds blink-overlap exclusion to A and does not include B’s ceiling.

| Feature extraction rule at *k* = 3 | Spearman’s ρ with gain | Partial Pearson *r* adjusting for Current-only AUC |
| --- | ---: | ---: |
| A · Technical QC | +0.643 | +0.794 |
| B · Also exclude epochs above 150 µV peak-to-peak | +0.548 | +0.649 |
| C · Also exclude epochs overlapping candidate blinks | +0.571 | +0.486 |

The association stayed positive under both additional filters, although its magnitude varied. Two participants had fewer than two target flashes in at least one historical character under stricter filtering and could not contribute to the matched comparison.

## Interpretation

The results identify the fluctuation gap as a candidate marker of who benefits more from historical EEG when current calibration is scarce. Feature selection and sensitivity checks used the same ten-person cohort, and the adjusted prediction analysis relies on labeled internal validation data. Independent participants are needed to evaluate prospective prediction. The fluctuation measure can reflect neural activity, artifacts, and other sources of variability. Flash AUC measures discrimination between target and non-target flashes. Character accuracy and user time would require separate evaluation.

## Analysis notebooks

- [ERP similarity and AUC gain](../notebooks/individual_differences/04_erp_similarity_and_auc_gain.ipynb)
- [ERP strength, separability, and fluctuation](../notebooks/individual_differences/06_erp_strength_and_fluctuation.ipynb)
- [Validation-character and budget sensitivity](../notebooks/individual_differences/07_fluctuation_gap_validation.ipynb)
- [QC sensitivity](../notebooks/individual_differences/08_fluctuation_qc_sensitivity.ipynb)
- [Summary and reproducible analysis](../notebooks/individual_differences/09_individual_differences_updated_summary.ipynb)
