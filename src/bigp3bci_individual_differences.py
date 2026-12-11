"""Shared features and outcome loading for the Train-only individual differences notebooks."""

import hashlib
import json

import numpy as np
import pandas as pd

from bigp3bci_data_policy import require_train_record


EPOCH_SCORE_PATH = "swlda_all_studyf_v3/epoch_scores.csv"
ERP_WINDOWS_MS = ((100, 200), (200, 300), (300, 400), (400, 500), (500, 600))
CALIBRATION_BUDGETS = (3, 6, 12)
AUC_STRATEGIES = ("current_only", "history_plus_current")


def load_character_features(root, manifest, kept, chosen, *, windows_ms=None):
    """Return per-character EEG features, flash IDs, and (channels, Hz, samples).

    With no windows, each character stores target/non-target waveform sums and
    counts for a flash-weighted ERP. With windows, it stores one vector per
    flash and a target mask. Both representations use microvolts.
    """
    onsets = pd.read_csv(
        root / "outputs" / EPOCH_SCORE_PATH,
        usecols=["edf_name", "event_index", "policy", "onset_sample",
                 "epoch_stop_sample_exclusive"],
    ).query("policy == 'A'").drop(columns="policy")
    kept = kept.merge(onsets, on=["edf_name", "event_index"], validate="one_to_one")
    parts, flash_ids = {}, {}
    layout = None

    for edf, block in kept.groupby("edf_name"):
        item = manifest.loc[edf]
        folder = root / item.results_path
        record_bytes = (folder / "processing_record.json").read_bytes()
        assert hashlib.sha256(record_bytes).hexdigest() == item.source_record_sha256
        record = json.loads(record_bytes)
        source = require_train_record(record)
        assert source.parent.name == "CBCol" and source.name == edf
        assert block.subject_id.eq(item.subject_id).all()
        assert block.session_id.eq(item.session_id).all()

        spans = block.groupby("character_key").agg(
            start=("onset_sample", "min"),
            stop=("epoch_stop_sample_exclusive", "max"),
        ).sort_values("start")
        assert (spans.stop.to_numpy()[:-1] <= spans.start.to_numpy()[1:]).all()

        with np.load(folder / "epochs_all.npz") as cache:
            axes = (cache["channels"].tolist(), float(cache["sfreq"]), record["epoch_samples"])
            if layout is None:
                layout = axes
            assert layout == axes and axes[0] == record["channels"] and axes[1] == record["sfreq"]
            ids = pd.Index(cache["event_index"])
            eeg = cache["eeg_v"]
            assert ids.is_unique and eeg.shape == (len(ids), len(axes[0]), axes[2])
            ms = np.arange(axes[2]) * 1000 / axes[1]
            for key, group in block.groupby("character_key"):
                position = ids.get_indexer(group.event_index)
                assert (position >= 0).all()
                wave = eeg[position] * 1e6
                assert np.isfinite(wave).all()
                target = group.label.eq("target").to_numpy()
                counts = np.array([target.sum(), (~target).sum()])
                assert (counts > 0).all()
                if windows_ms is None:
                    sums = np.stack([wave[target].sum(axis=0), wave[~target].sum(axis=0)])
                    parts[key] = sums, counts
                else:
                    vectors = np.concatenate([
                        wave[:, :, (ms >= lo) & (ms < hi)].mean(axis=2)
                        for lo, hi in windows_ms
                    ], axis=1)
                    parts[key] = vectors, target
                    flash_ids[key] = edf, group.event_index.to_numpy()

    assert layout is not None and set(parts) == set(chosen.character_key)
    return parts, flash_ids, layout


def load_auc_gains(budget, subjects):
    """Load paired SWLDA AUCs and verify identical Train validation characters."""
    completion = json.loads((budget / "completion.json").read_text())
    assert completion["used_test"] is False

    summary = pd.read_csv(budget / "subject_results.csv")
    summary = summary.loc[
        summary.k.isin(CALIBRATION_BUDGETS) & summary.scheme.isin(AUC_STRATEGIES)
    ]
    assert len(summary) == 60 and summary.model_available.all()
    predictions = pd.read_csv(
        budget / "character_predictions.csv",
        usecols=["k", "scheme", "subject_id", "character_key"],
    )
    fixed = pd.read_csv(budget / "fixed_validation_characters.csv")
    expected = set(zip(fixed.subject_id, fixed.character_key))
    assert len(expected) == 60 and fixed.groupby("subject_id").size().eq(6).all()
    for k in CALIBRATION_BUDGETS:
        for strategy in AUC_STRATEGIES:
            subset = predictions.loc[predictions.k.eq(k) & predictions.scheme.eq(strategy)]
            assert len(subset) == 60 and set(zip(subset.subject_id, subset.character_key)) == expected

    outcomes = summary.pivot(
        index=["subject_id", "k"], columns="scheme", values="flash_roc_auc",
    ).reset_index()
    assert set(outcomes.subject_id) == set(subjects)
    outcomes["gain"] = outcomes.history_plus_current - outcomes.current_only
    return outcomes, expected


def character_qc_variances(root, selected, chosen, parts, flash_ids):
    """Compute equally weighted target/non-target variance for each QC rule."""
    cfg = json.loads((root / "configs/swlda_all_studyf.json").read_text())
    rules = cfg["strategies"]
    assert rules == {"A": "faults_only", "B": "ptp_150uv_sensitivity", "C": "blink_overlap"}
    decisions = pd.read_csv(
        root / cfg["policy_decisions"], usecols=["edf_name", "event_index", "strategy", "would_keep"],
    )
    masks = decisions.loc[decisions.strategy.isin(rules.values())].pivot(
        index=["edf_name", "event_index"], columns="strategy", values="would_keep",
    ).rename(columns={rule: policy for policy, rule in rules.items()})
    flash_keys = pd.MultiIndex.from_frame(selected[["edf_name", "event_index"]])
    selected_masks = masks.reindex(flash_keys)[list(rules)]
    assert not selected_masks.isna().any().any()
    assert np.array_equal(selected_masks.A.to_numpy(), selected.would_keep.to_numpy())
    for policy in ("B", "C"):
        assert not (selected_masks[policy] & ~selected_masks.A).any()

    rows = []
    for key, (vectors, target) in parts.items():
        edf, ids = flash_ids[key]
        mask = masks.loc[list(zip([edf] * len(ids), ids)), list(rules)]
        assert mask.A.all() and len(vectors) == len(mask)
        for policy in rules:
            retained = mask[policy].to_numpy(dtype=bool)
            t, nt = vectors[retained & target], vectors[retained & ~target]
            variance = (
                np.stack([t.var(axis=0, ddof=1), nt.var(axis=0, ddof=1)]).mean()
                if min(len(t), len(nt)) >= 2 else np.nan
            )
            rows.append((key, policy, len(t), len(nt), variance))

    result = pd.DataFrame(
        rows, columns=["character_key", "policy", "target", "non_target", "class_balanced_var"],
    ).merge(chosen, on="character_key", validate="many_to_one")
    assert not result.duplicated(["subject_id", "character_key", "policy"]).any()
    assert len(result) == 10 * 48 * 3
    result["usable"] = result.class_balanced_var.notna()
    return result


def fluctuation_gaps(character_qc):
    """Calculate current-minus-history fluctuation using the first k calibration characters."""
    def group_rms(table):
        return float(np.sqrt(table.class_balanced_var.mean())) if table.usable.all() else np.nan

    rows = []
    for (subject, policy), group in character_qc.groupby(["subject_id", "policy"]):
        history = group.loc[group.role.eq("history")]
        calibration = group.loc[group.role.eq("calibration")].sort_values("order")
        assert len(history) == 36 and calibration.order.tolist() == list(range(12))
        for k in CALIBRATION_BUDGETS:
            current = calibration.head(k)
            rows.append((
                subject, policy, k, group_rms(history), group_rms(current),
                history.target.sum(), history.non_target.sum(),
                current.target.sum(), current.non_target.sum(),
            ))
    features = pd.DataFrame(rows, columns=[
        "subject_id", "policy", "k", "history_fluctuation", "current_fluctuation",
        "history_target", "history_non_target", "current_target", "current_non_target",
    ])
    features["fluctuation_gap"] = features.current_fluctuation - features.history_fluctuation
    assert len(features) == 90
    return features
