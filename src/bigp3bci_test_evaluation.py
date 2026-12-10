"""Final Test evaluation helpers (docs/test_evaluation_plan.md). Nothing here fits a model.

Saved Train-validation models are turned into scorers that take filtered epochs in volts,
shaped (epochs, 16 channels, 205 samples), exactly as preprocessing writes them:
- ``LinearSwlda``: optional AT soft clip (volts), the fixed 16 x 16 window means (µV), then the
  saved linear SWLDA weights; optionally the saved training-only Platt calibrator.
- ``EegnetScorer``: µV float32 epochs, optional AT soft clip (µV), the per-channel standardizer of
  the model's own training epochs, then the saved EEGNet weights on CPU.
The same scorers are checked on the Train validation characters (reconstruction check) before any
Test file is opened, and then applied unchanged to Test.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import stats
from bigp3bci_swlda import window_features, auc_rank, decode_character
from bigp3bci_feature_variants import soft_clip
from bigp3bci_probability import balanced_log_loss, predict_platt

LABELS = {'non-target': 0, 'target': 1}
CELLS = [('current_only', 3), ('current_only', 6), ('current_only', 12),
         ('history_plus_current', 0), ('history_plus_current', 3), ('history_plus_current', 6),
         ('history_plus_current', 12)]


def cell_name(scheme, k):
    return f'{scheme}_k{int(k):02d}'


# --- scorers -----------------------------------------------------------------------------------

@dataclass
class LinearSwlda:
    weights: np.ndarray
    intercept: float
    center: np.ndarray | None = None
    scale: np.ndarray | None = None
    calibrator: dict | None = None

    def features(self, epochs_v, fs, features_cfg):
        a = np.asarray(epochs_v, float)
        if self.center is not None:
            a = soft_clip(a, self.center, self.scale)
        x, _ = window_features(a, fs, features_cfg)
        return x

    def score(self, epochs_v, fs, features_cfg, scorable):
        """Scores for rows where ``scorable`` is True and the features are finite; NaN elsewhere."""
        x = self.features(epochs_v, fs, features_cfg)
        ok = np.asarray(scorable, bool) & np.isfinite(x).all(axis=1)
        out = np.full(len(x), np.nan)
        out[ok] = x[ok] @ self.weights + self.intercept
        return out

    def probability(self, scores):
        if self.calibrator is None:
            return None
        s = np.asarray(scores, float)
        p = np.full(len(s), np.nan)
        ok = np.isfinite(s)
        p[ok] = predict_platt(self.calibrator, s[ok])
        return p


def load_linear_swlda(npz_path, weights_key, center=None, scale=None, calibrator=None):
    with np.load(npz_path) as z:
        return LinearSwlda(np.asarray(z[weights_key], float), float(z['intercept']),
                           None if center is None else np.asarray(center, float),
                           None if scale is None else np.asarray(scale, float), calibrator)


@dataclass
class EegnetScorer:
    model: object
    mean: np.ndarray
    sd: np.ndarray
    center: np.ndarray | None = None
    scale: np.ndarray | None = None

    def inputs(self, epochs_v):
        from bigp3bci_eegnet import standardize
        x = (np.asarray(epochs_v, float) * 1e6).astype(np.float32)
        if self.center is not None:
            x = soft_clip(x, self.center, self.scale)
        return standardize(x, self.mean, self.sd)

    def score(self, epochs_v, scorable):
        from bigp3bci_eegnet import predict_proba
        a = np.asarray(epochs_v, float)
        ok = np.asarray(scorable, bool) & np.isfinite(a).all(axis=(1, 2))
        out = np.full(len(a), np.nan)
        if ok.any():
            out[ok] = predict_proba(self.model, self.inputs(a[ok]))
        return out


def eegnet_training_parameters(x_train_uv, clip=None, saved_clip=None, atol=1e-6):
    """Standardizer (and AT center/scale) from one model's retained training epochs in µV.

    With AT, the recomputed center and scale must equal the values the training run saved.
    """
    from bigp3bci_eegnet import channel_standardizer
    from bigp3bci_feature_variants import soft_clip_params
    x = np.asarray(x_train_uv)
    center = scale = None
    if clip is not None:
        center, scale = soft_clip_params(x, clip)
        if saved_clip is None:
            raise ValueError('AT model without saved soft-clip parameters')
        saved_center = np.array([c['center'] for c in saved_clip], float)
        saved_scale = np.array([c['scale'] for c in saved_clip], float)
        if not (np.allclose(center, saved_center, rtol=0, atol=atol) and np.allclose(scale, saved_scale, rtol=0, atol=atol)):
            raise ValueError('Recomputed AT parameters differ from the saved ones')
        x = soft_clip(x, center, scale)
    mean, sd = channel_standardizer(x)
    return mean, sd, center, scale


def load_eegnet(state_path, cfg, n_channels=16, n_samples=205):
    import torch
    from bigp3bci_eegnet import build_model
    model = build_model(cfg, n_channels, n_samples)
    model.load_state_dict(torch.load(state_path, map_location='cpu', weights_only=True))
    model.eval()
    return model


def compare_scores(recomputed, saved, atol):
    """Reconstruction check: same scored rows and max |difference| <= atol."""
    r = np.asarray(recomputed, float)
    s = np.asarray(saved, float)
    same_rows = bool(np.array_equal(np.isfinite(r), np.isfinite(s)))
    both = np.isfinite(r) & np.isfinite(s)
    diff = float(np.max(np.abs(r[both] - s[both]))) if both.any() else 0.
    return dict(rows=int(len(r)), scored=int(both.sum()), same_scored_rows=same_rows, max_abs_difference=diff,
                passed=bool(same_rows and diff <= atol))


# --- Test characters ---------------------------------------------------------------------------

def static_character_valid(n_flashes, n_target, current_targets, n_unknown, boundary_known):
    """Fixed Train standard: 126 flashes, 14 targets, one CurrentTarget, all labels known."""
    return bool(n_flashes == 126 and n_target == 14 and len(set(current_targets)) == 1 and n_unknown == 0 and boundary_known)


def dyn_character_valid(current_targets, labels, stimulus_codes, boundary_known):
    """Dynamic stopping: any flash count; one CurrentTarget, known 0/1 labels, nonzero codes, >= 1 target."""
    labels = list(labels)
    codes = np.asarray(stimulus_codes, float)
    return bool(boundary_known and len(labels) and len(set(current_targets)) == 1
                and set(labels) <= {'target', 'non-target'} and 'target' in labels
                and len(codes) and np.isfinite(codes).all() and (codes > 0).all())


def character_table(events, condition):
    """One row per character trial with validity under the condition's rule (state channels only)."""
    rows = []
    for (edf, trial), g in events.groupby(['edf_name', 'character_trial_id'], sort=True):
        if trial < 1:
            continue
        known = bool(g.character_boundary_known.all())
        if condition == 'static':
            valid = static_character_valid(len(g), int(g.label.eq('target').sum()), g.current_target.tolist(),
                                           int(g.label.eq('unknown').sum()), known)
        elif condition == 'dyn':
            valid = dyn_character_valid(g.current_target.tolist(), g.label.tolist(), g.stimulus_code.tolist(), known)
        else:
            raise ValueError('Unknown Test condition')
        target = int(g.current_target.iloc[0]) - 1 if g.current_target.nunique() == 1 else -1
        rows.append(dict(edf_name=edf, character_trial_id=int(trial),
                         character_key=f'{edf[:-4]}_T{int(trial):02d}', condition=condition,
                         flashes=len(g), target_flashes=int(g.label.eq('target').sum()),
                         unknown_labels=int(g.label.eq('unknown').sum()), true_character_index=target, valid=valid))
    return pd.DataFrame(rows)


# --- metrics -----------------------------------------------------------------------------------

def flash_metrics(labels, scores, probabilities=None):
    y = np.asarray(labels, float)
    s = np.asarray(scores, float)
    out = dict(flash_roc_auc=auc_rank(y, s), scored_flashes=int(np.isfinite(s).sum()),
               scored_target_flashes=int((np.isfinite(s) & (y == 1)).sum()), weighted_log_loss=np.nan)
    if probabilities is not None:
        p = np.asarray(probabilities, float)
        ok = np.isfinite(p)
        if ok.any() and len(np.unique(y[ok])) == 2:
            out['weighted_log_loss'] = float(balanced_log_loss(y[ok].astype(int), p[ok]))
    return out


def character_accuracy(frame, flashed, scores, evidence_cfg):
    """Offline decoding of each valid character from all of its scored flashes (project decoder).

    ``frame`` holds one row per flash with character_key, true_character_index and
    decision_data_available, aligned with ``flashed`` and ``scores``.
    """
    rows = []
    for key, g in frame.groupby('character_key', sort=True):
        idx = g.index.to_numpy()
        result = decode_character(np.asarray(scores)[idx], np.asarray(flashed)[idx], evidence_cfg)
        predicted = result['predicted_index'] if g.decision_data_available.all() else None
        truth = int(g.true_character_index.iloc[0])
        rows.append(dict(character_key=key, true_character_index=truth, predicted_character_index=predicted,
                         correct=bool(predicted is not None and predicted == truth), output_available=predicted is not None))
    return pd.DataFrame(rows)


def bootstrap_mean(values, replicates, seed):
    """Subject bootstrap of a mean: fresh generator per call, percentile 95% interval."""
    v = np.asarray(values, float)
    if not len(v) or not np.isfinite(v).all():
        raise ValueError('Bootstrap needs finite per-subject values')
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(replicates, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_binomial(first_correct, second_correct):
    """Exact two-sided binomial test on discordant characters, as in v3; difference is second - first."""
    a = np.asarray(first_correct, bool)
    b = np.asarray(second_correct, bool)
    gains = int((b & ~a).sum())
    losses = int((a & ~b).sum())
    p = float(stats.binomtest(gains, gains + losses, .5).pvalue) if gains + losses else 1.
    return dict(characters=int(len(a)), second_only_correct=gains, first_only_correct=losses,
                accuracy_difference=float(b.mean() - a.mean()) if len(a) else np.nan, paired_exact_binomial_p=p)


# --- verdicts ----------------------------------------------------------------------------------

def interval_verdict(train_low, train_high, train_mean, test_mean, test_low, test_high):
    """T-group rule: only cells whose Train interval excludes 0 are judged."""
    if train_low <= 0 <= train_high:
        return 'not judged (Train interval includes 0)'
    if test_mean == 0:
        return 'not confirmed'
    if np.sign(test_mean) != np.sign(train_mean):
        return 'inconsistent'
    return 'replicates' if not (test_low <= 0 <= test_high) else 'not confirmed'


def binomial_verdict(train_difference, train_p, test_difference, test_p, alpha=.05):
    """V-group rule: only comparisons with Train p < alpha are judged."""
    if not train_p < alpha:
        return 'not judged (Train p >= 0.05)'
    if test_difference == 0:
        return 'not confirmed'
    if np.sign(test_difference) != np.sign(train_difference):
        return 'inconsistent'
    return 'replicates' if test_p < alpha else 'not confirmed'
