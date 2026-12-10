"""EEGNet calibration budget under docs/eegnet_protocol.md; last six SE003 Train characters are fixed validation.

Uses the same Train epochs, policy-A retention, character splits and validation
characters as the SWLDA calibration budget. Each (subject, scheme, k, seed) job is
saved on completion, so the run can be split across processes (--subjects) and
resumed; the summary is written once every job exists.
"""
from pathlib import Path
import os
for _thread_var in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_thread_var] = '1'
import argparse
import json
import sys
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('_MNE_FAKE_HOME_DIR', str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
import torch
from bigp3bci_data_policy import require_train_record
from bigp3bci_calibration_budget import make_plan, training_keys
from bigp3bci_preprocessing import file_hash
from bigp3bci_swlda import window_features, decode_character
from bigp3bci_eegnet import (set_determinism, inner_folds, channel_standardizer, standardize,
                             train_network, predict_proba, select_epoch_count, evaluate_scores)
from bigp3bci_feature_variants import check_soft_clip_config, soft_clip_params, soft_clip_record, soft_clip

LABELS = {'non-target': 0, 'target': 1}


def job_list(cfg, seeds):
    return [(scheme, k, seed) for scheme, ks in cfg['schemes'].items() for k in ks for seed in seeds]


def job_name(subject, scheme, k, seed):
    return f'{subject}_{scheme}_k{k:02d}_seed{seed}'


def load_source(cfg):
    source = ROOT / cfg['source_experiment']
    source_cfg = json.loads((source / 'config_snapshot.json').read_text())
    implementation = json.loads((source / 'implementation_record.json').read_text())
    if implementation['used_final_test_data']:
        raise ValueError('Source experiment is not Train-only')
    manifest = pd.read_csv(ROOT / source_cfg['input_manifest'])
    folders = {}
    for r in manifest.itertuples():
        record_path = ROOT / r.results_path / 'processing_record.json'
        require_train_record(json.loads(record_path.read_text()))
        if file_hash(record_path) != r.source_record_sha256:
            raise ValueError('Cached preprocessing record changed')
        folders[r.edf_name] = ROOT / r.results_path
    trials = pd.read_csv(source / 'character_split.csv')
    cols = ['edf_name', 'event_index', 'feature_row', 'character_key', 'subject_id', 'session_id', 'split', 'policy',
            'would_keep', 'decision_data_available', 'label', 'onset_sample', 'epoch_stop_sample_exclusive',
            'policy_decision_seconds']
    epochs = pd.read_csv(source / 'epoch_scores.csv', usecols=cols, low_memory=False)
    epochs = epochs[epochs.policy.eq(cfg['policy'])].copy()
    if not epochs.split.eq('Train').all() or not epochs.feature_row.is_unique:
        raise ValueError('Expected unique Train epochs for the predefined policy')
    with np.load(source / 'features_and_membership.npz') as cache:
        features = cache['features_uv']
        flashed = cache['flashed']
    provenance = {name: file_hash(source / name) for name in
                  ['config_snapshot.json', 'character_split.csv', 'epoch_scores.csv', 'epoch_split.csv',
                   'features_and_membership.npz', 'input_provenance.csv']}
    return source, source_cfg, folders, trials, epochs, features, flashed, provenance


def load_subject_epochs(e, folders, source_cfg, features):
    """Raw filtered epochs (µV) aligned to e's rows; checked against v3's saved window features."""
    channels = source_cfg['features']['channels']
    x = np.empty((len(e), len(channels), 205), np.float32)
    position = {row: i for i, row in enumerate(e.feature_row.to_numpy(int))}
    for edf, rows in e.groupby('edf_name', sort=True):
        rows = rows.sort_values('feature_row')
        with np.load(folders[edf] / 'epochs_all.npz') as saved:
            if saved['channels'].tolist() != channels:
                raise ValueError('Epoch channel order differs')
            if not np.array_equal(saved['event_index'], rows.event_index.to_numpy()):
                raise ValueError('Epoch/event ID mismatch: ' + edf)
            eeg = saved['eeg_v'].astype(float)
            recomputed, _ = window_features(eeg, float(saved['sfreq']), source_cfg['features'])
        saved_features = features[rows.feature_row.to_numpy(int)]
        both = np.isfinite(recomputed) & np.isfinite(saved_features)
        if not np.array_equal(np.isfinite(recomputed), np.isfinite(saved_features)) or \
                not np.allclose(recomputed[both], saved_features[both], rtol=0, atol=1e-9):
            raise ValueError('Raw epochs do not reproduce the SWLDA features: ' + edf)
        x[[position[r] for r in rows.feature_row.to_numpy(int)]] = (eeg * 1e6).astype(np.float32)
    return x


def prepare_inputs(x_fit, x_apply, clip, channels):
    """Optional AT soft clip, then per-channel standardization; both fitted on x_fit only.

    Returns (standardized x_fit, list of standardized x_apply arrays, soft-clip record or None).
    With clip=None (policy A) this is exactly channel_standardizer + standardize.
    """
    record = None
    if clip is not None:
        center, scale = soft_clip_params(x_fit, clip)
        record = soft_clip_record(center, scale, x_fit, channels)
        x_fit = soft_clip(x_fit, center, scale)
        x_apply = [soft_clip(a, center, scale) for a in x_apply]
    mean, sd = channel_standardizer(x_fit)
    return standardize(x_fit, mean, sd), [standardize(a, mean, sd) for a in x_apply], record


def check_no_overlap(e, plan, trials):
    val = e[e.character_key.isin(plan['validation'])]
    pool = e[e.character_key.isin(plan['calibration'])]
    for edf, v in val.groupby('edf_name'):
        c = pool[pool.edf_name.eq(edf)]
        if len(c):
            if c.epoch_stop_sample_exclusive.max() > v.onset_sample.min():
                raise ValueError('Shared calibration/validation samples')
            fs = float(trials[trials.edf_name.eq(edf)].sampling_hz.iloc[0])
            if c.policy_decision_seconds.max() >= v.onset_sample.min() / fs:
                raise ValueError('Training policy consumes validation samples')


def run_job(subject, scheme, k, seed, e, x, plan, session_of, trials, flashed, source_cfg, cfg, device='cpu'):
    keys = training_keys(plan, scheme, k)
    if set(keys) & set(plan['validation']):
        raise ValueError('Held-out outcomes in fitting')
    finite = np.isfinite(x).all(axis=(1, 2))
    y_all = e.label.map(LABELS).to_numpy(int)
    keep = e.would_keep.to_numpy(bool) & finite
    in_train = e.character_key.isin(keys).to_numpy() & keep
    folds = inner_folds(keys, session_of, cfg['stopping']['inner_folds'])
    fold_of_row = e.character_key.map(folds).to_numpy()
    s = cfg['stopping']
    clip = check_soft_clip_config(cfg.get('soft_clip'))
    channels = source_cfg['features']['channels']
    fold_rows, fold_clips = [], []
    start = time.perf_counter()
    for f in range(s['inner_folds']):
        held = in_train & (fold_of_row == f)
        fit = in_train & (fold_of_row != f)
        x_fit, (x_held,), clip_record = prepare_inputs(x[fit], [x[held]], clip, channels)
        _, history, best = train_network(x_fit, y_all[fit], cfg, seed, s['max_epochs'],
                                         monitor=(x_held, y_all[held]), device=device)
        fold_clips.append(clip_record)
        h = pd.DataFrame(history).set_index('epoch')
        fold_rows.append(dict(fold=f, fit_characters=int(sum(v != f for v in folds.values())),
                              held_characters=int(sum(v == f for v in folds.values())),
                              fit_flashes=int(fit.sum()), held_flashes=int(held.sum()),
                              held_target_flashes=int(y_all[held].sum()), epochs_run=int(h.index.max()),
                              best_epoch=int(best), best_held_weighted_log_loss=float(h.loc[best, 'held_weighted_log_loss']),
                              held_flash_roc_auc_at_best=float(h.loc[best, 'held_flash_roc_auc']),
                              stopped_early=bool(h.index.max() < s['max_epochs'])))
    epochs_e = select_epoch_count([r['best_epoch'] for r in fold_rows])
    # Single evaluation on the fixed validation characters; rejected flashes get no score.
    is_val = e.character_key.isin(plan['validation']).to_numpy()
    scored = keep[is_val]
    x_train, (x_val,), final_clip = prepare_inputs(x[in_train], [x[is_val][scored]], clip, channels)
    model, history, _ = train_network(x_train, y_all[in_train], cfg, seed, epochs_e, device=device)
    train_seconds = time.perf_counter() - start
    val = e[is_val].copy()
    p = np.full(len(val), np.nan)
    p[scored] = predict_proba(model, x_val)
    val['probability'] = p
    metrics = evaluate_scores(y_all[is_val], p)
    characters = []
    for key in plan['validation']:
        g = val[val.character_key.eq(key)]
        trial = trials[trials.character_key.eq(key)].iloc[0]
        result = decode_character(g.probability.to_numpy(float), flashed[g.feature_row.to_numpy(int)],
                                  source_cfg['character_evidence'])
        predicted = result['predicted_index'] if g.decision_data_available.all() else None
        characters.append(dict(character_key=key, true_character_index=int(trial.true_character_index),
                               predicted_character_index=None if predicted is None else int(predicted),
                               correct=bool(predicted is not None and predicted == trial.true_character_index),
                               output_available=predicted is not None, n_scored=int(result['n_scored'])))
    summary = dict(subject_id=subject, scheme=scheme, k=k, seed=seed, training_characters=len(keys),
                   history_characters=sum(key in set(plan['history']) for key in keys),
                   current_calibration_characters=sum(key in set(plan['calibration']) for key in keys),
                   retained_training_epochs=int(in_train.sum()), training_target_epochs=int(y_all[in_train].sum()),
                   epoch_count_E=epochs_e, inner_folds=fold_rows,
                   flash_roc_auc=metrics['flash_roc_auc'], weighted_log_loss=metrics['weighted_log_loss'],
                   validation_flashes=int(len(val)), scored_validation_flashes=int(scored.sum()),
                   correct_characters=sum(c['correct'] for c in characters), validation_characters=len(characters),
                   no_output_characters=sum(not c['output_available'] for c in characters),
                   characters=characters, train_seconds=train_seconds, validation_in_fit=False)
    if clip is not None:
        summary['soft_clip'] = dict(unit='microvolt', final=final_clip, inner_folds=fold_clips)
    flash_table = val[['edf_name', 'event_index', 'feature_row', 'character_key', 'label', 'would_keep', 'probability']]
    return summary, model, flash_table, pd.DataFrame(history)


def soft_clip_table(jobs_dir, keys):
    """One row per (job, model part, channel) from the saved job records; empty for policy A."""
    rows = []
    for path in sorted(Path(jobs_dir).glob('*.json')):
        r = json.loads(path.read_text())
        if 'soft_clip' not in r:
            continue
        ident = {k: r[k] for k in keys}
        parts = [('final', r['soft_clip']['final'])] + [(f'inner_fold_{f}', c) for f, c in enumerate(r['soft_clip']['inner_folds'])]
        for part, channels in parts:
            rows.extend(dict(ident, part=part, unit=r['soft_clip']['unit'], **c) for c in channels)
    return pd.DataFrame(rows)


def bootstrap_mean(values, cfg):
    v = np.asarray(values, float)
    rng = np.random.default_rng(cfg['statistics']['seed'])
    idx = rng.integers(0, len(v), size=(cfg['statistics']['replicates'], len(v)))
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(out, cfg, subjects):
    rows = []
    for path in sorted((out / 'jobs').glob('*.json')):
        r = json.loads(path.read_text())
        rows.append({k: v for k, v in r.items() if k not in ('inner_folds', 'characters', 'soft_clip')})
    seeds = pd.DataFrame(rows)
    seeds['accuracy'] = seeds.correct_characters / seeds.validation_characters
    seeds.to_csv(out / 'seed_results.csv', index=False)
    subject = seeds.groupby(['subject_id', 'scheme', 'k'], sort=False).agg(
        seeds=('seed', 'size'), flash_roc_auc=('flash_roc_auc', 'mean'), weighted_log_loss=('weighted_log_loss', 'mean'),
        accuracy=('accuracy', 'mean'), correct_characters_mean=('correct_characters', 'mean'),
        epoch_count_E_median=('epoch_count_E', 'median')).reset_index()
    subject.to_csv(out / 'subject_results.csv', index=False)
    overall = []
    for (scheme, k), g in subject.groupby(['scheme', 'k'], sort=False):
        row = dict(scheme=scheme, k=k, subjects=len(g))
        for metric in ['flash_roc_auc', 'weighted_log_loss', 'accuracy']:
            m, lo, hi = bootstrap_mean(g[metric], cfg)
            row.update({f'macro_{metric}': m, f'{metric}_ci_low': lo, f'{metric}_ci_high': hi})
        overall.append(row)
    pd.DataFrame(overall).to_csv(out / 'overall_results.csv', index=False)
    # Within-subject paired differences.
    swlda_dir = ROOT / cfg['swlda_comparison']
    sw = pd.read_csv(swlda_dir / 'subject_results.csv')[['subject_id', 'scheme', 'k', 'flash_roc_auc', 'accuracy']]
    # SWLDA log-loss exists only where the experiment ran its training-only probability calibration
    # (not for the AT SWLDA runs); without it, EEGNet - SWLDA is reported for AUC and accuracy only.
    sw_ll_path = swlda_dir / 'weighted_logloss' / 'subject_metrics.csv'
    sw_metrics = ['flash_roc_auc', 'weighted_log_loss', 'accuracy']
    if sw_ll_path.exists():
        sw_ll = pd.read_csv(sw_ll_path)[['subject_id', 'scheme', 'k', 'weighted_log_loss']]
        sw = sw.merge(sw_ll, on=['subject_id', 'scheme', 'k'], validate='one_to_one')
    else:
        sw_metrics.remove('weighted_log_loss')
    paired = []
    merged = subject.merge(sw, on=['subject_id', 'scheme', 'k'], suffixes=('_eegnet', '_swlda'), validate='one_to_one')
    for (scheme, k), g in merged.groupby(['scheme', 'k'], sort=False):
        for metric in sw_metrics:
            d = g[f'{metric}_eegnet'] - g[f'{metric}_swlda']
            m, lo, hi = bootstrap_mean(d, cfg)
            paired.append(dict(comparison='EEGNet - SWLDA', scheme=scheme, k=k, metric=metric, subjects=len(d),
                               mean_difference=m, ci_low=lo, ci_high=hi, subjects_positive=int((d > 0).sum())))
    wide = subject.pivot(index='subject_id', columns=['scheme', 'k'])
    for k in sorted(set(cfg['schemes']['current_only']) & set(cfg['schemes']['history_plus_current'])):
        for metric in ['flash_roc_auc', 'weighted_log_loss', 'accuracy']:
            d = wide[(metric, 'history_plus_current', k)] - wide[(metric, 'current_only', k)]
            m, lo, hi = bootstrap_mean(d, cfg)
            paired.append(dict(comparison='EEGNet history_plus_current - current_only', scheme='', k=k, metric=metric,
                               subjects=len(d), mean_difference=m, ci_low=lo, ci_high=hi,
                               subjects_positive=int((d > 0).sum())))
    pd.DataFrame(paired).to_csv(out / 'paired_differences.csv', index=False)
    folds = []
    for path in sorted((out / 'jobs').glob('*.json')):
        r = json.loads(path.read_text())
        folds.extend(dict(subject_id=r['subject_id'], scheme=r['scheme'], k=r['k'], seed=r['seed'], **f) for f in r['inner_folds'])
    pd.DataFrame(folds).to_csv(out / 'inner_fold_results.csv', index=False)
    clips = soft_clip_table(out / 'jobs', ['subject_id', 'scheme', 'k', 'seed'])
    if len(clips):
        clips.to_csv(out / 'soft_clip_parameters.csv', index=False)
    device = cfg['determinism'].get('device', 'cpu')
    (out / 'completion.json').write_text(json.dumps(dict(
        subjects=subjects, jobs=len(seeds), used_test=False, used_gpu=device == 'cuda', device=device,
        soft_clip=cfg.get('soft_clip') is not None,
        validation_characters_never_used_for_selection=True, primary_metric='macro_subject_flash_roc_auc',
        torch_version=torch.__version__), indent=2), encoding='utf-8')
    print(pd.DataFrame(overall).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/eegnet_calibration_budget.json')
    parser.add_argument('--output', default='outputs/eegnet_calibration_budget_v1')
    parser.add_argument('--subjects', nargs='+', help='Run only these subjects (several processes can share an output)')
    parser.add_argument('--seeds', nargs='+', type=int, help='Smoke check only; use a separate output directory')
    args = parser.parse_args()
    cfg = json.loads((ROOT / args.config).read_text())
    if cfg['validation_source'] != 'SE003/Train/last6_characters' or cfg['policy'] != 'A':
        raise ValueError('Only frozen policy A and last-six Train validation are allowed')
    seeds = sorted(set(args.seeds)) if args.seeds is not None else cfg['seeds']
    check_soft_clip_config(cfg.get('soft_clip'))
    device = set_determinism(cfg['determinism']['torch_num_threads'], cfg['determinism'].get('device', 'cpu'))
    source, source_cfg, folders, trials, epochs, features, flashed, provenance = load_source(cfg)
    all_subjects = sorted(trials.subject_id.unique().tolist())
    subjects = sorted(args.subjects or all_subjects)
    if not set(subjects) <= set(all_subjects):
        raise ValueError('Unknown subject')
    out = ROOT / args.output
    (out / 'jobs').mkdir(parents=True, exist_ok=True)
    resolved = dict(cfg, seeds=seeds, source_provenance=provenance, torch_version=torch.__version__,
                    eegnet_implementation_sha256=file_hash(ROOT / 'src/bigp3bci_eegnet.py'),
                    runner_sha256=file_hash(Path(__file__)))
    if device.type == 'cuda':
        resolved['cuda_device_name'] = torch.cuda.get_device_name(device)
    if cfg.get('soft_clip') is not None:
        resolved['feature_variants_sha256'] = file_hash(ROOT / 'src/bigp3bci_feature_variants.py')
    snapshot = out / 'config_snapshot.json'
    try:
        with open(snapshot, 'x', encoding='utf-8') as handle:
            json.dump(resolved, handle, indent=2)
    except FileExistsError:
        if json.loads(snapshot.read_text()) != json.loads(json.dumps(resolved)):
            raise ValueError('Output directory holds a different configuration or code; choose a new --output')
    for subject in subjects:
        plan = make_plan(trials[trials.subject_id.eq(subject)], cfg['history_sessions'], cfg['current_session'])
        if len(plan['calibration']) != 12 or len(plan['validation']) != 6:
            raise ValueError('Expected 12 calibration and 6 validation characters')
        pending = [j for j in job_list(cfg, seeds) if not (out / 'jobs' / (job_name(subject, *j) + '.json')).exists()]
        if not pending:
            print(subject, 'all jobs done', flush=True)
            continue
        e = epochs[epochs.subject_id.eq(subject)].sort_values('feature_row').reset_index(drop=True)
        check_no_overlap(e, plan, trials)
        x = load_subject_epochs(e, folders, source_cfg, features)
        session_of = dict(zip(trials.character_key, trials.session_id))
        for scheme, k, seed in pending:
            name = job_name(subject, scheme, k, seed)
            summary, model, flash_table, history = run_job(subject, scheme, k, seed, e, x, plan, session_of,
                                                           trials, flashed, source_cfg, cfg, device)
            torch.save(model.to('cpu').state_dict(), out / 'jobs' / (name + '.pt'))
            flash_table.to_csv(out / 'jobs' / (name + '_flashes.csv'), index=False)
            history.to_csv(out / 'jobs' / (name + '_final_history.csv'), index=False)
            (out / 'jobs' / (name + '.json')).write_text(json.dumps(summary, indent=2), encoding='utf-8')
            print(f"{name} E={summary['epoch_count_E']} folds={[f['best_epoch'] for f in summary['inner_folds']]} "
                  f"auc={summary['flash_roc_auc']:.3f} correct={summary['correct_characters']}/6 "
                  f"{summary['train_seconds']:.0f}s", flush=True)
    assert all(file_hash(source / name) == digest for name, digest in provenance.items())
    expected = {job_name(s, *j) for s in all_subjects for j in job_list(cfg, seeds)}
    done = {p.stem for p in (out / 'jobs').glob('*.json')}
    if expected <= done:
        summarize(out, cfg, all_subjects)
    else:
        print(f'{len(expected - done)} jobs remain; summary is written when all are done', flush=True)


if __name__ == '__main__':
    main()
