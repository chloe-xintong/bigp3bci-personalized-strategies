"""Post hoc Test scoring of the history-amount models (docs/test_history_amount_plan.md,
configs/test_history_amount.json), policy A and the static condition only, in two steps.

  check  Train only. Rebuild every saved policy-A history-amount model (SWLDA: every subset of the six
         history files, 2,550 models; EEGNet: 5 seeded subsets per H, 1,350 models), rescore its Train
         validation flashes and compare with the scores its run saved; record the SHA-256 of every model
         file. Never opens Test data.
  run    Needs --confirm-test-read and a passed check. Reads only the preprocessed SE003 static epochs and
         the policy-A scoring masks that the single Test run saved (outputs/test_evaluation_v1); no Test EDF
         is opened and nothing is preprocessed again. Before scoring, four models of that run are rebuilt
         and must reproduce its saved Test scores. Writes outputs/test_history_amount_v1 and refuses to
         overwrite it.

No model is fitted or tuned: every model uses only its own Train-derived parameters.
"""
from pathlib import Path
import os
for _thread_var in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_thread_var] = '1'
import argparse
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('_MNE_FAKE_HOME_DIR', str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from bigp3bci_data_policy import require_test_record
from bigp3bci_preprocessing import file_hash
from bigp3bci_swlda import window_features
from bigp3bci_test_evaluation import (EegnetScorer, load_eegnet, eegnet_training_parameters, compare_scores,
                                      flash_metrics, bootstrap_mean)
from run_test_evaluation import TrainData, ModelBank, build_scorer, apply_scorer, setup_devices, read_json


def cpu_only(cfg):
    """Deterministic torch on the CPU, where the policy-A EEGNet models (and the anchors) were trained."""
    if cfg['families']['eegnet']['device'] != 'cpu':
        raise ValueError('Policy-A EEGNet history-amount models are scored on the CPU')
    return dict(families={'eegnet': dict(kind='eegnet', device='cpu')})


def family_dir(cfg, family):
    return ROOT / cfg['families'][family]['models']


def swlda_jobs(cfg, subject):
    """Saved SWLDA history-amount models of one subject (H = 0, k = 0 has none)."""
    t = pd.read_csv(family_dir(cfg, 'swlda') / 'subset_results.csv', dtype={'subset_id': str})
    t = t[t.subject_id.eq(subject) & t.model_available.astype(bool)].reset_index(drop=True)
    t['path'] = [family_dir(cfg, 'swlda') / 'jobs' / subject / f'H{r.H}_k{r.k:02d}_{r.subset_id}.npz' for r in t.itertuples()]
    return t


def eegnet_jobs(cfg, subject):
    from run_eegnet_history_amount import job_name
    d = family_dir(cfg, 'eegnet')
    snapshot = read_json(d / 'config_snapshot.json')
    plan = pd.read_csv(family_dir(cfg, 'swlda') / 'eegnet_subset_plan.csv', dtype={'subset_id': str})
    rows = []
    for r in plan[plan.subject_id.eq(subject)].itertuples():
        for k in snapshot['k_values']:
            if r.H == 0 and k == 0:
                continue
            name = job_name(subject, int(r.H), int(r.seed), k)
            rows.append(dict(subject_id=subject, H=int(r.H), seed=int(r.seed), k=k, subset_id=r.subset_id,
                             name=name, json=d / 'jobs' / (name + '.json'), state=d / 'jobs' / (name + '.pt'),
                             flashes=d / 'jobs' / (name + '_flashes.csv')))
    return pd.DataFrame(rows), snapshot


def load_swlda(path):
    with np.load(path) as z:
        return (np.asarray(z['weights'], float), float(z['intercept']), z['validation_feature_rows'].astype(int),
                np.asarray(z['validation_scores'], float))


def swlda_scores(features, scorable, weights, intercept):
    ok = np.asarray(scorable, bool) & np.isfinite(features).all(axis=1)
    out = np.full(len(features), np.nan)
    out[ok] = features[ok] @ weights + intercept
    return out


def eegnet_scorer(train, snapshot, job, subject):
    """The EEGNet scorer with the standardizer of the model's own retained training epochs."""
    record = read_json(job.json)
    e, x = train.subject(subject)
    keep = e.would_keep.to_numpy(bool) & np.isfinite(x).all(axis=(1, 2))
    in_train = e.character_key.isin(record['training_character_keys']).to_numpy() & keep
    if int(in_train.sum()) != int(record['retained_training_epochs']):
        raise ValueError('Training epochs differ from the saved job: ' + job.name)
    mean, sd, _, _ = eegnet_training_parameters(x[in_train])
    return EegnetScorer(load_eegnet(job.state, snapshot['main_config']), mean, sd)


def check_inputs(cfg, train):
    """Both runs used policy A and the same window features as the Train source."""
    sw = read_json(family_dir(cfg, 'swlda') / 'config_snapshot.json')
    eg = read_json(family_dir(cfg, 'eegnet') / 'config_snapshot.json')
    if sw['protocol']['policy'] != cfg['policy'] or eg['policy'] != cfg['policy']:
        raise ValueError('History-amount models are not policy A')
    if sw.get('protocol', {}).get('soft_clip') or eg['main_config'].get('soft_clip'):
        raise ValueError('Policy-A models must not use the AT soft clip')
    if sw['features'] != train.features_cfg:
        raise ValueError('SWLDA window features differ from the Train source')


# --- step 1: reconstruction check (Train only) ---------------------------------------------------

def run_check(cfg, test_cfg, args):
    out = ROOT / cfg['outputs']['check']
    if out.exists():
        raise FileExistsError(f'{out} exists; choose a new directory')
    setup_devices(cpu_only(cfg))
    train = TrainData(test_cfg)
    check_inputs(cfg, train)
    manifest = pd.read_csv(family_dir(cfg, 'swlda') / 'validation_flash_manifest.csv')
    tolerance = cfg['reconstruction_tolerance']
    rows, files = [], []
    for subject in test_cfg['subjects']:
        # SWLDA: one validation set per subject, shared by every model.
        jobs = swlda_jobs(cfg, subject)
        if len(jobs) != 255:
            raise ValueError(f'{subject}: expected 255 SWLDA models, found {len(jobs)}')
        frame = None
        for r in jobs.itertuples():
            if file_hash(r.path) != r.npz_sha256:
                raise ValueError('SWLDA model changed: ' + str(r.path))
            weights, intercept, val_rows, saved = load_swlda(r.path)
            if frame is None:
                frame = manifest.set_index('feature_row').loc[val_rows].reset_index()
                epochs_v, fs = train.raw_epochs(frame)
                features, _ = window_features(epochs_v, fs, train.features_cfg)
                rows_ref = val_rows
            elif not np.array_equal(val_rows, rows_ref):
                raise ValueError('Validation rows differ between models: ' + subject)
            recomputed = swlda_scores(features, frame.would_keep.to_numpy(bool), weights, intercept)
            result = compare_scores(recomputed, saved, tolerance)
            rows.append(dict(family='swlda', subject_id=subject, H=r.H, k=r.k, subset_id=r.subset_id, seed=-1, **result))
            files.append(dict(family='swlda', path=r.path.relative_to(ROOT).as_posix(), sha256=r.npz_sha256))
        # EEGNet: validation flashes as each job saved them.
        jobs, snapshot = eegnet_jobs(cfg, subject)
        if len(jobs) != 135:
            raise ValueError(f'{subject}: expected 135 EEGNet models, found {len(jobs)}')
        frame = None
        for job in jobs.itertuples():
            flashes = pd.read_csv(job.flashes)
            if frame is None:
                frame = flashes[['edf_name', 'event_index', 'would_keep']].reset_index(drop=True)
                epochs_v, _ = train.raw_epochs(frame)
            elif not (flashes.edf_name.equals(frame.edf_name) and flashes.event_index.equals(frame.event_index)):
                raise ValueError('Validation flashes differ between jobs: ' + subject)
            scorer = eegnet_scorer(train, snapshot, job, subject)
            recomputed = scorer.score(epochs_v, frame.would_keep.to_numpy(bool))
            result = compare_scores(recomputed, flashes.probability.to_numpy(float), tolerance)
            rows.append(dict(family='eegnet', subject_id=subject, H=job.H, k=job.k, subset_id=job.subset_id,
                             seed=job.seed, **result))
            for path in (job.json, job.state):
                files.append(dict(family='eegnet', path=Path(path).relative_to(ROOT).as_posix(), sha256=file_hash(path)))
        done = [r for r in rows if r['subject_id'] == subject]
        print(subject, f'{sum(r["passed"] for r in done)}/{len(done)} pass,',
              'max|d| = %.2e' % max(r['max_abs_difference'] for r in done), flush=True)
    out.mkdir(parents=True)
    report = pd.DataFrame(rows)
    report.to_csv(out / 'reconstruction.csv', index=False)
    pd.DataFrame(files).to_csv(out / 'model_manifest.csv', index=False)
    (out / 'completion.json').write_text(json.dumps(dict(
        models=len(report), passed=int(report.passed.sum()), all_passed=bool(report.passed.all()),
        max_abs_difference=float(report.max_abs_difference.max()), model_files=len(files), used_test=False),
        indent=2), encoding='utf-8')
    print(f'{int(report.passed.sum())}/{len(report)} models reproduce their saved validation scores')
    if not report.passed.all():
        raise SystemExit('Reconstruction check failed: do not read Test')


# --- step 2: the post hoc Test scoring ------------------------------------------------------------

def check_ready(cfg, args):
    if args.confirm_test_read is not True:
        raise PermissionError('Scoring on Test needs --confirm-test-read')
    check = ROOT / cfg['outputs']['check']
    if not (check / 'completion.json').exists() or not read_json(check / 'completion.json')['all_passed']:
        raise ValueError('Run and pass the reconstruction check first')
    manifest = pd.read_csv(check / 'model_manifest.csv')
    changed = [p for p, h in zip(manifest.path, manifest.sha256) if file_hash(ROOT / p) != h]
    if changed:
        raise ValueError(f'Model files changed since the check: {changed[:5]}')


def saved_test_epochs(cfg, test_cfg, first, subject, args, inventory, channels):
    """Rows, labels, policy-A masks and filtered epochs (volts) of one subject, as the first run saved them."""
    condition = cfg['condition']
    with np.load(first / 'scores' / f'{subject}_{condition}.npz') as z:
        names = z['models'].tolist()
        scores = z['scores']
        edf = z['edf_name'].astype(str)
        event = z['event_index'].astype(int)
        labels = z['labels'].astype(float)
    epochs, fs = np.empty((len(edf), len(channels), 205)), set()
    for name in sorted(set(edf)):
        folder = first / 'preprocessing' / condition / Path(name).stem
        record = read_json(folder / 'processing_record.json')
        require_test_record(record, condition, confirm=args.confirm_test_read)
        frozen = inventory[inventory.edf_name.eq(name) & inventory.condition.eq(condition)]
        if len(frozen) != 1 or record['source_sha256_after'] != frozen.sha256.iloc[0]:
            raise ValueError('Saved Test preprocessing does not match the frozen inventory: ' + name)
        with np.load(folder / 'epochs_all.npz') as saved:
            if saved['channels'].tolist() != channels:
                raise ValueError('Epoch channel order differs: ' + name)
            position = {int(v): i for i, v in enumerate(saved['event_index'])}
            rows = np.flatnonzero(edf == name)
            epochs[rows] = saved['eeg_v'][[position[int(v)] for v in event[rows]]].astype(float)
            fs.add(float(saved['sfreq']))
    if len(fs) != 1:
        raise ValueError('Sampling rates differ')
    return names, scores, labels, epochs, fs.pop()


def macro(frame, column, s):
    mean, low, high = bootstrap_mean(frame[column], s['replicates'], s['seed'])
    return mean, low, high


def summarize(cfg, models, subjects, out):
    s = cfg['statistics']
    sw = models[models.family.eq('swlda')]
    eg = models[models.family.eq('eegnet')]
    swlda_all = sw.groupby(['subject_id', 'H', 'k']).flash_roc_auc.mean().rename('swlda_all_subsets_flash_roc_auc')
    matched = eg[['subject_id', 'H', 'k', 'seed', 'subset_id']].merge(
        sw[['subject_id', 'H', 'k', 'subset_id', 'flash_roc_auc']], on=['subject_id', 'H', 'k', 'subset_id'],
        how='left', validate='many_to_one')
    if matched.flash_roc_auc.isna().any():
        raise ValueError('An EEGNet subset has no SWLDA model')
    subject = eg.groupby(['subject_id', 'H', 'k']).agg(
        models=('seed', 'size'), flash_roc_auc=('flash_roc_auc', 'mean'),
        weighted_log_loss=('weighted_log_loss', 'mean')).join(
        matched.groupby(['subject_id', 'H', 'k']).flash_roc_auc.mean().rename('swlda_matched_flash_roc_auc')).join(
        swlda_all).reset_index()
    subject['history_characters'] = 6 * subject.H
    subject.to_csv(out / 'subject_results.csv', index=False)
    overall, paired = [], []
    wide = subject.set_index(['subject_id', 'H', 'k'])
    for (h, k), g in subject.groupby(['H', 'k']):
        g = g.set_index('subject_id').reindex(subjects)
        row = dict(H=h, k=k, history_characters=6 * h, subjects=len(g))
        for metric in ['flash_roc_auc', 'weighted_log_loss', 'swlda_matched_flash_roc_auc', 'swlda_all_subsets_flash_roc_auc']:
            row[f'macro_{metric}'], row[f'{metric}_ci_low'], row[f'{metric}_ci_high'] = macro(g, metric, s)
        overall.append(row)

        def add(comparison, d):
            mean, low, high = bootstrap_mean(d, s['replicates'], s['seed'])
            paired.append(dict(comparison=comparison, H=h, k=k, metric='flash_roc_auc', subjects=len(d),
                               mean_difference=mean, ci_low=low, ci_high=high, subjects_positive=int((d > 0).sum())))

        add('EEGNet - SWLDA (same subsets)', g.flash_roc_auc - g.swlda_matched_flash_roc_auc)
        if h > 0 and k > 0:
            base = wide.xs((0, k), level=('H', 'k')).reindex(subjects)
            add('EEGNet H - H0 (current only)', g.flash_roc_auc - base.flash_roc_auc)
            add('SWLDA H - H0 (all subsets)', g.swlda_all_subsets_flash_roc_auc - base.swlda_all_subsets_flash_roc_auc)
    pd.DataFrame(overall).to_csv(out / 'overall_results.csv', index=False)
    pd.DataFrame(paired).to_csv(out / 'paired_differences.csv', index=False)
    return pd.DataFrame(overall)


def run_test(cfg, test_cfg, args):
    check_ready(cfg, args)
    out = ROOT / cfg['outputs']['test']
    if out.exists():
        raise FileExistsError(f'{out} exists; the post hoc Test scoring is not repeated or overwritten')
    first = ROOT / cfg['first_test_run']
    if not read_json(first / 'completion.json')['used_test']:
        raise ValueError('The first Test run is incomplete')
    inventory = pd.read_csv(ROOT / test_cfg['outputs']['inventory'], keep_default_na=False)
    inventory = inventory[inventory.files.astype(int).eq(1)]
    setup_devices(cpu_only(cfg))
    train = TrainData(test_cfg)
    check_inputs(cfg, train)
    bank = ModelBank(test_cfg, train)
    tolerance = cfg['reconstruction_tolerance']
    out.mkdir(parents=True)
    rows, anchors = [], []
    for subject in test_cfg['subjects']:
        names, saved, labels, epochs, fs = saved_test_epochs(cfg, test_cfg, first, subject, args, inventory, train.channels)
        masks = {family: np.isfinite(saved[:, names.index(column)]) for family, column in
                 [('swlda', cfg['first_test_columns']['swlda_mask']), ('eegnet', cfg['first_test_columns']['eegnet_mask'])]}
        # The saved epochs and masks must reproduce the first run's scores before anything new is scored.
        for family, scheme, k, seed in cfg['anchor_models']:
            scorer = build_scorer(bank, family, subject, scheme, k, seed)
            mask = masks['swlda' if family.startswith('swlda') else 'eegnet']
            recomputed = apply_scorer(scorer, epochs, fs, train.features_cfg, mask)
            result = compare_scores(recomputed, saved[:, names.index(f'{family}|{scheme}|{k}|{seed}')], tolerance)
            anchors.append(dict(subject_id=subject, family=family, scheme=scheme, k=k, seed=seed, **result))
            if not result['passed']:
                raise ValueError(f'{subject}: {family} {scheme} k={k} does not reproduce the first Test run')
        features, _ = window_features(epochs, fs, train.features_cfg)
        for r in swlda_jobs(cfg, subject).itertuples():
            weights, intercept, _, _ = load_swlda(r.path)
            m = flash_metrics(labels, swlda_scores(features, masks['swlda'], weights, intercept))
            rows.append(dict(family='swlda', subject_id=subject, H=r.H, k=r.k, subset_id=r.subset_id, seed=-1, **m))
        jobs, snapshot = eegnet_jobs(cfg, subject)
        for job in jobs.itertuples():
            p = eegnet_scorer(train, snapshot, job, subject).score(epochs, masks['eegnet'])
            m = flash_metrics(labels, p, p)
            rows.append(dict(family='eegnet', subject_id=subject, H=job.H, k=job.k, subset_id=job.subset_id,
                             seed=job.seed, **m))
        print(subject, len(labels), 'flashes; anchors reproduce; scored', len(rows), 'models so far', flush=True)
    models = pd.DataFrame(rows)
    models.to_csv(out / 'model_results.csv', index=False)
    pd.DataFrame(anchors).to_csv(out / 'anchor_check.csv', index=False)
    overall = summarize(cfg, models, test_cfg['subjects'], out)
    (out / 'completion.json').write_text(json.dumps(dict(
        used_test=True, post_hoc=True, second_use_of_test=True, condition=cfg['condition'], policy=cfg['policy'],
        session=test_cfg['session'], opened_test_edf=False, source=cfg['first_test_run'] + ' (saved preprocessed epochs)',
        subjects=test_cfg['subjects'], swlda_models=int(models.family.eq('swlda').sum()),
        eegnet_models=int(models.family.eq('eegnet').sum()), anchors_reproduced=len(anchors), fitted_on_test=False),
        indent=2), encoding='utf-8')
    print(overall[['H', 'k', 'macro_flash_roc_auc', 'macro_swlda_matched_flash_roc_auc',
                   'macro_swlda_all_subsets_flash_roc_auc']].to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=['check', 'run'])
    parser.add_argument('--config', default='configs/test_history_amount.json')
    parser.add_argument('--confirm-test-read', action='store_true',
                        help='Required for run: it reads the saved SE003 Test epochs')
    args = parser.parse_args()
    cfg = read_json(ROOT / args.config)
    test_cfg = read_json(ROOT / cfg['first_test_config'])
    if args.step == 'check':
        if args.confirm_test_read:
            raise ValueError('The check step is Train only; do not pass --confirm-test-read')
        run_check(cfg, test_cfg, args)
    else:
        run_test(cfg, test_cfg, args)


if __name__ == '__main__':
    main()
