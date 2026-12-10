"""Final Test evaluation (docs/test_evaluation_plan.md, configs/test_evaluation.json), in three steps.

  check      Train only. Rebuild every saved model, rescore its Train validation flashes and compare
             with the scores its run saved; write the model manifest (SHA-256 of every file used).
             Never opens a Test file.
  inventory  State channels only (no EEG samples decoded) of the allowed SE003 Test EDFs (static and
             dyn conditions); writes the frozen inventory. Needs --confirm-test-read.
  run        The single Test run. Needs --confirm-test-read, a passed check, and an unchanged model
             manifest and inventory. Writes outputs/test_evaluation_v1 and refuses to overwrite it.

No model is fitted or tuned. Test data never set a parameter: preprocessing, policies and the blink
detector use their frozen settings, and every model uses only its own Train-derived parameters.
"""
from pathlib import Path
import os
for _thread_var in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_thread_var] = '1'
import argparse
import io
import json
import re
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('_MNE_FAKE_HOME_DIR', str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from bigp3bci_data_policy import test_edf_paths, require_test_record, require_train_record
from bigp3bci_preprocessing import file_hash
from bigp3bci_calibration_budget import make_plan, training_keys
from bigp3bci_feature_variants import check_soft_clip_config
from bigp3bci_test_evaluation import (CELLS, LABELS, cell_name, load_linear_swlda, load_eegnet, EegnetScorer,
                                      eegnet_training_parameters, compare_scores, character_table, flash_metrics,
                                      character_accuracy, bootstrap_mean, paired_binomial, interval_verdict,
                                      binomial_verdict)

STATE_CHANNELS = ['StimulusBegin', 'StimulusType', 'StimulusCode', 'CurrentTarget', 'SelectedTarget']


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_new(path, frame):
    """Write a CSV that must not exist yet (frozen files are never overwritten)."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'{path} exists; frozen files are not overwritten')
    frame.to_csv(path, index=False)


# --- Train side (models and their own training data) --------------------------------------------

class TrainData:
    """Policy-A Train epochs of the v3 source, as the EEGNet runner loads them."""

    def __init__(self, cfg):
        from run_eegnet_calibration_budget import load_source
        eegnet_cfg = read_json(ROOT / cfg['families']['eegnet_a']['models'] / 'config_snapshot.json')
        (self.source, self.source_cfg, self.folders, self.trials, self.epochs, self.features,
         self.flashed, self.provenance) = load_source(eegnet_cfg)
        self.features_cfg = self.source_cfg['features']
        self.channels = self.features_cfg['channels']
        self._subject = {}

    def subject(self, subject):
        """(policy-A epoch rows sorted by feature_row, µV float32 epochs) for one subject."""
        if subject not in self._subject:
            from run_eegnet_calibration_budget import load_subject_epochs
            e = self.epochs[self.epochs.subject_id.eq(subject)].sort_values('feature_row').reset_index(drop=True)
            self._subject = {subject: (e, load_subject_epochs(e, self.folders, self.source_cfg, self.features))}
        return self._subject[subject]

    def raw_epochs(self, rows):
        """Filtered Train epochs (volts) for rows with edf_name and event_index, in row order."""
        out, fs = None, None
        for edf, g in rows.groupby('edf_name', sort=True):
            folder = self.folders[edf]
            require_train_record(read_json(folder / 'processing_record.json'))
            with np.load(folder / 'epochs_all.npz') as saved:
                if saved['channels'].tolist() != self.channels:
                    raise ValueError('Epoch channel order differs: ' + edf)
                position = {int(v): i for i, v in enumerate(saved['event_index'])}
                eeg = saved['eeg_v'][[position[int(v)] for v in g.event_index]].astype(float)
                rate = float(saved['sfreq'])
            if fs is not None and rate != fs:
                raise ValueError('Sampling rates differ')
            fs = rate
            if out is None:
                out = np.empty((len(rows),) + eeg.shape[1:])
            out[rows.index.get_indexer(g.index)] = eeg
        return out, fs


class ModelBank:
    """Builds the scorer of every saved model; records each file it reads for the manifest."""

    def __init__(self, cfg, train):
        self.cfg, self.train = cfg, train
        self.files = {}
        self._clip_tables = {}

    def _use(self, family, path):
        path = Path(path)
        self.files[str(path.relative_to(ROOT).as_posix())] = family
        return path

    def swlda_budget(self, family, subject, scheme, k):
        f = self.cfg['families'][family]
        d = ROOT / f['models']
        name = f'{subject}_{scheme}_k{k:02d}'
        npz = self._use(family, d / 'models' / (name + '.npz'))
        center = scale = calibrator = None
        if f.get('soft_clip'):
            if family not in self._clip_tables:
                self._clip_tables[family] = pd.read_csv(self._use(family, d / 'soft_clip_parameters.csv'))
            t = self._clip_tables[family]
            t = t[t.subject_id.eq(subject) & t.scheme.eq(scheme) & t.k.eq(k)].set_index('channel')
            if set(t.unit) != {'volt'}:
                raise ValueError('SWLDA AT parameters must be in volts')
            center = t.loc[self.train.channels, 'center'].to_numpy(float)
            scale = t.loc[self.train.channels, 'scale'].to_numpy(float)
        if f.get('calibrators'):
            calibrator = read_json(self._use(family, d / f['calibrators'] / (name + '.json')))
        return load_linear_swlda(npz, 'weights', center, scale, calibrator)

    def v3(self, family, subject):
        f = self.cfg['families'][family]
        npz = self._use(family, ROOT / f['models'] / 'models' / f"{subject}_{self.cfg['session']}_{f['policy']}.npz")
        return load_linear_swlda(npz, 'weights_uv')

    def eegnet(self, family, subject, scheme, k, seed):
        from run_eegnet_calibration_budget import job_name
        f = self.cfg['families'][family]
        d = ROOT / f['models']
        snapshot = read_json(self._use(family, d / 'config_snapshot.json'))
        name = job_name(subject, scheme, k, seed)
        job = read_json(self._use(family, d / 'jobs' / (name + '.json')))
        state = self._use(family, d / 'jobs' / (name + '.pt'))
        e, x = self.train.subject(subject)
        plan = make_plan(self.train.trials[self.train.trials.subject_id.eq(subject)],
                         snapshot['history_sessions'], snapshot['current_session'])
        keys = training_keys(plan, scheme, k)
        keep = e.would_keep.to_numpy(bool) & np.isfinite(x).all(axis=(1, 2))
        in_train = e.character_key.isin(keys).to_numpy() & keep
        if int(in_train.sum()) != int(job['retained_training_epochs']):
            raise ValueError('Training epochs differ from the saved job: ' + name)
        clip = check_soft_clip_config(snapshot.get('soft_clip'))
        saved_clip = job.get('soft_clip', {}).get('final')
        mean, sd, center, scale = eegnet_training_parameters(x[in_train], clip, saved_clip)
        trained_on = snapshot['determinism'].get('device', 'cpu')
        if f['device'] != trained_on:
            raise ValueError(f'{family}: inference device {f["device"]} differs from training device {trained_on}')
        return EegnetScorer(load_eegnet(state, snapshot).to(f['device']), mean, sd, center, scale)

    def manifest(self):
        return pd.DataFrame([dict(path=p, family=fam, sha256=file_hash(ROOT / p)) for p, fam in sorted(self.files.items())])


def model_list(cfg):
    """Every (family, subject, scheme, k, seed) model of the plan, subject by subject.

    v3 models have no cell or seed (scheme '', k = seed = -1).
    """
    rows = []
    for subject in cfg['subjects']:
        for family, f in cfg['families'].items():
            if f['kind'] == 'v3':
                rows.append((family, subject, '', -1, -1))
            for scheme, k in (CELLS if f['kind'] != 'v3' else []):
                for seed in (f['seeds'] if f['kind'] == 'eegnet' else [-1]):
                    rows.append((family, subject, scheme, k, seed))
    return rows


def build_scorer(bank, family, subject, scheme, k, seed):
    kind = bank.cfg['families'][family]['kind']
    if kind == 'swlda_budget':
        return bank.swlda_budget(family, subject, scheme, k)
    if kind == 'v3':
        return bank.v3(family, subject)
    if kind == 'eegnet':
        return bank.eegnet(family, subject, scheme, k, seed)
    raise ValueError('Unknown model family kind')


def setup_devices(cfg):
    """Deterministic torch as in the training runs; CUDA only if a family was trained there."""
    from bigp3bci_eegnet import set_determinism
    devices = {f.get('device', 'cpu') for f in cfg['families'].values() if f['kind'] == 'eegnet'}
    if not devices <= {'cpu', 'cuda'}:
        raise ValueError('Inference devices must be cpu or cuda')
    set_determinism(1, 'cuda' if 'cuda' in devices else 'cpu')


def apply_scorer(scorer, epochs_v, fs, features_cfg, scorable):
    if isinstance(scorer, EegnetScorer):
        return scorer.score(epochs_v, scorable)
    return scorer.score(epochs_v, fs, features_cfg, scorable)


# --- step 1: reconstruction check (Train only) ---------------------------------------------------

def saved_validation_scores(cfg, family, subject, scheme, k, seed, cache):
    """Rows (edf_name, event_index, scorable) and the scores the original run saved for them."""
    from run_eegnet_calibration_budget import job_name
    f = cfg['families'][family]
    d = ROOT / f['models']
    if f['kind'] == 'swlda_budget':
        key = (family, 'flash')
        if key not in cache:
            cache[key] = pd.read_csv(d / 'flash_predictions.csv')
        t = cache[key]
        t = t[t.subject_id.eq(subject) & t.scheme.eq(scheme) & t.k.eq(k)]
        return t.assign(scorable=t.retained.astype(bool)).reset_index(drop=True), t.target_score.to_numpy(float)
    if f['kind'] == 'v3':
        key = (f['models'], 'epochs')
        if key not in cache:
            cache[key] = pd.read_csv(d / 'epoch_scores.csv', low_memory=False,
                                     usecols=['edf_name', 'event_index', 'policy', 'model_id', 'set', 'would_keep', 'target_score'])
        t = cache[key]
        t = t[t.model_id.eq(f"{subject}_{cfg['session']}") & t.policy.eq(f['policy']) & t.set.eq('validation')]
        return t.assign(scorable=t.would_keep.astype(bool)).reset_index(drop=True), t.target_score.to_numpy(float)
    t = pd.read_csv(d / 'jobs' / (job_name(subject, scheme, k, seed) + '_flashes.csv'))
    return t.assign(scorable=t.would_keep.astype(bool)).reset_index(drop=True), t.probability.to_numpy(float)


def run_check(cfg, args):
    out = ROOT / cfg['outputs']['reconstruction']
    if out.exists():
        raise FileExistsError(f'{out} exists; choose a new directory')
    setup_devices(cfg)
    train = TrainData(cfg)
    bank = ModelBank(cfg, train)
    rows, cache = [], {}
    for family, subject, scheme, k, seed in model_list(cfg):
        f = cfg['families'][family]
        scorer = build_scorer(bank, family, subject, scheme, k, seed)
        frame, saved = saved_validation_scores(cfg, family, subject, scheme, k, seed, cache)
        epochs_v, fs = train.raw_epochs(frame)
        recomputed = apply_scorer(scorer, epochs_v, fs, train.features_cfg, frame.scorable.to_numpy(bool))
        tolerance = cfg['reconstruction_tolerance'][f['tolerance']]
        result = compare_scores(recomputed, saved, tolerance)
        rows.append(dict(family=family, subject_id=subject, scheme=scheme, k=k, seed=seed, tolerance=tolerance, **result))
        print(family, subject, cell_name(scheme, k) if scheme else 'v3', seed, 'max|d|=%.2e' % result['max_abs_difference'],
              'PASS' if result['passed'] else 'FAIL', flush=True)
    out.mkdir(parents=True)
    report = pd.DataFrame(rows)
    report.to_csv(out / 'reconstruction.csv', index=False)
    manifest = bank.manifest()
    manifest.to_csv(out / 'model_manifest.csv', index=False)
    target = ROOT / cfg['outputs']['model_manifest']
    if report.passed.all():
        # The frozen manifest is written only when every model reproduces its saved scores.
        if target.exists():
            if not pd.read_csv(target).equals(pd.read_csv(io.StringIO(manifest.to_csv(index=False)))):
                raise ValueError(f'{target} differs from the models now on disk')
        else:
            manifest.to_csv(target, index=False)
    (out / 'completion.json').write_text(json.dumps(dict(
        models=len(report), passed=int(report.passed.sum()), all_passed=bool(report.passed.all()),
        model_files=len(manifest), used_test=False), indent=2), encoding='utf-8')
    print(f'{int(report.passed.sum())}/{len(report)} models reproduce their saved validation scores')
    if not report.passed.all():
        raise SystemExit('Reconstruction check failed: do not read Test')


# --- step 2: inventory (state channels only) -----------------------------------------------------

def run_inventory(cfg, args):
    from bigp3bci_expanded_pilot import read_edf_states, rising
    target = ROOT / cfg['outputs']['inventory']
    if target.exists():
        raise FileExistsError(f'{target} exists; the inventory is frozen')
    rows = []
    for subject in cfg['subjects']:
        for condition in cfg['conditions'].values():
            paths = test_edf_paths(ROOT / cfg['data_root'], subject, cfg['session'], condition, confirm=args.confirm_test_read)
            if not paths:
                rows.append(dict(subject_id=subject, condition=condition, edf_name='', files=0))
                continue
            for path in paths:
                states, _ = read_edf_states(path, STATE_CHANNELS)
                begin, kind, code, target_state, selected = (states[n][1] for n in STATE_CHANNELS)
                onsets = rising(begin)
                boundaries = rising(selected)
                trial = np.searchsorted(boundaries, onsets, side='right') + 1
                assigned = (trial <= len(boundaries)) & ~np.isin(onsets, boundaries)
                per_char = pd.Series(trial[assigned]).value_counts()
                rows.append(dict(subject_id=subject, condition=condition, edf_name=path.name, files=1,
                                 sha256=file_hash(path), flashes=len(onsets), characters=len(boundaries),
                                 target_flashes=int((kind[onsets] == 1).sum()), unassigned_flashes=int((~assigned).sum()),
                                 min_flashes_per_character=int(per_char.min()) if len(per_char) else 0,
                                 max_flashes_per_character=int(per_char.max()) if len(per_char) else 0))
    frame = pd.DataFrame(rows)
    frame.to_csv(target, index=False)
    print(frame.to_string(index=False))


# --- step 3: the single Test run -----------------------------------------------------------------

def check_frozen_inputs(cfg, args):
    if args.confirm_test_read is not True:
        raise PermissionError('The Test run needs --confirm-test-read')
    completion = ROOT / cfg['outputs']['reconstruction'] / 'completion.json'
    if not completion.exists() or not read_json(completion)['all_passed']:
        raise ValueError('Run and pass the reconstruction check first')
    manifest = pd.read_csv(ROOT / cfg['outputs']['model_manifest'])
    changed = [p for p, h in zip(manifest.path, manifest.sha256) if file_hash(ROOT / p) != h]
    if changed:
        raise ValueError(f'Model files changed since the check: {changed[:5]}')
    inventory = pd.read_csv(ROOT / cfg['outputs']['inventory'], keep_default_na=False)
    return manifest, inventory


def test_files(cfg, args, inventory):
    """Allowed Test EDFs; they must match the frozen inventory exactly."""
    files = []
    for subject in cfg['subjects']:
        for condition in cfg['conditions'].values():
            for path in test_edf_paths(ROOT / cfg['data_root'], subject, cfg['session'], condition, confirm=args.confirm_test_read):
                files.append(dict(subject_id=subject, condition=condition, path=path, edf_name=path.name, sha256=file_hash(path)))
    frame = pd.DataFrame(files)
    frozen = inventory[inventory.files.astype(int).eq(1)][['subject_id', 'condition', 'edf_name', 'sha256']]
    current = frame[['subject_id', 'condition', 'edf_name', 'sha256']] if len(frame) else frozen.iloc[:0]
    key = ['subject_id', 'condition', 'edf_name']
    if not current.sort_values(key).reset_index(drop=True).equals(frozen.sort_values(key).reset_index(drop=True)):
        raise ValueError('Test files differ from the frozen inventory')
    return frame


def prepare_test_file(cfg, row, out, characters_ref, channels, prep_cfg, policy_cfg, args):
    """Frozen preprocessing, A/B/C decisions, epochs, character membership and validity for one EDF."""
    from bigp3bci_expanded_pilot import process_expanded_file
    from bigp3bci_policy_comparison import evaluate_policies
    from bigp3bci_continuous_qc import read_bigp3bci_edf
    folder = out / 'preprocessing' / row.condition / Path(row.edf_name).stem
    process_expanded_file(Path(row.path), cfg['sites'][row.subject_id], prep_cfg, folder, ROOT)
    record = read_json(folder / 'processing_record.json')
    require_test_record(record, row.condition, confirm=args.confirm_test_read)
    if record['source_sha256_after'] != row.sha256:
        raise ValueError('Test EDF changed: ' + row.edf_name)
    e = pd.read_csv(folder / 'epoch_candidates.csv')
    q = pd.read_csv(folder / 'raw_quality_epoch_links.csv', keep_default_na=False)
    b = pd.read_csv(folder / 'blink_epoch_links.csv', keep_default_na=False)
    long = pd.read_csv(folder / 'epoch_ptp_long.csv')
    ptp = long.pivot(index='event_index', columns='channel', values='ptp_uv').reindex(index=e.event_index, columns=record['channels']).to_numpy()
    decisions = evaluate_policies(e, ptp, q, b, record['channels'], record['sfreq'], record['n_samples'],
                                  prep_cfg['blink_detector'], policy_cfg)
    for policy, strategy in cfg['policy_strategies'].items():
        d = decisions[decisions.strategy.eq(strategy)].set_index('event_index').reindex(e.event_index)
        e[f'keep_{policy}'] = d.would_keep.to_numpy(bool)
        e[f'decision_available_{policy}'] = d.decision_data_available.to_numpy(bool)
    with np.load(folder / 'epochs_all.npz') as saved:
        if saved['channels'].tolist() != channels or not np.array_equal(saved['event_index'], e.event_index):
            raise ValueError('Epoch layout differs: ' + row.edf_name)
        epochs_v = saved['eeg_v'].astype(float)
        fs = float(saved['sfreq'])
    raw = read_bigp3bci_edf(row.path)
    try:
        names = sorted([n for n in raw.ch_names if re.match(r'^.+_\d+_\d+$', n)],
                       key=lambda n: tuple(map(int, n.rsplit('_', 2)[1:])))
        if names != characters_ref:
            raise ValueError('Character dictionary differs from Train: ' + row.edf_name)
        active = raw.get_data(picks=names)[:, e.onset_sample.to_numpy(int)].T > .5
    finally:
        raw.close()
    valid_target = e.current_target.between(1, 36).to_numpy()
    agree = np.ones(len(e), bool)
    agree[valid_target] = active[np.flatnonzero(valid_target), e.current_target.to_numpy(int)[valid_target] - 1] == (
        e.stimulus_type_raw.to_numpy()[valid_target] == 1)
    chars = character_table(e, row.condition)
    e = e.merge(chars[['edf_name', 'character_trial_id', 'character_key', 'true_character_index', 'valid']],
                on=['edf_name', 'character_trial_id'], how='left', validate='many_to_one')
    e['valid'] = e.valid.fillna(False).astype(bool)
    e['membership_agrees_with_label'] = agree
    e['subject_id'] = row.subject_id
    e['condition'] = row.condition
    return e, epochs_v, active, fs, chars


def summarize_subject_model(frame, scores, probabilities, flashed, evidence_cfg, condition, policy):
    """Metrics of one model on one subject's valid characters of one condition."""
    labels = frame.label.map(LABELS).to_numpy(float)
    m = flash_metrics(labels, scores, probabilities)
    if condition == 'static':
        decoded = character_accuracy(frame.assign(decision_data_available=frame[f'decision_available_{policy}']).reset_index(drop=True),
                                     flashed, scores, evidence_cfg)
        m.update(characters=len(decoded), correct_characters=int(decoded.correct.sum()),
                 accuracy=float(decoded.correct.mean()) if len(decoded) else np.nan)
        return m, decoded
    return m, None


def comparison_rows(cfg, subject_results, reference):
    """T1-T4 paired subject differences with bootstrap intervals and verdicts."""
    s = cfg['statistics']
    wide = subject_results.pivot_table(index='subject_id', columns=['condition', 'family', 'scheme', 'k'], values='flash_roc_auc')
    rows = []

    def add(code, label, condition, first, second, scheme, k, ref=None):
        d = (wide[(condition,) + first] - wide[(condition,) + second]).dropna()
        mean, low, high = bootstrap_mean(d, s['replicates'], s['seed'])
        verdict = ''
        if ref is not None and code in ('T1', 'T2', 'T3'):
            verdict = interval_verdict(ref['low'], ref['high'], ref['mean'], mean, low, high)
        rows.append(dict(code=code, comparison=label, condition=condition, scheme=scheme, k=k, subjects=len(d),
                         mean_difference=mean, ci_low=low, ci_high=high, subjects_positive=int((d > 0).sum()),
                         train_mean=None if ref is None else ref['mean'], train_ci_low=None if ref is None else ref['low'],
                         train_ci_high=None if ref is None else ref['high'], verdict=verdict))

    def ref(code, decoder, scheme, k, prefix):
        r = reference[reference.code.eq(code) & reference.decoder.eq(decoder) & reference.design.eq('budget') & reference.k.eq(k)]
        if code == 'C1':
            r = r[r.scheme.eq(scheme)]
        if len(r) != 1:
            raise ValueError(f'Missing Train reference {code} {decoder} {scheme} {k}')
        r = r.iloc[0]
        return dict(mean=r[f'{prefix}_mean'], low=r[f'{prefix}_ci_low'], high=r[f'{prefix}_ci_high'])

    for condition in cfg['conditions'].values():
        for scheme, k in CELLS:
            add('T1', 'EEGNet - SWLDA (A)', condition, ('eegnet_a', scheme, k), ('swlda_a', scheme, k), scheme, k,
                ref('C1', 'EEGNet - SWLDA', scheme, k, 'a'))
            add('T3', 'EEGNet AT-GPU - SWLDA AT', condition, ('eegnet_at_gpu', scheme, k), ('swlda_at', scheme, k), scheme, k,
                ref('C1', 'EEGNet - SWLDA', scheme, k, 'at'))
            add('T4', 'SWLDA AT - A', condition, ('swlda_at', scheme, k), ('swlda_a', scheme, k), scheme, k)
            add('T4', 'EEGNet AT-GPU - A-GPU', condition, ('eegnet_at_gpu', scheme, k), ('eegnet_a_gpu', scheme, k), scheme, k)
            add('T4', 'EEGNet A-GPU - A', condition, ('eegnet_a_gpu', scheme, k), ('eegnet_a', scheme, k), scheme, k)
        for k in [3, 6, 12]:
            for decoder, family, code, prefix in [('SWLDA', 'swlda_a', 'T2', 'a'), ('EEGNet', 'eegnet_a', 'T2', 'a'),
                                                  ('SWLDA', 'swlda_at', 'T3', 'at'), ('EEGNet', 'eegnet_at_gpu', 'T3', 'at')]:
                add(code, f'{decoder} history + current - current only ({family})', condition,
                    (family, 'history_plus_current', k), (family, 'current_only', k), '', k, ref('C2', decoder, '', k, prefix))
    return pd.DataFrame(rows)


def validation_auc(cfg, family):
    """Train-validation AUC per subject, cell and seed as the original run saved it."""
    f = cfg['families'][family]
    d = ROOT / f['models']
    if f['kind'] == 'eegnet':
        t = pd.read_csv(d / 'seed_results.csv')[['subject_id', 'scheme', 'k', 'seed', 'flash_roc_auc']]
    else:
        t = pd.read_csv(d / 'subject_results.csv')[['subject_id', 'scheme', 'k', 'flash_roc_auc']].assign(seed=-1)
    return t.rename(columns={'flash_roc_auc': 'validation_flash_roc_auc'})


def score_subject(cfg, bank, train, subject, prepared, evidence_cfg, out):
    """Score every model of one subject on its prepared Test conditions; flash scores go to one NPZ per condition."""
    from bigp3bci_swlda import auc_rank
    primary = cfg['conditions']['primary']
    model_rows, char_rows = [], []
    columns = {condition: {} for condition in prepared}
    for family, subj, scheme, k, seed in model_list(cfg):
        if subj != subject:
            continue
        f = cfg['families'][family]
        policy = f.get('base_policy', f.get('policy', 'A'))
        scorer = build_scorer(bank, family, subject, scheme, k, seed)
        for condition, (e, epochs_v, flashed, fs) in prepared.items():
            if f['kind'] == 'v3' and condition != primary:
                continue
            scores = apply_scorer(scorer, epochs_v, fs, train.features_cfg, e[f'keep_{policy}'].to_numpy(bool))
            probabilities = scores if isinstance(scorer, EegnetScorer) else scorer.probability(scores)
            metrics, decoded = summarize_subject_model(e, scores, probabilities, flashed, evidence_cfg, condition, policy)
            model_rows.append(dict(family=family, subject_id=subject, scheme=scheme, k=k, seed=seed, condition=condition, **metrics))
            if decoded is not None:
                char_rows.append(decoded.assign(family=family, subject_id=subject, scheme=scheme, k=k, seed=seed))
            columns[condition][f'{family}|{scheme}|{k}|{seed}'] = scores
        print(subject, family, cell_name(scheme, k) if scheme else 'v3', seed, flush=True)
    for condition, (e, *_rest) in prepared.items():
        names = sorted(columns[condition])
        np.savez_compressed(out / 'scores' / f'{subject}_{condition}.npz', models=np.array(names),
                            scores=np.column_stack([columns[condition][n] for n in names]),
                            edf_name=e.edf_name.to_numpy(str), event_index=e.event_index.to_numpy(int),
                            labels=e.label.map(LABELS).to_numpy(int))
    # V group: AUC on the epochs scored by every v3-design model (common scope), primary condition.
    v3 = [x for x, f in cfg['families'].items() if f['kind'] == 'v3']
    common_rows = []
    if primary in prepared:
        e = prepared[primary][0]
        s = {x: columns[primary][f'{x}||-1|-1'] for x in v3}
        common = np.logical_and.reduce([np.isfinite(v) for v in s.values()])
        labels = e.label.map(LABELS).to_numpy(float)
        common_rows = [dict(family=x, subject_id=subject, common_scored_flashes=int(common.sum()),
                            flash_roc_auc_common=auc_rank(labels[common], s[x][common])) for x in v3]
    return model_rows, char_rows, common_rows


def run_test(cfg, args):
    manifest, inventory = check_frozen_inputs(cfg, args)
    out = ROOT / cfg['outputs']['test']
    if out.exists():
        raise FileExistsError(f'{out} exists; the Test run is not repeated or overwritten')
    files = test_files(cfg, args, inventory)
    out.mkdir(parents=True)
    (out / 'scores').mkdir()
    setup_devices(cfg)
    train = TrainData(cfg)
    bank = ModelBank(cfg, train)
    prep_cfg = read_json(ROOT / cfg['preprocessing_config'])
    policy_cfg = read_json(ROOT / cfg['policy_config'])
    v3_dir = ROOT / cfg['families']['v3_A']['models']
    v3_cfg = read_json(v3_dir / 'config_snapshot.json')
    if prep_cfg['blink_detector'] != v3_cfg['blink_detector']:
        raise ValueError('Blink detector differs from the frozen v3 setting')
    evidence_cfg = v3_cfg['character_evidence']
    with np.load(v3_dir / 'features_and_membership.npz') as z:
        characters_ref = z['characters'].tolist()
    primary = cfg['conditions']['primary']
    model_rows, char_rows, common_rows, character_tables, audits = [], [], [], [], []
    for subject in cfg['subjects']:
        prepared = {}
        for condition in cfg['conditions'].values():
            parts = [prepare_test_file(cfg, r, out, characters_ref, train.channels, prep_cfg, policy_cfg, args)
                     for r in files[files.subject_id.eq(subject) & files.condition.eq(condition)].itertuples()]
            if not parts:
                audits.append(dict(subject_id=subject, condition=condition, files=0))
                continue
            e = pd.concat([p[0] for p in parts], ignore_index=True)
            if not e.membership_agrees_with_label.all():
                raise ValueError('Character membership disagrees with StimulusType: ' + subject)
            rates = {p[3] for p in parts}
            if len(rates) != 1:
                raise ValueError('Sampling rates differ')
            chars = pd.concat([p[4] for p in parts], ignore_index=True).assign(subject_id=subject)
            character_tables.append(chars)
            use = e.valid.to_numpy(bool) & e.label.isin(LABELS).to_numpy()
            prepared[condition] = (e[use].reset_index(drop=True), np.concatenate([p[1] for p in parts])[use],
                                   np.concatenate([p[2] for p in parts])[use], rates.pop())
            audits.append(dict(subject_id=subject, condition=condition, files=len(parts), flashes=len(e),
                               valid_character_flashes=int(use.sum()), characters=len(chars),
                               valid_characters=int(chars.valid.sum())))
        if primary not in prepared:
            # A subject without primary-condition data is excluded from every analysis.
            continue
        m, c, v = score_subject(cfg, bank, train, subject, prepared, evidence_cfg, out)
        model_rows += m
        char_rows += c
        common_rows += v
    models = pd.DataFrame(model_rows)
    models.to_csv(out / 'model_results.csv', index=False)
    chars = pd.concat(char_rows, ignore_index=True)
    chars.to_csv(out / 'character_predictions.csv', index=False)
    pd.concat(character_tables, ignore_index=True).to_csv(out / 'test_characters.csv', index=False)
    pd.DataFrame(audits).to_csv(out / 'data_audit.csv', index=False)
    s = cfg['statistics']

    # T group, subject level: EEGNet seeds averaged within subject (as in the Train analyses).
    t = models[models.scheme.ne('')]
    subject_results = t.groupby(['family', 'subject_id', 'scheme', 'k', 'condition'], sort=False).agg(
        seeds=('seed', 'size'), flash_roc_auc=('flash_roc_auc', 'mean'), weighted_log_loss=('weighted_log_loss', 'mean'),
        accuracy=('accuracy', 'mean')).reset_index()
    subject_results.to_csv(out / 'subject_results.csv', index=False)
    overall = []
    for (family, scheme, k, condition), g in subject_results.groupby(['family', 'scheme', 'k', 'condition'], sort=False):
        row = dict(family=family, scheme=scheme, k=k, condition=condition, subjects=len(g))
        for metric in ['flash_roc_auc', 'weighted_log_loss', 'accuracy']:
            v = g[metric].dropna()
            if len(v) and len(v) == len(g):
                row[f'macro_{metric}'], row[f'{metric}_ci_low'], row[f'{metric}_ci_high'] = bootstrap_mean(v, s['replicates'], s['seed'])
        overall.append(row)
    pd.DataFrame(overall).to_csv(out / 'overall_results.csv', index=False)
    comparisons = comparison_rows(cfg, subject_results, pd.read_csv(ROOT / cfg['train_reference']['intervals']))
    comparisons.to_csv(out / 'comparisons.csv', index=False)

    # T5: Test minus Train-validation AUC of the same model (primary condition), averaged per subject.
    t5 = []
    for family in [x for x, f in cfg['families'].items() if f['kind'] != 'v3']:
        m = models[models.family.eq(family) & models.condition.eq(primary)].merge(
            validation_auc(cfg, family), on=['subject_id', 'scheme', 'k', 'seed'], how='left', validate='one_to_one')
        m['difference'] = m.flash_roc_auc - m.validation_flash_roc_auc
        per_subject = m.groupby(['subject_id', 'scheme', 'k']).difference.mean().reset_index()
        for (scheme, k), g in per_subject.groupby(['scheme', 'k'], sort=False):
            mean, low, high = bootstrap_mean(g.difference, s['replicates'], s['seed'])
            t5.append(dict(code='T5', family=family, scheme=scheme, k=k, condition=primary, subjects=len(g),
                           mean_difference=mean, ci_low=low, ci_high=high))
    pd.DataFrame(t5).to_csv(out / 'test_minus_validation_auc.csv', index=False)

    # V group: v3-design SE003 models on the primary condition, reported as v3 reported them.
    v3 = [x for x, f in cfg['families'].items() if f['kind'] == 'v3']
    common = pd.DataFrame(common_rows)
    v_rows = []
    for family in v3:
        g = models[models.family.eq(family)]
        c = chars[chars.family.eq(family)]
        v_rows.append(dict(family=family, policy=cfg['families'][family]['policy'], subjects=len(g), characters=len(c),
                           correct_characters=int(c.correct.sum()), pooled_accuracy=float(c.correct.mean()),
                           macro_auc_own_scored=float(g.flash_roc_auc.mean()),
                           macro_auc_common_scored=float(common[common.family.eq(family)].flash_roc_auc_common.mean())))
    pd.DataFrame(v_rows).to_csv(out / 'v3_policy_results.csv', index=False)
    v_pairs = []
    for code, first, second, ref_file in cfg['v_comparisons']:
        a = chars[chars.family.eq(first)].set_index(['subject_id', 'character_key']).correct
        b = chars[chars.family.eq(second)].set_index(['subject_id', 'character_key']).correct
        a, b = a.align(b, join='inner')
        test = paired_binomial(a.to_numpy(), b.to_numpy())
        names = {x: cfg['families'][x]['policy'] for x in (first, second)}
        r = pd.read_csv(ROOT / ref_file)
        r = r[r['first'].eq(names[first]) & r['second'].eq(names[second])]
        if len(r) != 1:
            raise ValueError(f'Missing v3 reference {first} vs {second}')
        r = r.iloc[0]
        v_pairs.append(dict(code=code, comparison=f'{names[second]} - {names[first]}', **test,
                            train_accuracy_difference=float(r.accuracy_difference), train_p=float(r.paired_exact_binomial_p),
                            verdict=binomial_verdict(r.accuracy_difference, r.paired_exact_binomial_p,
                                                     test['accuracy_difference'], test['paired_exact_binomial_p'])))
    pd.DataFrame(v_pairs).to_csv(out / 'v3_paired_comparisons.csv', index=False)
    (out / 'completion.json').write_text(json.dumps(dict(
        used_test=True, test_conditions=sorted(cfg['conditions'].values()), session=cfg['session'],
        subjects_with_primary=sorted(models.subject_id.unique().tolist()), test_files=len(files),
        models=int(len(models[['family', 'subject_id', 'scheme', 'k', 'seed']].drop_duplicates())),
        model_manifest_unchanged=True, inventory_unchanged=True, fitted_on_test=False,
        primary_condition=primary, primary_condition_previously_seen=True), indent=2), encoding='utf-8')
    print(comparisons.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=['check', 'inventory', 'run'])
    parser.add_argument('--config', default='configs/test_evaluation.json')
    parser.add_argument('--confirm-test-read', action='store_true',
                        help='Required for inventory and run: these steps open SE003 Test EDFs')
    args = parser.parse_args()
    cfg = read_json(ROOT / args.config)
    if args.step == 'check':
        if args.confirm_test_read:
            raise ValueError('The check step is Train only; do not pass --confirm-test-read')
        run_check(cfg, args)
    elif args.step == 'inventory':
        run_inventory(cfg, args)
    else:
        run_test(cfg, args)


if __name__ == '__main__':
    main()
