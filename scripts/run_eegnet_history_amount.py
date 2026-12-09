"""EEGNet historical-data amount (exploratory) under docs/eegnet_protocol.md.

For each subject, H historical EDF files (six characters each) are chosen by the
frozen seeded plan outputs/history_amount_exploratory_v1/eegnet_subset_plan.csv,
plus the first k SE003 calibration characters. Each model trains a fixed E_k
epochs (no inner validation, no early stopping) with network seed = plan seed,
and the last six SE003 Train characters are evaluated once. Jobs are saved on
completion, so the run can be split across processes (--subjects) and resumed;
the summary is written once every job exists.
"""
from pathlib import Path
import os
for _thread_var in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_thread_var] = '1'
import argparse
import json
import sys
import time
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('_MNE_FAKE_HOME_DIR', str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
import torch
from bigp3bci_calibration_budget import make_plan
from bigp3bci_preprocessing import file_hash
from bigp3bci_swlda import decode_character
from bigp3bci_eegnet import set_determinism, train_network, predict_proba, evaluate_scores
from bigp3bci_feature_variants import check_soft_clip_config
from run_eegnet_calibration_budget import (LABELS, load_source, load_subject_epochs, check_no_overlap, bootstrap_mean,
                                           prepare_inputs, soft_clip_table)


def round_half_up(value):
    return int(Decimal(str(float(value))).quantize(Decimal('1'), rounding=ROUND_HALF_UP))


def fixed_epochs(cfg):
    """E_k from the main run, recomputed and checked against the config."""
    if not cfg.get('fixed_epochs'):
        raise ValueError('fixed_epochs is not set: record E_k from the finished main run before training')
    main = ROOT / cfg['main_eegnet_experiment']
    seeds = pd.read_csv(main / 'seed_results.csv')
    h = seeds[seeds.scheme.eq('history_plus_current')]
    expected = {}
    for k in cfg['k_values']:
        e = h[h.k.eq(k)].epoch_count_E.to_numpy(float)
        if len(e) != 50:
            raise ValueError('Expected 50 main-run models per k')
        expected[k] = round_half_up(np.median(e))
    given = {int(k): int(v) for k, v in cfg['fixed_epochs'].items()}
    if given != expected:
        raise ValueError(f'fixed_epochs {given} differ from the main run {expected}')
    return given


def job_name(subject, h, seed, k):
    return f'{subject}_H{h}_s{seed}_k{k:02d}'


def job_list(plan_rows, cfg):
    jobs = []
    for r in plan_rows.itertuples():
        for k in cfg['k_values']:
            if r.H == 0 and k == 0:
                continue
            jobs.append((int(r.H), int(r.seed), k, r.subset_id, '' if pd.isna(r.history_slots) else str(r.history_slots)))
    return jobs


def run_job(subject, h, seed, k, slots, e, x, plan, pool, trials, flashed, source_cfg, cfg, main_cfg, epochs_k,
            device='cpu'):
    slot_list = [int(s) for s in slots.split(';')] if slots else []
    if len(slot_list) != h:
        raise ValueError('Subset does not have H files')
    files = pool[pool.slot.isin(slot_list)].edf_name.tolist()
    current = plan['calibration'][:k]
    chosen = e.edf_name.isin(files) | e.character_key.isin(current)
    keys = sorted(e[chosen].character_key.unique())
    if len(keys) != cfg['characters_per_history_file'] * h + k:
        raise ValueError('Wrong character budget')
    if set(keys) & set(plan['validation']) or not set(keys) - set(current) <= set(plan['history']):
        raise ValueError('Training characters outside history + calibration')
    finite = np.isfinite(x).all(axis=(1, 2))
    y_all = e.label.map(LABELS).to_numpy(int)
    keep = e.would_keep.to_numpy(bool) & finite
    in_train = chosen.to_numpy() & keep
    clip = check_soft_clip_config(main_cfg.get('soft_clip'))
    is_val = e.character_key.isin(plan['validation']).to_numpy()
    scored = keep[is_val]
    start = time.perf_counter()
    x_train, (x_val,), clip_record = prepare_inputs(x[in_train], [x[is_val][scored]], clip,
                                                    source_cfg['features']['channels'])
    model, history, _ = train_network(x_train, y_all[in_train], main_cfg, seed, epochs_k[k], device=device)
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
    summary = dict(subject_id=subject, H=h, seed=seed, k=k, history_slots=slots, history_files=';'.join(files),
                   training_characters=len(keys), history_characters=len(keys) - k, current_calibration_characters=k,
                   retained_training_epochs=int(in_train.sum()), training_target_epochs=int(y_all[in_train].sum()),
                   epoch_count_E=epochs_k[k], flash_roc_auc=metrics['flash_roc_auc'],
                   weighted_log_loss=metrics['weighted_log_loss'], validation_flashes=int(len(val)),
                   scored_validation_flashes=int(scored.sum()), correct_characters=sum(c['correct'] for c in characters),
                   validation_characters=len(characters), no_output_characters=sum(not c['output_available'] for c in characters),
                   characters=characters, training_character_keys=keys, train_seconds=train_seconds, validation_in_fit=False)
    if clip is not None:
        summary['soft_clip'] = dict(unit='microvolt', final=clip_record, inner_folds=[])
    flash_table = val[['edf_name', 'event_index', 'feature_row', 'character_key', 'label', 'would_keep', 'probability']]
    return summary, model, flash_table, pd.DataFrame(history)


def summarize(out, cfg, subjects, main_cfg):
    rows = []
    for path in sorted((out / 'jobs').glob('*.json')):
        r = json.loads(path.read_text())
        rows.append({k: v for k, v in r.items() if k not in ('characters', 'training_character_keys', 'soft_clip')})
    seeds = pd.DataFrame(rows)
    seeds['accuracy'] = seeds.correct_characters / seeds.validation_characters
    plan_dir = ROOT / cfg['subset_plan_experiment']
    # SWLDA results paired on the same subsets: the plan experiment itself (policy A) unless the config
    # names another SWLDA history run with the same enumeration (the AT run).
    swlda_dir = ROOT / cfg.get('swlda_comparison_experiment', cfg['subset_plan_experiment'])
    sw = pd.read_csv(swlda_dir / 'subset_results.csv', dtype={'subset_id': str})
    plan = pd.read_csv(plan_dir / 'eegnet_subset_plan.csv', dtype={'subset_id': str})
    n = len(seeds)
    seeds = seeds.merge(plan[['subject_id', 'H', 'seed', 'subset_id']], on=['subject_id', 'H', 'seed', 'subset_id'],
                        validate='many_to_one')
    if len(seeds) != n:
        raise ValueError('Saved jobs do not match the subset plan')
    seeds = seeds.merge(sw[['subject_id', 'H', 'k', 'subset_id', 'flash_roc_auc', 'character_accuracy']].rename(
        columns={'flash_roc_auc': 'swlda_flash_roc_auc', 'character_accuracy': 'swlda_accuracy'}),
        on=['subject_id', 'H', 'k', 'subset_id'], validate='many_to_one')
    seeds.to_csv(out / 'seed_results.csv', index=False)
    subject = seeds.groupby(['subject_id', 'H', 'k'], sort=True).agg(
        models=('seed', 'size'), history_characters=('history_characters', 'first'),
        flash_roc_auc=('flash_roc_auc', 'mean'), weighted_log_loss=('weighted_log_loss', 'mean'),
        accuracy=('accuracy', 'mean'), swlda_matched_flash_roc_auc=('swlda_flash_roc_auc', 'mean'),
        swlda_matched_accuracy=('swlda_accuracy', 'mean')).reset_index()
    sw_all = pd.read_csv(swlda_dir / 'subject_summary.csv')[['subject_id', 'H', 'k', 'mean_auc']].rename(
        columns={'mean_auc': 'swlda_all_subsets_flash_roc_auc'})
    subject = subject.merge(sw_all, on=['subject_id', 'H', 'k'], validate='one_to_one')
    subject.to_csv(out / 'subject_results.csv', index=False)
    overall, paired = [], []
    wide = subject.set_index(['subject_id', 'H', 'k'])
    for (h, k), g in subject.groupby(['H', 'k']):
        g = g.set_index('subject_id').reindex(subjects)
        row = dict(H=h, k=k, history_characters=int(g.history_characters.iloc[0]), subjects=len(g))
        for metric in ['flash_roc_auc', 'weighted_log_loss', 'accuracy', 'swlda_matched_flash_roc_auc',
                       'swlda_all_subsets_flash_roc_auc']:
            m, lo, hi = bootstrap_mean(g[metric], cfg)
            row.update({f'macro_{metric}': m, f'{metric}_ci_low': lo, f'{metric}_ci_high': hi})
        overall.append(row)
        for metric, a, b in [('flash_roc_auc', 'flash_roc_auc', 'swlda_matched_flash_roc_auc'),
                             ('accuracy', 'accuracy', 'swlda_matched_accuracy')]:
            d = g[a] - g[b]
            m, lo, hi = bootstrap_mean(d, cfg)
            paired.append(dict(comparison='EEGNet - SWLDA (same subsets)', H=h, k=k, metric=metric, subjects=len(d),
                               mean_difference=m, ci_low=lo, ci_high=hi, subjects_positive=int((d > 0).sum())))
        if h > 0 and k > 0:
            base = wide.xs((0, k), level=('H', 'k')).reindex(subjects)
            for metric in ['flash_roc_auc', 'weighted_log_loss', 'accuracy']:
                d = g[metric] - base[metric]
                m, lo, hi = bootstrap_mean(d, cfg)
                paired.append(dict(comparison='EEGNet H - H0 (current only)', H=h, k=k, metric=metric, subjects=len(d),
                                   mean_difference=m, ci_low=lo, ci_high=hi, subjects_positive=int((d > 0).sum())))
    pd.DataFrame(overall).to_csv(out / 'overall_results.csv', index=False)
    pd.DataFrame(paired).to_csv(out / 'paired_differences.csv', index=False)
    clips = soft_clip_table(out / 'jobs', ['subject_id', 'H', 'seed', 'k'])
    if len(clips):
        clips.to_csv(out / 'soft_clip_parameters.csv', index=False)
    device = main_cfg['determinism'].get('device', 'cpu')
    (out / 'completion.json').write_text(json.dumps(dict(
        subjects=subjects, jobs=len(seeds), used_test=False, used_gpu=device == 'cuda', device=device,
        soft_clip=main_cfg.get('soft_clip') is not None, inner_validation=False,
        validation_characters_never_used_for_selection=True, fixed_epochs=cfg['fixed_epochs'],
        primary_metric='macro_subject_flash_roc_auc', torch_version=torch.__version__), indent=2), encoding='utf-8')
    print(pd.DataFrame(overall)[['H', 'k', 'macro_flash_roc_auc', 'macro_swlda_matched_flash_roc_auc']].to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/eegnet_history_amount.json')
    parser.add_argument('--main-config', default='configs/eegnet_calibration_budget.json')
    parser.add_argument('--output', default='outputs/eegnet_history_amount_v1')
    parser.add_argument('--subjects', nargs='+', help='Run only these subjects (several processes can share an output)')
    parser.add_argument('--seeds', nargs='+', type=int, help='Smoke check only: run only these plan seeds; use a separate output')
    args = parser.parse_args()
    cfg = json.loads((ROOT / args.config).read_text())
    main_cfg = json.loads((ROOT / args.main_config).read_text())
    if cfg['validation_source'] != 'SE003/Train/last6_characters' or cfg['policy'] != 'A':
        raise ValueError('Only frozen policy A and last-six Train validation are allowed')
    if main_cfg['source_experiment'] != cfg['source_experiment']:
        raise ValueError('Main EEGNet config uses a different source')
    snapshot_main = json.loads((ROOT / cfg['main_eegnet_experiment'] / 'config_snapshot.json').read_text())
    for part in ['architecture', 'optimizer', 'input', 'determinism']:
        if snapshot_main[part] != main_cfg[part]:
            raise ValueError('Main EEGNet settings changed since the main run: ' + part)
    if not (cfg.get('soft_clip') == main_cfg.get('soft_clip') == snapshot_main.get('soft_clip')):
        raise ValueError('soft_clip must be the same in this config, the main config and the main run')
    check_soft_clip_config(main_cfg.get('soft_clip'))
    epochs_k = fixed_epochs(cfg)
    device = set_determinism(main_cfg['determinism']['torch_num_threads'], main_cfg['determinism'].get('device', 'cpu'))
    source, source_cfg, folders, trials, epochs, features, flashed, provenance = load_source(main_cfg)
    plan_dir = ROOT / cfg['subset_plan_experiment']
    if not json.loads((plan_dir / 'completion.json').read_text())['enumeration_complete']:
        raise ValueError('Subset-plan experiment is incomplete')
    subset_plan = pd.read_csv(plan_dir / 'eegnet_subset_plan.csv', dtype={'subset_id': str})
    pools = pd.read_csv(plan_dir / 'history_file_pool.csv')
    all_subjects = sorted(trials.subject_id.unique().tolist())
    subjects = sorted(args.subjects or all_subjects)
    if not set(subjects) <= set(all_subjects):
        raise ValueError('Unknown subject')
    out = ROOT / args.output
    (out / 'jobs').mkdir(parents=True, exist_ok=True)
    resolved = dict(cfg, fixed_epochs_checked=epochs_k, main_config=main_cfg, source_provenance=provenance,
                    subset_plan_sha256=file_hash(plan_dir / 'eegnet_subset_plan.csv'),
                    history_file_pool_sha256=file_hash(plan_dir / 'history_file_pool.csv'),
                    torch_version=torch.__version__,
                    eegnet_implementation_sha256=file_hash(ROOT / 'src/bigp3bci_eegnet.py'),
                    runner_sha256=file_hash(Path(__file__)),
                    main_runner_sha256=file_hash(ROOT / 'scripts/run_eegnet_calibration_budget.py'))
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
        pool = pools[pools.subject_id.eq(subject)]
        if len(pool) != 6 or not pool.edf_name.isin(trials[trials.character_key.isin(plan['history'])].edf_name).all():
            raise ValueError('History file pool does not match the plan')
        jobs = job_list(subset_plan[subset_plan.subject_id.eq(subject)], cfg)
        if args.seeds is not None:
            jobs = [j for j in jobs if j[1] in set(args.seeds)]
        pending = [j for j in jobs if not (out / 'jobs' / (job_name(subject, j[0], j[1], j[2]) + '.json')).exists()]
        if not pending:
            print(subject, 'all jobs done', flush=True)
            continue
        e = epochs[epochs.subject_id.eq(subject)].sort_values('feature_row').reset_index(drop=True)
        check_no_overlap(e, plan, trials)
        x = load_subject_epochs(e, folders, source_cfg, features)
        for h, seed, k, subset_id, slots in pending:
            name = job_name(subject, h, seed, k)
            summary, model, flash_table, history = run_job(subject, h, seed, k, slots, e, x, plan, pool, trials, flashed,
                                                           source_cfg, cfg, main_cfg, epochs_k, device)
            summary['subset_id'] = subset_id
            torch.save(model.to('cpu').state_dict(), out / 'jobs' / (name + '.pt'))
            flash_table.to_csv(out / 'jobs' / (name + '_flashes.csv'), index=False)
            history.to_csv(out / 'jobs' / (name + '_history.csv'), index=False)
            (out / 'jobs' / (name + '.json')).write_text(json.dumps(summary, indent=2), encoding='utf-8')
            print(f"{name} subset={subset_id} E={summary['epoch_count_E']} auc={summary['flash_roc_auc']:.3f} "
                  f"correct={summary['correct_characters']}/6 {summary['train_seconds']:.0f}s", flush=True)
    assert all(file_hash(source / name) == digest for name, digest in provenance.items())
    expected = {job_name(s, j[0], j[1], j[2]) for s in all_subjects
                for j in job_list(subset_plan[subset_plan.subject_id.eq(s)], cfg)}
    done = {p.stem for p in (out / 'jobs').glob('*.json')}
    if args.seeds is None and expected <= done:
        summarize(out, cfg, all_subjects, main_cfg)
    else:
        print(f'{len(expected - done)} jobs remain; summary is written when all are done', flush=True)


if __name__ == '__main__':
    main()
