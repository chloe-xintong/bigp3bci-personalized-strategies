"""Summarize the AT robustness analysis (docs/at_robustness_protocol.md).

Reads only finished Train-only outputs (no EEG, no Test) and writes the
pre-specified paired comparisons C1-C5 and the C1/C2 verdicts to a new
output directory. Every comparison is a within-subject difference,
bootstrapped over subjects exactly as in the runners (10,000 replicates,
seed 20261126, percentile 95% interval; a fresh generator per cell).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPLICATES, SEED = 10_000, 20261126
BUDGET_CELLS = [('current_only', 3), ('current_only', 6), ('current_only', 12),
                ('history_plus_current', 0), ('history_plus_current', 3),
                ('history_plus_current', 6), ('history_plus_current', 12)]
SOURCES = {
    'swlda_budget': {'A': 'outputs/swlda_calibration_budget_train_validation_v1',
                     'AT': 'outputs/at_swlda_calibration_budget_v1'},
    'swlda_history': {'A': 'outputs/history_amount_exploratory_v1',
                      'AT': 'outputs/at_swlda_history_amount_v1'},
    'eegnet_budget': {'A': 'outputs/eegnet_calibration_budget_v1',
                      'A-GPU': 'outputs/eegnet_calibration_budget_a_gpu_v1',
                      'AT-GPU': 'outputs/eegnet_calibration_budget_at_gpu_v1'},
    'eegnet_history': {'A': 'outputs/eegnet_history_amount_v1',
                       'A-GPU': 'outputs/eegnet_history_amount_a_gpu_v1',
                       'AT-GPU': 'outputs/eegnet_history_amount_at_gpu_v1'},
}


def bootstrap(values):
    v = np.asarray(values, float)
    if np.isnan(v).any():
        raise ValueError('Missing subject value in a paired comparison')
    rng = np.random.default_rng(SEED)
    means = v[rng.integers(0, len(v), size=(REPLICATES, len(v)))].mean(axis=1)
    return dict(subjects=len(v), mean_difference=float(v.mean()), ci_low=float(np.percentile(means, 2.5)),
                ci_high=float(np.percentile(means, 97.5)), subjects_positive=int((v > 0).sum()))


def check_completion(path):
    done = json.loads((ROOT / path / 'completion.json').read_text())
    if done.get('used_test', False) or done.get('test_used', False):
        raise ValueError(f'{path} reports Test use')


def load():
    """One long table: decoder, condition, design, subject_id, scheme/H, k, auc (and matched SWLDA for history)."""
    for group in SOURCES.values():
        for path in group.values():
            check_completion(path)
    frames = []
    for cond, path in SOURCES['swlda_budget'].items():
        d = pd.read_csv(ROOT / path / 'subject_results.csv')
        d = d[[(s, k) in BUDGET_CELLS for s, k in zip(d.scheme, d.k)]]
        frames.append(d.assign(decoder='SWLDA', condition=cond, design='budget', H=np.nan)
                      [['decoder', 'condition', 'design', 'subject_id', 'scheme', 'H', 'k', 'flash_roc_auc']])
    for cond, path in SOURCES['eegnet_budget'].items():
        d = pd.read_csv(ROOT / path / 'subject_results.csv')
        frames.append(d.assign(decoder='EEGNet', condition=cond, design='budget', H=np.nan)
                      [['decoder', 'condition', 'design', 'subject_id', 'scheme', 'H', 'k', 'flash_roc_auc']])
    for cond, path in SOURCES['swlda_history'].items():
        d = pd.read_csv(ROOT / path / 'subject_summary.csv').dropna(subset=['mean_auc'])
        frames.append(d.rename(columns={'mean_auc': 'flash_roc_auc'}).assign(
            decoder='SWLDA', condition=cond, design='history', scheme='')
            [['decoder', 'condition', 'design', 'subject_id', 'scheme', 'H', 'k', 'flash_roc_auc']])
    matched = []
    for cond, path in SOURCES['eegnet_history'].items():
        d = pd.read_csv(ROOT / path / 'subject_results.csv')
        frames.append(d.assign(decoder='EEGNet', condition=cond, design='history', scheme='')
                      [['decoder', 'condition', 'design', 'subject_id', 'scheme', 'H', 'k', 'flash_roc_auc']])
        matched.append(d.assign(condition=cond)[['condition', 'subject_id', 'H', 'k', 'flash_roc_auc',
                                                 'swlda_matched_flash_roc_auc']])
    long = pd.concat(frames, ignore_index=True)
    long['scheme'] = long.scheme.fillna('')
    long['H'] = long.H.astype('Int64')
    long['k'] = long.k.astype(int)
    return long, pd.concat(matched, ignore_index=True)


def cell_value(long, decoder, condition, design):
    d = long[long.decoder.eq(decoder) & long.condition.eq(condition) & long.design.eq(design)]
    if d.duplicated(['subject_id', 'scheme', 'H', 'k']).any():
        raise ValueError('Duplicate subject cell')
    return d


def paired(a, b, on, validate='one_to_one'):
    x = a.merge(b, on=on, suffixes=('_a', '_b'), validate=validate)
    if len(x) != len(a) or (validate == 'one_to_one' and len(x) != len(b)):
        raise ValueError('Comparison sides do not pair one to one')
    return x


def comparisons(long, matched):
    rows = []

    def add(code, decoder, condition, design, cells, label):
        for key, g in cells:
            scheme, h, k = key
            rows.append(dict(code=code, comparison=label, decoder=decoder, condition=condition, design=design,
                             scheme=scheme, H=h, k=k, **bootstrap(g.flash_roc_auc_a - g.flash_roc_auc_b)))

    budget_on = ['subject_id', 'scheme', 'k']
    hist_on = ['subject_id', 'H', 'k']
    # C1, budget: EEGNet - SWLDA, same condition (EEGNet A and A-GPU against SWLDA A; AT-GPU against SWLDA AT).
    for eeg, swl in [('A', 'A'), ('A-GPU', 'A'), ('AT-GPU', 'AT')]:
        x = paired(cell_value(long, 'EEGNet', eeg, 'budget')[budget_on + ['flash_roc_auc']],
                   cell_value(long, 'SWLDA', swl, 'budget')[budget_on + ['flash_roc_auc']], budget_on)
        add('C1', 'EEGNet - SWLDA', eeg, 'budget',
            [((s, pd.NA, k), g) for (s, k), g in x.groupby(['scheme', 'k'], sort=False)], 'EEGNet - SWLDA')
    # C1, history: same subsets, using the matched SWLDA mean stored by the EEGNet history runner.
    for cond, g0 in matched.groupby('condition', sort=False):
        g0 = g0.rename(columns={'flash_roc_auc': 'flash_roc_auc_a', 'swlda_matched_flash_roc_auc': 'flash_roc_auc_b'})
        add('C1', 'EEGNet - SWLDA', cond, 'history',
            [(('', h, k), g) for (h, k), g in g0.groupby(['H', 'k'])], 'EEGNet - SWLDA (same subsets)')
    # C2: history_plus_current - current_only at k = 3, 6, 12.
    for decoder, conds in [('SWLDA', ['A', 'AT']), ('EEGNet', ['A', 'A-GPU', 'AT-GPU'])]:
        for cond in conds:
            d = cell_value(long, decoder, cond, 'budget')
            x = paired(d[d.scheme.eq('history_plus_current') & d.k.gt(0)][['subject_id', 'k', 'flash_roc_auc']],
                       d[d.scheme.eq('current_only')][['subject_id', 'k', 'flash_roc_auc']], ['subject_id', 'k'])
            add('C2', decoder, cond, 'budget', [(('', pd.NA, k), g) for k, g in x.groupby('k')],
                'history_plus_current - current_only')
    # C3: H - H0 at k = 3, 6, 12.
    for decoder, conds in [('SWLDA', ['A', 'AT']), ('EEGNet', ['A', 'A-GPU', 'AT-GPU'])]:
        for cond in conds:
            d = cell_value(long, decoder, cond, 'history')
            x = paired(d[d.H.gt(0) & d.k.gt(0)][['subject_id', 'H', 'k', 'flash_roc_auc']],
                       d[d.H.eq(0)][['subject_id', 'k', 'flash_roc_auc']], ['subject_id', 'k'], 'many_to_one')
            add('C3', decoder, cond, 'history', [(('', h, k), g) for (h, k), g in x.groupby(['H', 'k'])],
                'H - H0')
    # C4: AT - A per cell. C5: A-GPU - A (CPU), EEGNet only.
    for code, decoder, a, b in [('C4', 'SWLDA', 'AT', 'A'), ('C4', 'EEGNet', 'AT-GPU', 'A-GPU'),
                                ('C5', 'EEGNet', 'A-GPU', 'A')]:
        for design, on, keys in [('budget', budget_on, ['scheme', 'k']), ('history', hist_on, ['H', 'k'])]:
            x = paired(cell_value(long, decoder, a, design)[on + ['flash_roc_auc']],
                       cell_value(long, decoder, b, design)[on + ['flash_roc_auc']], on)
            cells = [((key[0], pd.NA, key[1]) if design == 'budget' else ('', key[0], key[1]), g)
                     for key, g in x.groupby(keys, sort=False)]
            add(code, decoder, f'{a} - {b}', design, cells, f'{a} - {b}')
    out = pd.DataFrame(rows)
    out['H'] = out.H.astype('Int64')
    out['ci_excludes_zero'] = (out.ci_low > 0) | (out.ci_high < 0)
    return out


def verdicts(comp):
    """Protocol rule for C1 and C2 (and, descriptively, C3): compare each AT cell with the same cell under A."""
    rows = []
    reference = {'SWLDA': ('A', 'AT'), 'EEGNet': ('A', 'AT-GPU')}
    for code in ['C1', 'C2', 'C3']:
        c = comp[comp.code.eq(code)]
        for decoder in ['SWLDA', 'EEGNet', 'EEGNet - SWLDA']:
            d = c[c.decoder.eq(decoder)]
            if d.empty:
                continue
            a_cond, at_cond = ('A', 'AT-GPU') if decoder != 'SWLDA' else reference['SWLDA']
            key = ['design', 'scheme', 'H', 'k']
            a = d[d.condition.eq(a_cond)].set_index(key)
            at = d[d.condition.eq(at_cond)].set_index(key)
            gpu = d[d.condition.eq('A-GPU')].set_index(key) if decoder != 'SWLDA' else None
            for idx in a.index:
                ra, rt = a.loc[idx], at.loc[idx]
                if not ra.ci_excludes_zero:
                    verdict = 'A interval includes 0 (not tested)'
                elif np.sign(rt.mean_difference) != np.sign(ra.mean_difference):
                    verdict = 'does not hold (direction reversed)'
                elif rt.ci_excludes_zero:
                    verdict = 'holds'
                else:
                    verdict = 'weakens (interval includes 0)'
                row = dict(code=code, decoder=decoder, design=idx[0], scheme=idx[1], H=idx[2], k=idx[3],
                           a_mean=ra.mean_difference, a_ci_low=ra.ci_low, a_ci_high=ra.ci_high,
                           at_mean=rt.mean_difference, at_ci_low=rt.ci_low, at_ci_high=rt.ci_high,
                           at_subjects_positive=rt.subjects_positive, verdict=verdict)
                if gpu is not None:
                    rg = gpu.loc[idx]
                    row.update(a_gpu_mean=rg.mean_difference, a_gpu_ci_excludes_zero=bool(rg.ci_excludes_zero))
                rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='outputs/at_robustness_summary_v1')
    args = parser.parse_args()
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=False)
    long, matched = load()
    comp = comparisons(long, matched)
    verd = verdicts(comp)
    comp.to_csv(out / 'paired_comparisons.csv', index=False)
    verd.to_csv(out / 'verdicts.csv', index=False)
    counts = verd.groupby(['code', 'decoder', 'design', 'verdict']).size().rename('cells').reset_index()
    counts.to_csv(out / 'verdict_counts.csv', index=False)
    (out / 'completion.json').write_text(json.dumps(dict(
        used_test=False, sources=SOURCES, replicates=REPLICATES, seed=SEED,
        protocol='docs/at_robustness_protocol.md', comparisons=len(comp), verdict_cells=len(verd)), indent=2))
    print(counts.to_string(index=False))


if __name__ == '__main__':
    main()
