"""Test evaluation figures, drawn from the saved CSVs of the single formal run (no rescoring).

Figure 1 (test_evaluation_verdicts): the pre-declared comparisons T1, T3 and T2/T3 (history). For each
cell, the Train-validation interval (grey circle) next to Test Static (blue diamond, primary) and Test
Dyn (vermillion triangle, blind check): subject-bootstrap mean and 95% CI. Faded cells have a Train
interval that includes 0, so the plan gives no verdict. A hollow marker is a judged cell whose Test
interval includes 0 ("not confirmed"). No cell reversed.
Figure 2 (test_evaluation_secondary): (a) T5, each model's Test Static AUC minus its own Train-validation
AUC; (b) v3 rejection policies, character accuracy of the same SE003 models on their Train validation
characters and on Test Static.
Reads outputs/test_evaluation_v1 and, for panel (b) only, the Train-only per-session character summary of
outputs/swlda_all_studyf_blink_sensitivity_v1.
"""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
TRAIN = dict(color='#6E6E6E', marker='o', label='Train validation (reference)')
STATIC = dict(color='#0072B2', marker='D', label='Test Static (primary, previously seen)')
DYN = dict(color='#D55E00', marker='^', label='Test Dyn (blind check)')
FADED = .28
NO_VERDICT = '#EDEDED'
DODGE = .24
NAMES = ['test_evaluation_verdicts', 'test_evaluation_secondary']
SCHEMES = [('current_only', 'current only'), ('history_plus_current', 'history + current')]
HISTORY = [('swlda_a', 'SWLDA (A)'), ('eegnet_a', 'EEGNet (A)'),
           ('swlda_at', 'SWLDA (AT)'), ('eegnet_at_gpu', 'EEGNet (AT-GPU)')]
FAMILIES = [('swlda_a', 'SWLDA A'), ('swlda_at', 'SWLDA AT'), ('eegnet_a', 'EEGNet A (CPU)'),
            ('eegnet_a_gpu', 'EEGNet A-GPU'), ('eegnet_at_gpu', 'EEGNet AT-GPU')]


def interval(ax, x, mean, low, high, style, alpha, hollow=False, ms=6):
    ax.vlines(x, low, high, color=style['color'], lw=1.6, alpha=alpha, zorder=3)
    ax.plot(x, mean, ls='none', marker=style['marker'], ms=ms, alpha=alpha, zorder=4,
            color=style['color'], mfc='white' if hollow else style['color'],
            mec=style['color'] if hollow else 'white', mew=1.4 if hollow else .8)


def counts(frame):
    judged = frame[~frame.verdict.str.startswith('not judged')]
    c = judged.verdict.value_counts()
    return f"{c.get('replicates', 0)}/{len(judged)} replicate"


def verdict_panel(ax, static, dyn, groups, title):
    """groups: list of (label, static rows, dyn rows) already sorted by k."""
    x, ticks, labels = 0., [], []
    ax.axhline(0, color='#595959', lw=.9, zorder=1)
    for g, (label, s_rows, d_rows) in enumerate(groups):
        start = x
        for (_, s), (_, d) in zip(s_rows.iterrows(), d_rows.iterrows()):
            assert s.k == d.k and s.train_mean == d.train_mean
            judged = not s.verdict.startswith('not judged')
            alpha = 1 if judged else FADED
            if not judged:
                ax.axvspan(x - .45, x + .45, color=NO_VERDICT, lw=0, zorder=0)
                ax.annotate('no verdict', (x, 1), xycoords=('data', 'axes fraction'), xytext=(0, -4),
                            textcoords='offset points', ha='center', va='top', fontsize=7.5, color='#595959')
            interval(ax, x - DODGE, s.train_mean, s.train_ci_low, s.train_ci_high, TRAIN, alpha, hollow=True)
            interval(ax, x, s.mean_difference, s.ci_low, s.ci_high, STATIC, alpha,
                     hollow=judged and s.verdict != 'replicates')
            interval(ax, x + DODGE, d.mean_difference, d.ci_low, d.ci_high, DYN, alpha,
                     hollow=judged and d.verdict != 'replicates')
            ticks.append(x)
            labels.append(f'k={int(s.k)}')
            x += 1
        ax.annotate(label, ((start + x - 1) / 2, 0), xycoords=('data', 'axes fraction'), xytext=(0, -22),
                    textcoords='offset points', ha='center', va='top', fontsize=8.5, color='#333333')
        if g:
            ax.axvline(start - .6, color='#D9D9D9', lw=.8, zorder=0)
        x += .2
    ax.set_xticks(ticks, labels, fontsize=8)
    ax.set_xlim(-.6, x - .6)
    faded = static.verdict.str.startswith('not judged').sum()
    note = f'; {faded} faded cells: no verdict (Train interval includes 0)' if faded else ''
    ax.set_title(f'{title}\nStatic {counts(static)}, Dyn {counts(dyn)}; none reversed{note}',
                 fontsize=10, loc='left')
    ax.grid(axis='y', alpha=.2)
    ax.tick_params(axis='x', length=0)


def plot_verdicts(comparisons, out):
    s_all = comparisons[comparisons.condition.eq('static')]
    d_all = comparisons[comparisons.condition.eq('dyn')]
    fig = plt.figure(figsize=(15, 9.4), layout='constrained')
    top, bottom = fig.subfigures(2, 1, hspace=.05)
    ax = top.subplots(1, 2, sharey=True)
    for a, code, title in [(ax[0], 'T1', 'T1  EEGNet − SWLDA, policy A (primary)'),
                           (ax[1], 'T3', 'T3  EEGNet AT-GPU − SWLDA AT (secondary)')]:
        s = s_all[s_all.code.eq(code) & s_all.scheme.notna()]
        d = d_all[d_all.code.eq(code) & d_all.scheme.notna()]
        groups = [(label, s[s.scheme.eq(sc)].sort_values('k'), d[d.scheme.eq(sc)].sort_values('k'))
                  for sc, label in SCHEMES]
        verdict_panel(a, s, d, groups, title)
    ax[0].set_ylabel('Paired AUC difference\n(mean, subject-bootstrap 95% CI)')
    a = bottom.subplots()
    s = s_all[s_all.scheme.isna()]
    d = d_all[d_all.scheme.isna()]
    groups = []
    for family, label in HISTORY:
        tag = f'({family})'
        groups.append((label, s[s.comparison.str.endswith(tag)].sort_values('k'),
                       d[d.comparison.str.endswith(tag)].sort_values('k')))
    verdict_panel(a, s, d, groups, 'T2 / T3  history + current − current only (T2: policy A; T3: AT)')
    a.set_ylabel('Paired AUC difference\n(mean, subject-bootstrap 95% CI)')
    handles = [Line2D([0], [0], color=st['color'], marker=st['marker'], lw=1.6, label=st['label'],
                      mfc='white' if st is TRAIN else st['color'], mec=st['color'])
               for st in (TRAIN, STATIC, DYN)]
    labels = [h.get_label() for h in handles]
    handles.append(Line2D([0], [0], color='#333333', marker='D', lw=0, mfc='white', mec='#333333'))
    labels.append('hollow Test marker: not confirmed (same sign, interval includes 0)')
    faded = tuple(Line2D([0], [0], color=st['color'], marker=st['marker'], lw=1.6, alpha=FADED,
                         mfc='white' if st is TRAIN else st['color'], mec=st['color'])
                  for st in (TRAIN, STATIC, DYN))
    handles.append((Patch(color=NO_VERDICT), *faded))
    labels.append('grey band, faded markers: the same three points, Train interval includes 0, no verdict')
    fig.legend(handles=handles, labels=labels, loc='outside lower center', ncol=2, frameon=False, fontsize=9.5,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=.3)}, handlelength=4)
    fig.suptitle('Test evaluation: pre-declared comparisons on Test vs Train validation | flash ROC-AUC, '
                 '10 subjects, SE003, single run', fontsize=12.5)
    save(fig, out, NAMES[0])


def plot_secondary(t5, v3, v3_train, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.4), width_ratios=[3, 2], layout='constrained')
    a.axvline(0, color='#595959', lw=.9, zorder=1)
    markers = {'current_only': 'o', 'history_plus_current': 's'}
    for row, (family, label) in enumerate(FAMILIES):
        part = t5[t5.family.eq(family)].sort_values(['scheme', 'k'])
        y = row + np.linspace(-.3, .3, len(part))
        for yi, (_, r) in zip(y, part.iterrows()):
            a.hlines(yi, r.ci_low, r.ci_high, color=STATIC['color'], lw=1, alpha=.45, zorder=2)
            a.plot(r.mean_difference, yi, ls='none', marker=markers[r.scheme], ms=5, color=STATIC['color'],
                   mec='white', mew=.6, zorder=3)
        a.annotate(f'{part.mean_difference.min():+.3f} to {part.mean_difference.max():+.3f}', (1, row),
                   xycoords=('axes fraction', 'data'), xytext=(6, 0), textcoords='offset points',
                   va='center', fontsize=8.5, color='#333333', annotation_clip=False)
    a.set_yticks(range(len(FAMILIES)), [f[1] for f in FAMILIES], fontsize=9.5)
    a.invert_yaxis()
    a.grid(axis='x', alpha=.2)
    a.set_xlabel('Test Static AUC − Train-validation AUC of the same model\n'
                 '(dot: mean over 10 subjects; line: subject-bootstrap 95% CI)', fontsize=9)
    a.legend(handles=[Line2D([0], [0], color=STATIC['color'], marker=m, lw=0, label=l)
                      for m, l in [('o', 'current only, k = 3/6/12'), ('s', 'history + current, k = 0/3/6/12')]],
             loc='upper center', bbox_to_anchor=(.5, -.2), ncol=2, fontsize=8.5, frameon=False)
    a.set_title('(a) T5  Test minus validation, 7 cells per model', fontsize=10.5, loc='left')

    policies = ['A', 'B', 'C', 'A8']
    test = v3.set_index('policy').loc[policies]
    train = v3_train.set_index('policy').loc[policies]
    x = np.arange(len(policies))
    for xs, frame, style, n, side in [(x - .15, train, TRAIN, 'validation_characters', -1),
                                      (x + .15, test, STATIC, 'characters', 1)]:
        acc = frame.correct_characters / frame[n]
        b.plot(xs, acc, ls='none', marker=style['marker'], ms=8, color=style['color'],
               mfc='white' if style is TRAIN else style['color'], mec=style['color'], mew=1.4, zorder=3)
        for xi, (p, r) in zip(xs, frame.iterrows()):
            b.annotate(f'{int(r.correct_characters)}/{int(r[n])}', (xi, r.correct_characters / r[n]),
                       xytext=(9 * side, 0), textcoords='offset points', ha='left' if side > 0 else 'right',
                       va='center', fontsize=8, color='#333333')
    b.set_xticks(x, ['A\nfaults only', 'B\n+ 150 µV PTP', 'C\n+ blink overlap', 'A8\n8 channels'], fontsize=9)
    b.set_ylim(.5, .9)
    b.set_xlim(-.7, len(policies) - .3)
    b.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    b.set_ylabel('Character accuracy (pooled)')
    b.grid(axis='y', alpha=.2)
    b.tick_params(axis='x', length=0)
    b.legend(handles=[Line2D([0], [0], color=TRAIN['color'], marker='o', lw=0, mfc='white',
                             label='Train validation, SE003 (6 characters × 10)'),
                      Line2D([0], [0], color=STATIC['color'], marker='D', lw=0, label='Test Static, SE003')],
             loc='lower left', fontsize=8.5, frameon=True, framealpha=.95)
    b.set_title('(b) v3 rejection policies, same SE003 models\nC − A and C − B replicate (exact binomial)',
                fontsize=10.5, loc='left')
    fig.suptitle('Test evaluation: secondary results', fontsize=12.5)
    save(fig, out, NAMES[1])


def save(fig, out, name):
    fig.savefig(out / f'{name}.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default='outputs/test_evaluation_v1')
    parser.add_argument('--v3-train', default='outputs/swlda_all_studyf_blink_sensitivity_v1/session_character_summary.csv')
    parser.add_argument('--figures', default='docs/figures')
    args = parser.parse_args()
    results, out = ROOT / args.results, ROOT / args.figures
    existing = [name for name in NAMES if (out / f'{name}.png').exists()]
    if existing:
        sys.exit(f'refusing to overwrite existing figures in {out}: {existing}')
    out.mkdir(parents=True, exist_ok=True)
    plot_verdicts(pd.read_csv(results / 'comparisons.csv'), out)
    sessions = pd.read_csv(ROOT / args.v3_train)
    v3_train = (sessions[sessions.session_id.eq('SE003')]
                .groupby('policy')[['validation_characters', 'correct_characters']].sum().reset_index())
    plot_secondary(pd.read_csv(results / 'test_minus_validation_auc.csv'),
                   pd.read_csv(results / 'v3_policy_results.csv'), v3_train, out)
    print('wrote', [str(out / f'{name}.png') for name in NAMES])


if __name__ == '__main__':
    main()
