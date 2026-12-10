"""AT robustness figures, drawn from the saved summary CSVs (no refitting, no Test data).

Figure 1 (at_robustness_verdicts): the protocol's verdict comparisons. For every cell, the
subject-bootstrap mean and 95% CI under policy A (blue circle) and under AT (vermillion diamond),
side by side. Faded cells are those whose A interval already includes 0, so the protocol gives no
verdict there. Cells that weaken under AT are marked.
Figure 2 (at_robustness_effect_size): how large the AT change is. Per cell, AT - A for SWLDA and
EEGNet, next to A-GPU - A-CPU (the change from moving EEGNet to the GPU alone) and, for scale,
the EEGNet - SWLDA difference under A. Dots are cell means, thin lines their 95% CIs.
Both read only outputs/at_robustness_summary_v1 (scripts/summarize_at_robustness.py).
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
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
A = dict(color='#0072B2', marker='o', label='A (primary)')
AT = dict(color='#D55E00', marker='D', label='AT (tanh soft clip)')
GPU = dict(color='#7F7F7F', marker='s')
FADED = .28
DODGE = .2
NAMES = ['at_robustness_verdicts', 'at_robustness_effect_size']


def cells(frame, groups, within):
    """Order cells into labelled groups; return frame with x positions and group spans."""
    rows, spans, x = [], [], 0.
    for key, label in groups:
        part = frame
        for column, value in key.items():
            part = part[part[column].eq(value)]
        part = part.sort_values(within).copy()
        part['x'] = x + np.arange(len(part))
        spans.append((x, x + len(part) - 1, label))
        rows.append(part)
        x += len(part) + 1.2
    return pd.concat(rows), spans


def interval(ax, x, mean, low, high, style, alpha, ms=5.5):
    ax.vlines(x, low, high, color=style['color'], lw=1.6, alpha=alpha, zorder=3)
    ax.plot(x, mean, ls='none', marker=style['marker'], ms=ms, color=style['color'], mec='white', mew=.8,
            alpha=alpha, zorder=4)


def verdict_panel(ax, frame, groups, within, tick_label, title):
    frame, spans = cells(frame, groups, within)
    ax.axhline(0, color='#595959', lw=.9, zorder=1)
    for _, row in frame.iterrows():
        tested = not row.verdict.startswith('A interval includes 0')
        alpha = 1 if tested else FADED
        interval(ax, row.x - DODGE, row.a_mean, row.a_ci_low, row.a_ci_high, A, alpha)
        interval(ax, row.x + DODGE, row.at_mean, row.at_ci_low, row.at_ci_high, AT, alpha)
        if row.verdict.startswith('weakens'):
            ax.axvspan(row.x - .5, row.x + .5, color='#F2E6DC', zorder=0, lw=0)
            ax.annotate('weakens', (row.x, max(row.a_ci_high, row.at_ci_high)), xytext=(0, 6),
                        textcoords='offset points', ha='center', va='bottom', fontsize=8.5, color='#333333',
                        fontweight='bold')
    ax.set_xticks(frame.x, [tick_label(row) for _, row in frame.iterrows()], fontsize=7.5)
    for start, end, label in spans:
        ax.annotate(label, ((start + end) / 2, 0), xycoords=('data', 'axes fraction'), xytext=(0, -24),
                    textcoords='offset points', ha='center', va='top', fontsize=8.5, color='#333333')
        if start:
            ax.axvline(start - .6, color='#D9D9D9', lw=.8, zorder=0)
    ax.set_xlim(frame.x.min() - .7, frame.x.max() + .7)
    tested = frame[~frame.verdict.str.startswith('A interval includes 0')]
    counts = tested.verdict.str.split(' ').str[0].value_counts()
    summary = ', '.join(f'{counts.get(v, 0)} {v}' for v in ['holds', 'weakens', 'fails'] if counts.get(v, 0) or v == 'holds')
    ax.set_title(f'{title}\n{len(tested)} cells tested: {summary}', fontsize=10, loc='left')
    ax.grid(axis='y', alpha=.2)
    ax.tick_params(axis='x', length=0)


def plot_verdicts(verdicts, out):
    c1, c2, c3 = (verdicts[verdicts.code.eq(code)] for code in ['C1', 'C2', 'C3'])
    fig = plt.figure(figsize=(17, 9.6), layout='constrained')
    top, bottom = fig.subfigures(2, 1, hspace=.04)
    ax = top.subplots(1, 2, width_ratios=[8, 31], sharey=True)
    budget = c1[c1.design.eq('budget')]
    verdict_panel(ax[0], budget, [({'scheme': 'current_only'}, 'current only'),
                                  ({'scheme': 'history_plus_current'}, 'history + current')],
                  'k', lambda r: f'k={int(r.k)}', 'C1  EEGNet − SWLDA, calibration budget')
    history = c1[c1.design.eq('history')]
    verdict_panel(ax[1], history, [({'k': k}, f'k = {k}' + (' (history only)' if k == 0 else ''))
                                   for k in [0, 3, 6, 12]],
                  'H', lambda r: f'H{int(r.H)}', 'C1  EEGNet − SWLDA, historical data amount (H = history files)')
    ax[0].set_ylabel('Paired AUC difference\n(mean, subject-bootstrap 95% CI)')
    ax = bottom.subplots(1, 2, width_ratios=[8, 42], sharey=True)
    verdict_panel(ax[0], c2, [({'decoder': d}, d) for d in ['SWLDA', 'EEGNet']],
                  'k', lambda r: f'k={int(r.k)}', 'C2  history + current − current only')
    verdict_panel(ax[1], c3, [({'decoder': d, 'k': k}, f'{d}, k = {k}') for d in ['SWLDA', 'EEGNet']
                              for k in [3, 6, 12]],
                  'H', lambda r: f'H{int(r.H)}', 'C3  H − H0 (H = history files added to the same k current characters; H0 = current only)')
    ax[0].set_ylabel('Paired AUC difference\n(mean, subject-bootstrap 95% CI)')
    handles = [Line2D([0], [0], color=A['color'], marker=A['marker'], lw=1.6, label=A['label']),
               Line2D([0], [0], color=AT['color'], marker=AT['marker'], lw=1.6, label=AT['label']),
               Line2D([0], [0], color='#7F7F7F', marker='o', lw=1.6, alpha=FADED,
                      label='faded: A interval includes 0, no verdict'),
               Patch(color='#F2E6DC', label='shaded: weakens (AT interval includes 0, same sign)')]
    fig.legend(handles=handles, loc='outside lower center', ncol=4, frameon=False, fontsize=10)
    fig.suptitle('AT robustness: verdict comparisons under A and AT | validation flash ROC-AUC, 10 subjects, '
                 'Train data only (secondary analysis)', fontsize=12.5)
    save(fig, out, NAMES[0])


def plot_effect_size(paired, out):
    swlda_at = paired[paired.code.eq('C4') & paired.decoder.eq('SWLDA') & paired.design.eq('history')]
    rows = [
        ('C1 EEGNet − SWLDA under A\n(for scale)', paired[paired.code.eq('C1') & paired.condition.eq('A')], A),
        ('C4 SWLDA: AT − A', swlda_at, AT),
        ('C4 EEGNet: AT-GPU − A-GPU', paired[paired.code.eq('C4') & paired.decoder.eq('EEGNet')], AT),
        ('C5 EEGNet: A-GPU − A-CPU\n(GPU alone, no AT)', paired[paired.code.eq('C5')], GPU),
    ]
    fig, ax = plt.subplots(figsize=(11, 5.2), layout='constrained')
    rng = np.random.default_rng(0)
    ax.axvline(0, color='#595959', lw=.9, zorder=1)
    for position, (label, part, style) in enumerate(rows):
        y = position + rng.uniform(-.3, .3, len(part))
        ax.hlines(y, part.ci_low, part.ci_high, color=style['color'], lw=.9, alpha=.35, zorder=2)
        ax.plot(part.mean_difference, y, ls='none', marker=style['marker'], ms=5, color=style['color'],
                mec='white', mew=.6, zorder=3)
        low, high = part.mean_difference.min(), part.mean_difference.max()
        ax.annotate(f'{len(part)} cells, means {low:+.4f} to {high:+.4f}', (1, position),
                    xycoords=('axes fraction', 'data'), xytext=(6, 0), textcoords='offset points',
                    va='center', fontsize=8.5, color='#333333', annotation_clip=False)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9.5)
    legend = [Line2D([0], [0], color=A['color'], marker=A['marker'], lw=0, label='EEGNet − SWLDA under A (scale reference)'),
              Line2D([0], [0], color=AT['color'], marker=AT['marker'], lw=0, label='AT − A (C4)'),
              Line2D([0], [0], color=GPU['color'], marker=GPU['marker'], lw=0, label='A-GPU − A-CPU, no AT (C5)'),
              Line2D([0], [0], color='#999999', lw=.9, label='95% CI of that cell')]
    ax.legend(handles=legend, loc='lower right', fontsize=8.5, frameon=True, framealpha=.95)
    ax.invert_yaxis()
    ax.set_xlabel('Paired AUC difference per cell (dot: mean over 10 subjects; line: subject-bootstrap 95% CI)\n'
                  'SWLDA C4 uses the 27 historical-amount cells; its calibration-budget cells are the same models '
                  '(H0 and H6) and are not repeated.', fontsize=9)
    ax.grid(axis='x', alpha=.2)
    ax.set_title('How large is the AT change? Per-cell AT − A next to the GPU-only change and the EEGNet − SWLDA gap',
                 fontsize=11.5, loc='left')
    save(fig, out, NAMES[1])


def save(fig, out, name):
    fig.savefig(out / f'{name}.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--summary', default='outputs/at_robustness_summary_v1')
    parser.add_argument('--figures', default='docs/figures')
    args = parser.parse_args()
    summary, out = ROOT / args.summary, ROOT / args.figures
    existing = [name for name in NAMES if (out / f'{name}.png').exists()]
    if existing:
        sys.exit(f'refusing to overwrite existing figures in {out}: {existing}')
    out.mkdir(parents=True, exist_ok=True)
    plot_verdicts(pd.read_csv(summary / 'verdicts.csv'), out)
    plot_effect_size(pd.read_csv(summary / 'paired_comparisons.csv'), out)
    print('wrote', [str(out / f'{name}.png') for name in NAMES])


if __name__ == '__main__':
    main()
