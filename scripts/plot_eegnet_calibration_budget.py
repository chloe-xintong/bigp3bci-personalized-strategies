"""EEGNet vs SWLDA calibration-budget figure, drawn from saved CSVs (no refitting).

Left: macro-mean validation flash ROC-AUC against k. Scheme colors follow
bigp3bci_figure_style (current only gray, main design blue); EEGNet is solid with
filled markers, SWLDA dashed with open markers. No band: between-subject spread
is wide, so uncertainty is shown on the paired differences instead.
Middle/right: per-subject EEGNet - SWLDA AUC for each k (ordinal purple ramp),
with the macro mean and its subject-bootstrap 95% CI.
Second figure (eegnet_vs_swlda_subjects): one panel per subject, AUC against k.
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bigp3bci_figure_style import SCHEMES, K_COLORS, K_MARKERS

TITLES = {'current_only': 'Current only', 'history_plus_current': 'History S1 + S2 + current (main design)'}


def load(out, cfg):
    eeg = pd.read_csv(out / 'subject_results.csv')
    sw = pd.read_csv(ROOT / cfg['swlda_comparison'] / 'subject_results.csv')
    keep = [(s, k) for s, ks in cfg['schemes'].items() for k in ks]
    sw = sw[[(s, k) in keep for s, k in zip(sw.scheme, sw.k)]]
    merged = eeg.merge(sw[['subject_id', 'scheme', 'k', 'flash_roc_auc']], on=['subject_id', 'scheme', 'k'],
                       suffixes=('_eegnet', '_swlda'), validate='one_to_one')
    if len(merged) != len(eeg):
        raise ValueError('SWLDA comparison is missing subject/scheme/k rows')
    merged['difference'] = merged.flash_roc_auc_eegnet - merged.flash_roc_auc_swlda
    overall = pd.read_csv(out / 'overall_results.csv')
    paired = pd.read_csv(out / 'paired_differences.csv')
    paired = paired[paired.comparison.eq('EEGNet - SWLDA') & paired.metric.eq('flash_roc_auc')]
    return merged, overall, paired


def plot(out, cfg):
    merged, overall, paired = load(out, cfg)
    subjects = sorted(merged.subject_id.unique())
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.4), layout='constrained',
                             gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    ax = axes[0]
    for scheme, ks in cfg['schemes'].items():
        style = SCHEMES[scheme]
        g = merged[merged.scheme.eq(scheme)].groupby('k')
        sw = g.flash_roc_auc_swlda.mean().reindex(ks)
        o = overall[overall.scheme.eq(scheme)].set_index('k').reindex(ks)
        ax.plot(ks, o.macro_flash_roc_auc, color=style['color'], lw=style['lw'] * .8, marker='o', ms=7,
                zorder=style['zorder'] + 1)
        ax.plot(ks, sw, color=style['color'], lw=1.3, ls=(0, (4, 2)), marker='o', ms=7, mfc='white',
                zorder=style['zorder'])
        ax.annotate(TITLES[scheme].replace(' (main design)', ''), (ks[-1], o.macro_flash_roc_auc.iloc[-1]),
                    xytext=(8, 6 if scheme == 'history_plus_current' else -10), textcoords='offset points',
                    fontsize=9, color='#333333', va='center')
    ax.set(xticks=[0, 3, 6, 12], xlim=(-.8, 16.5), ylim=(.70, .95), xlabel='Current calibration characters (k)',
           ylabel='Validation flash ROC-AUC (macro mean, 10 subjects)')
    ax.set_title('Macro mean (between-subject spread is wide; compare pairs at right)', fontsize=11)
    ax.grid(axis='y', alpha=.2)
    ax.legend(handles=[Line2D([0], [0], color='#333333', lw=2, marker='o', label='EEGNet (mean of 5 seeds)'),
                       Line2D([0], [0], color='#333333', lw=1.3, ls=(0, (4, 2)), marker='o', mfc='white',
                              label='SWLDA')], loc='lower right', fontsize=9, frameon=False)
    span = max(abs(merged.difference).max(), abs(paired.ci_low).max(), abs(paired.ci_high).max()) * 1.1
    rows = subjects + ['Macro mean']
    for ax, (scheme, ks) in zip(axes[1:], cfg['schemes'].items()):
        offset = {k: (i - (len(ks) - 1) / 2) * .18 for i, k in enumerate(ks)}
        ax.axvline(0, color='#595959', lw=.9)
        for i, subject in enumerate(subjects):
            for k in ks:
                d = merged[(merged.subject_id == subject) & (merged.scheme == scheme) & (merged.k == k)].difference.iloc[0]
                ax.plot(d, i + offset[k], marker=K_MARKERS[k], color=K_COLORS[k], ms=6, ls='none',
                        mec='white', mew=.6)
        i = len(subjects)
        ax.axhspan(i - .5, i + .5, color='#F0F0F0', zorder=0)
        for k in ks:
            p = paired[(paired.scheme == scheme) & (paired.k == k)].iloc[0]
            ax.plot([p.ci_low, p.ci_high], [i + offset[k]] * 2, color=K_COLORS[k], lw=2)
            ax.plot(p.mean_difference, i + offset[k], marker=K_MARKERS[k], color=K_COLORS[k], ms=8, ls='none',
                    mec='white', mew=.6)
        ax.set(yticks=range(len(rows)), yticklabels=rows, ylim=(len(rows) - .5, -.5), xlim=(-span, span),
               xlabel='EEGNet − SWLDA validation flash ROC-AUC')
        ax.set_title(TITLES[scheme], fontsize=11)
        ax.grid(axis='x', alpha=.2)
        ax.legend(handles=[Line2D([0], [0], marker=K_MARKERS[k], color=K_COLORS[k], ls='none', ms=7,
                                  label=f'k = {k}' + (' (history only)' if k == 0 else '')) for k in ks],
                  loc='lower left', fontsize=8.5, frameon=False)
    fig.suptitle('EEGNet-8,2 vs SWLDA by calibration budget | policy A, last six SE003 Train characters as validation | '
                 'macro row: mean with subject-bootstrap 95% CI', fontsize=12)
    (out / 'figures').mkdir(exist_ok=True)
    fig.savefig(out / 'figures' / 'eegnet_vs_swlda_auc.png', dpi=160)
    fig.savefig(out / 'figures' / 'eegnet_vs_swlda_auc.pdf')
    plt.close(fig)


def plot_subjects(out, cfg):
    """Per-subject AUC against k: EEGNet solid (seed mean, single seeds as faint dots), SWLDA dashed."""
    seeds = pd.read_csv(out / 'seed_results.csv')
    merged, _, _ = load(out, cfg)
    subjects = sorted(merged.subject_id.unique())
    fig, axes = plt.subplots(2, 5, figsize=(20, 8.5), sharex=True, sharey=True, layout='constrained')
    for ax, s in zip(axes.flat, subjects):
        for scheme, ks in cfg['schemes'].items():
            color = SCHEMES[scheme]['color']
            g = merged[(merged.subject_id == s) & (merged.scheme == scheme)].set_index('k').reindex(ks)
            d = seeds[(seeds.subject_id == s) & (seeds.scheme == scheme)]
            ax.scatter(d.k, d.flash_roc_auc, s=10, color=color, alpha=.35, lw=0, zorder=2)
            ax.plot(ks, g.flash_roc_auc_eegnet, color=color, lw=2.2, marker='o', ms=6, zorder=4)
            ax.plot(ks, g.flash_roc_auc_swlda, color=color, lw=1.2, ls=(0, (4, 2)), marker='o', ms=6, mfc='white',
                    zorder=3)
        ax.axhline(.5, color='#A6A6A6', lw=.8, ls=':')
        ax.set_title(s, fontsize=12)
        ax.set(xticks=[0, 3, 6, 12], ylim=(.4, 1.0))
        ax.grid(axis='y', alpha=.2)
    for ax in axes[1]:
        ax.set_xlabel('Current calibration characters (k)')
    for ax in axes[:, 0]:
        ax.set_ylabel('Validation flash ROC-AUC')
    handles = [Line2D([0], [0], color=SCHEMES['current_only']['color'], lw=2.2, label='Current only'),
               Line2D([0], [0], color=SCHEMES['history_plus_current']['color'], lw=2.2, label='History S1 + S2 + current'),
               Line2D([0], [0], color='#333333', lw=2.2, marker='o', label='EEGNet (mean of 5 seeds)'),
               Line2D([0], [0], color='#333333', lw=0, marker='o', ms=4, alpha=.4, label='EEGNet single seeds'),
               Line2D([0], [0], color='#333333', lw=1.2, ls=(0, (4, 2)), marker='o', mfc='white', label='SWLDA'),
               Line2D([0], [0], color='#A6A6A6', lw=.8, ls=':', label='Chance (0.5)')]
    fig.legend(handles=handles, loc='outside lower center', ncol=6, fontsize=10, frameon=False)
    fig.suptitle('EEGNet-8,2 vs SWLDA per subject | policy A, last six SE003 Train characters as validation', fontsize=13)
    (out / 'figures').mkdir(exist_ok=True)
    fig.savefig(out / 'figures' / 'eegnet_vs_swlda_subjects.png', dpi=150)
    fig.savefig(out / 'figures' / 'eegnet_vs_swlda_subjects.pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='outputs/eegnet_calibration_budget_v1')
    args = parser.parse_args()
    out = ROOT / args.output
    cfg = json.loads((out / 'config_snapshot.json').read_text())
    plot(out, cfg)
    plot_subjects(out, cfg)


if __name__ == '__main__':
    main()
