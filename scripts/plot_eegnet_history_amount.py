"""EEGNet vs SWLDA by historical data amount, drawn from saved CSVs (no refitting).

Figure 1 (eegnet_history_amount_auc): one column per k. Top: macro-mean validation flash
ROC-AUC against historical characters, EEGNet solid with filled markers, SWLDA dashed with open
markers, both on the same five subsets per H. No band on the top row: between-subject spread is
wide, so uncertainty is shown on the paired differences below (subject-bootstrap 95% CI).
Figure 2 (eegnet_history_amount_subjects): one panel per subject, k = 3 and k = 12, same encoding.
k colors come from bigp3bci_figure_style (k = 0 black, k = 3/6/12 one purple ramp).
Figure 3 (eegnet_fixed_vs_inner_epochs, post hoc and descriptive): the H = 0 and H = 6 cells repeat
the main run's current-only and history + current models with the same data and seeds; only the epoch
rule differs (fixed E_k here, inner-validation E there). Left: macro AUC per cell under both rules.
Right: per model, AUC difference (fixed - inner) against the inner-validation E (log scale).
Scheme colors follow bigp3bci_figure_style (current only gray, history + current blue).
"""
from pathlib import Path
import argparse
import json
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bigp3bci_figure_style import K_COLORS, K_MARKERS, BAND_ALPHA, SCHEMES

K_VALUES = [0, 3, 6, 12]
X_TICKS = list(range(0, 37, 6))
COMPARISON = 'EEGNet - SWLDA (same subsets)'


def k_title(k):
    return 'k = 0 (history only)' if k == 0 else f'k = {k} current characters'


def model_lines(ax, x, eegnet, swlda, k, ms=6):
    color = K_COLORS[k]
    ax.plot(x, eegnet, color=color, lw=2.2, marker=K_MARKERS[k], ms=ms, zorder=4)
    ax.plot(x, swlda, color=color, lw=1.3, ls=(0, (4, 2)), marker=K_MARKERS[k], ms=ms, mfc='white', zorder=3)


def legend_handles():
    return [Line2D([0], [0], color='#333333', lw=2.2, marker='o', label='EEGNet (mean of 5 seeded subsets)'),
            Line2D([0], [0], color='#333333', lw=1.3, ls=(0, (4, 2)), marker='o', mfc='white',
                   label='SWLDA (same subsets)')]


def plot(out):
    overall = pd.read_csv(out / 'overall_results.csv')
    paired = pd.read_csv(out / 'paired_differences.csv')
    paired = paired[paired.comparison.eq(COMPARISON) & paired.metric.eq('flash_roc_auc')]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.2), sharex=True, layout='constrained',
                             gridspec_kw=dict(height_ratios=[1.35, 1]))
    span = max(paired.ci_high.max(), 0) * 1.1
    for col, k in enumerate(K_VALUES):
        o = overall[overall.k.eq(k)].sort_values('H')
        top = axes[0, col]
        model_lines(top, o.history_characters, o.macro_flash_roc_auc, o.macro_swlda_matched_flash_roc_auc, k)
        top.set(ylim=(.70, .90), title=k_title(k), xlim=(-1.5, 37.5), xticks=X_TICKS)
        top.grid(axis='y', alpha=.2)
        p = paired[paired.k.eq(k)].merge(o[['H', 'history_characters']], on='H').sort_values('H')
        bottom = axes[1, col]
        bottom.axhline(0, color='#595959', lw=.9)
        bottom.fill_between(p.history_characters, p.ci_low, p.ci_high, color=K_COLORS[k], alpha=BAND_ALPHA * 1.6, lw=0)
        bottom.plot(p.history_characters, p.mean_difference, color=K_COLORS[k], lw=2, marker=K_MARKERS[k], ms=5)
        bottom.set(ylim=(-.01, span), xlabel='Historical characters (6 per file)')
        bottom.grid(axis='y', alpha=.2)
        if col:
            top.tick_params(labelleft=False)
            bottom.tick_params(labelleft=False)
        else:
            top.set_ylabel('Validation flash ROC-AUC\n(macro mean, 10 subjects)')
            bottom.set_ylabel('EEGNet − SWLDA AUC\n(subject-bootstrap 95% CI)')
    fig.legend(handles=legend_handles() + [Patch(color='#808080', alpha=.3, label='95% CI of the paired difference')],
               loc='outside lower center', ncol=3, fontsize=10, frameon=False)
    fig.suptitle('EEGNet-8,2 vs SWLDA by historical data amount | policy A, fixed epochs E_k, last six SE003 Train '
                 'characters as validation (exploratory)', fontsize=12.5)
    (out / 'figures').mkdir(exist_ok=True)
    fig.savefig(out / 'figures' / 'eegnet_history_amount_auc.png', dpi=160)
    fig.savefig(out / 'figures' / 'eegnet_history_amount_auc.pdf')
    plt.close(fig)


def plot_subjects(out, ks=(3, 12)):
    subject = pd.read_csv(out / 'subject_results.csv')
    subjects = sorted(subject.subject_id.unique())
    fig, axes = plt.subplots(2, 5, figsize=(20, 8.5), sharex=True, sharey=True, layout='constrained')
    for ax, s in zip(axes.flat, subjects):
        for k in ks:
            g = subject[subject.subject_id.eq(s) & subject.k.eq(k)].sort_values('H')
            model_lines(ax, g.history_characters, g.flash_roc_auc, g.swlda_matched_flash_roc_auc, k, ms=5)
        ax.axhline(.5, color='#A6A6A6', lw=.8, ls=':')
        ax.set_title(s, fontsize=12)
        ax.set(xticks=X_TICKS, xlim=(-1.5, 37.5), ylim=(.4, 1.0))
        ax.grid(axis='y', alpha=.2)
    for ax in axes[1]:
        ax.set_xlabel('Historical characters (6 per file)')
    for ax in axes[:, 0]:
        ax.set_ylabel('Validation flash ROC-AUC')
    handles = [Line2D([0], [0], color=K_COLORS[k], lw=2.2, marker=K_MARKERS[k], label=f'k = {k}') for k in ks]
    handles += legend_handles() + [Line2D([0], [0], color='#A6A6A6', lw=.8, ls=':', label='Chance (0.5)')]
    fig.legend(handles=handles, loc='outside lower center', ncol=len(handles), fontsize=10, frameon=False)
    fig.suptitle('EEGNet-8,2 vs SWLDA per subject by historical data amount | k = 3 and k = 12 | '
                 'each point: mean of 5 seeded subsets (one model each)', fontsize=13)
    fig.savefig(out / 'figures' / 'eegnet_history_amount_subjects.png', dpi=150)
    fig.savefig(out / 'figures' / 'eegnet_history_amount_subjects.pdf')
    plt.close(fig)


def matched_main(out):
    """Pair H = 0 / H = 6 models with the main run's current-only / history + current models."""
    cfg = json.loads((out / 'config_snapshot.json').read_text())
    main = pd.read_csv(ROOT / cfg['main_eegnet_experiment'] / 'seed_results.csv')
    fixed = pd.read_csv(out / 'seed_results.csv')
    fixed = fixed[fixed.H.isin([0, 6])].assign(scheme=lambda d: d.H.map({0: 'current_only', 6: 'history_plus_current'}))
    m = fixed.merge(main, on=['subject_id', 'scheme', 'k', 'seed'], suffixes=('_fixed', '_inner'), validate='one_to_one')
    if len(m) != len(main) or not (m.retained_training_epochs_fixed == m.retained_training_epochs_inner).all():
        raise ValueError('Fixed-epoch and main-run models do not pair one to one on the same training data')
    m['difference'] = m.flash_roc_auc_fixed - m.flash_roc_auc_inner
    return m


def plot_epoch_rule(out):
    m = matched_main(out)
    cells = [('current_only', k) for k in (3, 6, 12)] + [('history_plus_current', k) for k in (0, 3, 6, 12)]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), layout='constrained', gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax = axes[0]
    for i, (scheme, k) in enumerate(cells):
        g = m[m.scheme.eq(scheme) & m.k.eq(k)]
        subj = g.groupby('subject_id')[['flash_roc_auc_inner', 'flash_roc_auc_fixed']].mean().mean()
        color = SCHEMES[scheme]['color']
        ax.plot([i, i], [subj.flash_roc_auc_inner, subj.flash_roc_auc_fixed], color=color, lw=1.5, zorder=2)
        ax.plot(i, subj.flash_roc_auc_inner, 'o', ms=8, mfc='white', mec=color, mew=1.6, zorder=3)
        ax.plot(i, subj.flash_roc_auc_fixed, 'o', ms=8, color=color, mec='white', mew=.6, zorder=4)
        ax.annotate(f'{subj.flash_roc_auc_fixed - subj.flash_roc_auc_inner:+.3f}', (i, subj.max()),
                    xytext=(0, 8), textcoords='offset points', ha='center', fontsize=9, color='#333333')
    ax.set_xticks(range(len(cells)), [f'k = {k}' for _, k in cells])
    ax.axvline(2.5, color='#D9D9D9', lw=.8)
    ax.text(1, .03, 'Current only (H = 0)', transform=ax.get_xaxis_transform(), ha='center', fontsize=9,
            color='#595959')
    ax.text(4.5, .03, 'History S1 + S2 + current (H = 6)', transform=ax.get_xaxis_transform(), ha='center',
            fontsize=9, color='#595959')
    ax.set(ylim=(.77, .88), xlim=(-.6, len(cells) - .4), ylabel='Validation flash ROC-AUC (macro mean, 10 subjects)',
           title='Macro mean: same data and seeds, two epoch rules')
    ax.grid(axis='y', alpha=.2)
    ax.legend(handles=[Line2D([0], [0], marker='o', ls='none', ms=8, mfc='white', mec='#333333', mew=1.6,
                              label='Inner-validation E (main run)'),
                       Line2D([0], [0], marker='o', ls='none', ms=8, color='#333333', label='Fixed E_k (this run)')],
              loc='upper left', fontsize=9, frameon=False)
    ax = axes[1]
    ax.axvspan(78, 87, color='#E6E6E6', zorder=0)
    ax.text(82.5, .98, 'fixed E_k\n78–87', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=8.5,
            color='#595959')
    ax.axhline(0, color='#595959', lw=.9)
    for scheme in ('current_only', 'history_plus_current'):
        g = m[m.scheme.eq(scheme)]
        ax.scatter(g.epoch_count_E_inner, g.difference, s=22, color=SCHEMES[scheme]['color'], alpha=.7, lw=.4,
                   edgecolors='white', label=SCHEMES[scheme]['label'].replace(' (main design)', ''), zorder=3)
    ax.set_xscale('log')
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200], ['1', '2', '5', '10', '20', '50', '100', '200'])
    ax.set(xlabel='Epochs chosen by inner validation in the main run (log scale)',
           ylabel='AUC: fixed E_k − inner-validation E (per model)',
           title=f'Per model ({len(m)}): the gap comes from runs that stopped well before E_k')
    ax.grid(alpha=.2)
    ax.legend(loc='lower center', fontsize=9, frameon=False)
    fig.suptitle('EEGNet epoch rule: fixed E_k vs inner validation | post hoc, descriptive; '
                 'the main protocol keeps inner validation', fontsize=12.5)
    fig.savefig(out / 'figures' / 'eegnet_fixed_vs_inner_epochs.png', dpi=160)
    fig.savefig(out / 'figures' / 'eegnet_fixed_vs_inner_epochs.pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='outputs/eegnet_history_amount_v1')
    args = parser.parse_args()
    out = ROOT / args.output
    plot(out)
    plot_subjects(out)
    plot_epoch_rule(out)


if __name__ == '__main__':
    main()
