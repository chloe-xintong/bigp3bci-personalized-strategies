"""History-amount learning curves on Test static (post hoc), drawn from the saved CSVs of
outputs/test_history_amount_v1; nothing is rescored and no Test data are read.

Same layout as eegnet_history_amount_auc (Train validation), so the two can be shown side by side:
one column per k. Top: macro-mean Test flash ROC-AUC against historical characters, EEGNet solid with
filled markers, SWLDA dashed with open markers, both on the same five subsets per H. Bottom: EEGNet −
SWLDA with its subject-bootstrap 95% CI. Refuses to overwrite an existing figure.
"""
from pathlib import Path
import argparse
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from bigp3bci_figure_style import K_COLORS, K_MARKERS, BAND_ALPHA
from plot_eegnet_history_amount import K_VALUES, X_TICKS, COMPARISON, k_title, model_lines, legend_handles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default='outputs/test_history_amount_v1')
    parser.add_argument('--figure', default='docs/figures/test_history_amount_auc.png')
    args = parser.parse_args()
    out, target = ROOT / args.results, ROOT / args.figure
    if target.exists():
        raise FileExistsError(f'{target} exists; delete it first to redraw')
    overall = pd.read_csv(out / 'overall_results.csv')
    paired = pd.read_csv(out / 'paired_differences.csv')
    paired = paired[paired.comparison.eq(COMPARISON) & paired.metric.eq('flash_roc_auc')]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.2), sharex=True, layout='constrained',
                             gridspec_kw=dict(height_ratios=[1.35, 1]))
    span = max(paired.ci_high.max(), 0) * 1.1
    low = min(paired.ci_low.min(), 0) - .01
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
        bottom.set(ylim=(low, span), xlabel='Historical characters (6 per file)')
        bottom.grid(axis='y', alpha=.2)
        if col:
            top.tick_params(labelleft=False)
            bottom.tick_params(labelleft=False)
        else:
            top.set_ylabel('Test flash ROC-AUC\n(macro mean, 10 subjects)')
            bottom.set_ylabel('EEGNet − SWLDA AUC\n(subject-bootstrap 95% CI)')
    fig.legend(handles=legend_handles() + [Patch(color='#808080', alpha=.3, label='95% CI of the paired difference')],
               loc='outside lower center', ncol=3, fontsize=10, frameon=False)
    fig.suptitle('EEGNet-8,2 vs SWLDA by historical data amount | Test static, SE003, policy A, frozen Train models '
                 '(post hoc, second use of Test)', fontsize=12.5)
    fig.savefig(target, dpi=160)
    plt.close(fig)
    print(target.relative_to(ROOT).as_posix())


if __name__ == '__main__':
    main()
