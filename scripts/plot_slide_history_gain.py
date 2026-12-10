"""Slide figures on the history benefit (slides 8-10), drawn from saved results only (no refitting).

Figure 1 (slide_k_equivalence): macro-average flash AUC against current calibration characters k (0-12),
SWLDA and EEGNet side by side, current only (grey) vs history + current (model colour). The history + current
k = 0 point is drawn on its own; a dashed line at its height meets the current-only curve where k current
characters match the history-only model (linear interpolation between neighbouring evaluated k).
Figure 2 (slide_history_gain_subjects_k3): per-subject history gain at k = 3 (history + current minus
current only), SWLDA and EEGNet, rows ordered by the SWLDA current-only k = 3 AUC; top row: macro mean and
95% interval.
Figure 3 (slide_history_gain_validation_vs_test_k3): the k = 3 history gain on Train validation and on the
frozen-model Static evaluation, from the saved T2 comparisons.

Inputs (policy A):
- outputs/swlda_calibration_budget_train_validation_v1/subject_results.csv
- outputs/eegnet_calibration_budget_v1/subject_results.csv (per-subject mean of 5 seeds)
- outputs/test_evaluation_v1/comparisons.csv (T2 rows; the Dyn condition is not drawn)
Intervals: subject bootstrap, 10,000 resamples, seed 20261126, percentile 95% (bootstrap_mean, as in the
calibration-budget and Test analyses); recomputed values are checked against the saved ones.
Writes three PNGs to docs/figures and refuses to overwrite any of them.
"""
from pathlib import Path
import sys
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bigp3bci_test_evaluation import bootstrap_mean  # noqa: E402

FIG = ROOT / 'docs' / 'figures'
NAMES = ['slide_k_equivalence', 'slide_history_gain_subjects_k3', 'slide_history_gain_validation_vs_test_k3']
REPLICATES, SEED = 10_000, 20261126
K_MAX = 12
MODELS = {
    'SWLDA': dict(color='#0072B2', marker='o'),
    'EEGNet': dict(color='#E69F00', marker='s'),
}
CURRENT = dict(color='#7F7F7F', marker='o')
TEXT, MUTED, ZERO = '#333333', '#595959', '#595959'
BAND_ALPHA = .15
AUC_LABEL = 'Macro-average flash AUC'
COMMON_NOTE = ('Policy A. Intervals: subject bootstrap 95% (10,000 resamples, percentile). '
               'AUC is the macro-average flash AUC, not character accuracy.')


def load_subject_auc():
    s = pd.read_csv(ROOT / 'outputs' / 'swlda_calibration_budget_train_validation_v1' / 'subject_results.csv')
    s = s[s.model_available.astype(bool)]
    e = pd.read_csv(ROOT / 'outputs' / 'eegnet_calibration_budget_v1' / 'subject_results.csv')
    tables = {}
    for name, frame in (('SWLDA', s), ('EEGNet', e)):
        frame = frame[frame.scheme.isin(['current_only', 'history_plus_current']) & (frame.k <= K_MAX)]
        t = frame.pivot_table(index='subject_id', columns=['scheme', 'k'], values='flash_roc_auc')
        if len(t) != 10 or t.isna().any().any():
            raise ValueError(f'{name}: expected complete per-subject AUC for 10 subjects')
        tables[name] = t
    if list(tables['SWLDA'].index) != list(tables['EEGNet'].index):
        raise ValueError('subject sets differ between models')
    return tables


def check(value, saved, what):
    if not np.allclose(value, saved, atol=1e-9):
        raise ValueError(f'{what}: recomputed {value} differs from saved {saved}')


def summaries(table, scheme):
    ks = sorted(k for sc, k in table.columns if sc == scheme)
    rows = [(k, *bootstrap_mean(table[(scheme, k)], REPLICATES, SEED)) for k in ks]
    return pd.DataFrame(rows, columns=['k', 'mean', 'low', 'high'])


def crossing(curve, level):
    """First k where the current-only mean curve reaches ``level`` (linear between evaluated k)."""
    k, m = curve.k.to_numpy(float), curve['mean'].to_numpy()
    for i in range(len(k) - 1):
        if m[i] < level <= m[i + 1]:
            return k[i] + (level - m[i]) / (m[i + 1] - m[i]) * (k[i + 1] - k[i])
    return np.nan


def caption(fig, text, width=120):
    fig.text(.01, .01, textwrap.fill(text, width), fontsize=8, color=TEXT, va='bottom', ha='left')


def style_axis(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)


def figure_k_equivalence(tables):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 5.4))
    results = {}
    for ax, (name, table) in zip(axes, tables.items()):
        color, marker = MODELS[name]['color'], MODELS[name]['marker']
        cur = summaries(table, 'current_only')
        hist = summaries(table, 'history_plus_current')
        h0, hk = hist[hist.k == 0].iloc[0], hist[hist.k > 0]
        for frame, c, m, lw, z in ((cur, CURRENT['color'], CURRENT['marker'], 1.6, 3), (hk, color, marker, 2.4, 4)):
            ax.fill_between(frame.k, frame.low, frame.high, color=c, alpha=BAND_ALPHA, lw=0, zorder=1)
            ax.plot(frame.k, frame['mean'], color=c, lw=lw, marker=m, ms=5, zorder=z)
        ax.errorbar(0, h0['mean'], yerr=[[h0['mean'] - h0.low], [h0.high - h0['mean']]], fmt=marker, color=color,
                    ms=8, mfc='white', mew=2, elinewidth=1.6, capsize=0, zorder=5)
        kx = crossing(cur, h0['mean'])
        results[name] = dict(level=float(h0['mean']), crossing=float(kx))
        ax.plot([0, kx], [h0['mean']] * 2, color=color, ls=(0, (4, 3)), lw=1.2, zorder=2)
        ax.plot([kx, kx], [0, h0['mean']], color=MUTED, ls=(0, (1, 2)), lw=1, zorder=2)
        ax.plot(kx, h0['mean'], 'o', ms=6, mfc='white', mec=TEXT, mew=1.3, zorder=6)
        ax.text(kx - .25, .575, f'k ≈ {kx:.1f} current\ncharacters match\nhistory only', fontsize=9,
                color=TEXT, ha='right', va='bottom')
        ax.set_title(name, loc='left', fontsize=12, color=TEXT)
        ax.set_xlim(-.6, K_MAX + .6)
        ax.set_xticks([0, 3, 6, 9, 12])
        ax.set_xlabel('Current calibration characters (k)')
        ax.grid(axis='y', color='#E6E6E6', lw=.6)
        style_axis(ax)
    hist_lines = tuple(Line2D([0], [0], color=MODELS[m]['color'], lw=2.4, marker=MODELS[m]['marker'], ms=5)
                       for m in tables)
    hist_points = tuple(Line2D([0], [0], color=MODELS[m]['color'], lw=0, marker=MODELS[m]['marker'], ms=8,
                               mfc='white', mew=2) for m in tables)
    fig.legend([Line2D([0], [0], color=CURRENT['color'], lw=1.6, marker=CURRENT['marker'], ms=5), hist_lines,
                hist_points, Line2D([0], [0], color=TEXT, lw=1.2, ls=(0, (4, 3)))],
               ['Current only', 'History + current (SWLDA / EEGNet)', 'History only, k = 0',
                'History-only level'],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=.6)}, ncol=4, frameon=False, fontsize=9,
               loc='upper left', bbox_to_anchor=(.06, .945))
    axes[0].set_ylabel(AUC_LABEL)
    low = min(min(summaries(t, s).low.min() for s in ('current_only', 'history_plus_current')) for t in tables.values())
    high = max(max(summaries(t, s).high.max() for s in ('current_only', 'history_plus_current')) for t in tables.values())
    axes[0].set_ylim(np.floor(low * 20) / 20, np.ceil(high * 20) / 20)
    for ax in axes:
        ax.set_ylim(axes[0].get_ylim())
    fig.suptitle('History data reduce the current characters needed', x=.01, ha='left', fontsize=13, color=TEXT)
    caption(fig, 'Train validation set: last 6 characters of each subject\'s SE003 Train session (n = 10 subjects); '
                 'history = SE001 + SE002 Train, current = first k SE003 Train characters, k = 0-12. Lines: mean over '
                 'subjects; bands: between-subject spread of the mean (not the paired gain, see slide 10). EEGNet: mean '
                 'of 5 seeds per subject, evaluated at k = 0, 3, 6, 12 only. The crossing is a linear interpolation '
                 'between neighbouring evaluated k. ' + COMMON_NOTE, 135)
    fig.subplots_adjust(left=.07, right=.98, top=.83, bottom=.27, wspace=.08)
    return fig, results


def figure_subject_gain(tables):
    s, e = tables['SWLDA'], tables['EEGNet']
    base = s[('current_only', 3)].sort_values()
    subjects = list(base.index)
    gains = {name: t[('history_plus_current', 3)] - t[('current_only', 3)] for name, t in tables.items()}
    summary = {name: bootstrap_mean(g, REPLICATES, SEED) for name, g in gains.items()}
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    n = len(subjects)
    y_sub = {subj: n - i for i, subj in enumerate(subjects)}  # lowest baseline at the top
    y_top = n + 1.6
    dodge = {'SWLDA': .14, 'EEGNet': -.14}
    ax.axhspan(n + .7, n + 2.5, color='#F2F2F2', lw=0, zorder=0)
    for name, style in MODELS.items():
        g = gains[name]
        ys = [y_sub[subj] + dodge[name] for subj in subjects]
        ax.plot([g[subj] for subj in subjects], ys, ls='none', marker=style['marker'], ms=7, color=style['color'],
                mec='white', mew=.8, zorder=4, label=name)
        mean, low, high = summary[name]
        ax.hlines(y_top + dodge[name], low, high, color=style['color'], lw=2, zorder=3)
        ax.plot(mean, y_top + dodge[name], marker='D', ms=9, color=style['color'], mec='white', mew=.8, zorder=4)
        ax.annotate(f'{mean:+.3f} [{low:+.3f}, {high:+.3f}]', (high, y_top + dodge[name]), xytext=(6, 0),
                    textcoords='offset points', va='center', fontsize=8, color=TEXT)
        for subj in subjects:
            if g[subj] < 0:
                ax.annotate(subj, (g[subj], y_sub[subj] + dodge[name]), xytext=(7, 0), textcoords='offset points',
                            ha='left', va='center', fontsize=8, color=TEXT)
    ax.axvline(0, color=ZERO, lw=1, zorder=2)
    ax.set_yticks([y_top] + [y_sub[subj] for subj in subjects])
    ax.set_yticklabels(['Macro mean'] + [f'{subj}   {base[subj]:.3f}' for subj in subjects])
    ax.get_yticklabels()[0].set_fontweight('bold')
    ax.set_ylim(.4, n + 2.5)
    ax.set_xlim(right=.23)
    ax.set_xlabel('History gain at k = 3 (flash AUC, history + current − current only)')
    ax.grid(axis='x', color='#E6E6E6', lw=.6)
    style_axis(ax)
    ax.legend(frameon=False, loc='lower right', fontsize=9)
    fig.suptitle('Per-subject history gain at k = 3', x=.01, ha='left', fontsize=13, color=TEXT)
    fig.text(.01, .925, 'Rows ordered by SWLDA current-only AUC at k = 3 (value after the subject ID), lowest first',
             fontsize=8.5, color=MUTED, ha='left')
    caption(fig, 'Train validation set (last 6 SE003 Train characters per subject, n = 10), k = 3. Points: each '
                 'subject\'s flash AUC difference; EEGNet values are the mean of 5 seeds. Top row: macro-average flash '
                 'AUC difference (diamond) and its subject bootstrap 95% interval. ' + COMMON_NOTE, 112)
    fig.subplots_adjust(left=.2, right=.97, top=.89, bottom=.17)
    return fig, dict(summary=summary, gains={k: v.to_dict() for k, v in gains.items()})


def figure_validation_vs_test(tables):
    c = pd.read_csv(ROOT / 'outputs' / 'test_evaluation_v1' / 'comparisons.csv')
    c = c[(c.code == 'T2') & (c.condition == 'static') & (c.k == 3)]
    keys = {'SWLDA': 'swlda_a', 'EEGNet': 'eegnet_a'}
    rows = {}
    for name, key in keys.items():
        r = c[c.comparison.str.contains(f'({key})', regex=False)]
        if len(r) != 1:
            raise ValueError(f'expected one T2 Static k = 3 row for {key}')
        r = r.iloc[0]
        t = tables[name]
        train = bootstrap_mean(t[('history_plus_current', 3)] - t[('current_only', 3)], REPLICATES, SEED)
        check(train, (r.train_mean, r.train_ci_low, r.train_ci_high), f'{name} Train-validation gain')
        rows[name] = {'Validation (Train)': train, 'Test (Static)': (r.mean_difference, r.ci_low, r.ci_high)}
    fig, ax = plt.subplots(figsize=(8, 3.9))
    sets = ['Validation (Train)', 'Test (Static)']
    y_set = {'Validation (Train)': 1, 'Test (Static)': 0}
    dodge = {'SWLDA': .13, 'EEGNet': -.13}
    for name, style in MODELS.items():
        for st in sets:
            mean, low, high = rows[name][st]
            y = y_set[st] + dodge[name]
            ax.hlines(y, low, high, color=style['color'], lw=2.2, zorder=3)
            ax.plot(mean, y, marker=style['marker'], ms=9, color=style['color'], mec='white', mew=.8, zorder=4,
                    label=name if st == sets[0] else None)
            text = f'{mean:+.3f} [{low:+.3f}, {high:+.3f}]'
            if low <= 0 <= high:
                text += '   interval includes 0'
            ax.annotate(text, (high, y), xytext=(6, 0), textcoords='offset points', va='center', fontsize=8.5,
                        color=TEXT, fontweight='bold' if low <= 0 <= high else 'normal')
    ax.axvline(0, color=ZERO, lw=1, zorder=2)
    ax.set_yticks([1, 0])
    ax.set_yticklabels(sets)
    ax.set_ylim(-.5, 1.5)
    ax.set_xlim(-.03, .2)
    ax.set_xlabel('History gain at k = 3 (Δ macro-average flash AUC, history + current − current only)')
    ax.grid(axis='x', color='#E6E6E6', lw=.6)
    style_axis(ax)
    ax.legend(frameon=False, loc='lower right', fontsize=9)
    fig.suptitle('History gain at k = 3: validation vs frozen-model evaluation', x=.01, ha='left', fontsize=13,
                 color=TEXT)
    caption(fig, 'Validation: last 6 SE003 Train characters per subject. Test (Static): the same frozen models scored '
                 'once on SE003 Static (12 characters per subject; one F_21 character excluded by rule), n = 10 '
                 'subjects, k = 3. ' + COMMON_NOTE, 118)
    fig.subplots_adjust(left=.19, right=.97, top=.86, bottom=.34)
    return fig, rows


def main():
    paths = [FIG / f'{name}.png' for name in NAMES]
    existing = [p for p in paths if p.exists()]
    if existing:
        sys.exit('already exists, not overwriting: ' + ', '.join(str(p.relative_to(ROOT)) for p in existing))
    tables = load_subject_auc()
    eegnet = pd.read_csv(ROOT / 'outputs' / 'eegnet_calibration_budget_v1' / 'overall_results.csv')
    for _, r in eegnet.iterrows():
        check(bootstrap_mean(tables['EEGNet'][(r.scheme, r.k)], REPLICATES, SEED),
              (r.macro_flash_roc_auc, r.flash_roc_auc_ci_low, r.flash_roc_auc_ci_high), f'EEGNet {r.scheme} k={r.k}')
    makers = [figure_k_equivalence, figure_subject_gain, figure_validation_vs_test]
    FIG.mkdir(parents=True, exist_ok=True)
    for path, make in zip(paths, makers):
        fig, info = make(tables)
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print(f'wrote {path.relative_to(ROOT)}')
        if make is figure_k_equivalence:
            for name, v in info.items():
                print(f"  {name}: history-only AUC {v['level']:.4f}, current-only crossing k = {v['crossing']:.2f}")
        elif make is figure_subject_gain:
            for name, (m, lo, hi) in info['summary'].items():
                print(f'  {name}: macro gain {m:+.4f} [{lo:+.4f}, {hi:+.4f}]')
        else:
            for name, d in info.items():
                for st, (m, lo, hi) in d.items():
                    print(f'  {name} {st}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]')


if __name__ == '__main__':
    main()
