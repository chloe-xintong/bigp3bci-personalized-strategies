"""Grand-average target vs non-target ERP (slide 3), from the existing Train epochs.

Reads outputs/studyf_all_preprocessing/<EDF>/epochs_all.npz for the 90 Train EDFs (SE001-SE003) and
keeps policy A (faults_only) retained epochs from all_epoch_policy_decisions.csv, as in the main
analysis. Each EDF's processing record is checked with require_train_record before its epochs are used.

Epochs: 16 EEG channels, 256 Hz, 60 Hz notch (Q=30), 0.5-30 Hz causal Butterworth bandpass,
[onset, onset + 205 samples), no baseline correction.

Averaging: per subject, pool the three sessions and average targets and non-targets separately; then
average the 10 subject means. Top band: between-subject SE (n = 10). Bottom band: percentile 95% CI of
the difference wave from 10,000 subject bootstrap resamples (fixed seed).

Channel rule: Pz, unless the bootstrap CI of the Pz difference at its 250-500 ms peak includes 0; then
Cz. The peak is the maximum of the grand-average difference in [250, 500] ms; a maximum on either edge
is reported as a boundary value and the window is not widened. The window and rule are kept as
pre-set; because the largest positive difference at Pz falls before 250 ms, the in-window point is
labelled as the window maximum (not "P300 peak") and the largest positive difference over the whole
epoch is marked separately when it lies outside the window.

Writes docs/figures/erp_target_nontarget.png and refuses to overwrite it.
"""
from pathlib import Path
import json
import sys
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bigp3bci_data_policy import TRAIN_SPLIT, require_train_record  # noqa: E402

PRE = ROOT / 'outputs' / 'studyf_all_preprocessing'
OUT = ROOT / 'docs' / 'figures' / 'erp_target_nontarget.png'
POLICY = 'faults_only'
N_SAMPLES = 205
FS = 256.0
WINDOW_MS = (250.0, 500.0)
N_BOOT = 10_000
SEED = 20261210
PRIMARY, FALLBACK = 'EEG_Pz', 'EEG_Cz'
TARGET = dict(color='#D55E00', lw=2.0, label='Target')
NONTARGET = dict(color='#7F7F7F', lw=1.6, label='Non-target')
DIFF = dict(color='#222222', lw=1.8)
BAND_ALPHA = .22
TEXT = '#333333'


def load_decisions():
    cols = ['edf_name', 'event_index', 'subject_id', 'session_id', 'split', 'label', 'strategy', 'would_keep']
    d = pd.read_csv(PRE / 'all_epoch_policy_decisions.csv', usecols=cols)
    d = d[d.strategy == POLICY]
    if set(d.split) != {TRAIN_SPLIT}:
        raise ValueError(f'expected {TRAIN_SPLIT} epochs only, found {sorted(set(d.split))}')
    if set(d.label) != {'target', 'non-target'}:
        raise ValueError(f'unexpected labels {sorted(set(d.label))}')
    return d


def subject_means(decisions):
    """Return channels, subjects, means[subject, class(0=target,1=non-target), channel, sample], counts."""
    sums, counts, channels = {}, {}, None
    edfs = sorted(decisions.edf_name.unique())
    if len(edfs) != 90:
        raise ValueError(f'expected 90 Train EDFs, found {len(edfs)}')
    for edf in edfs:
        folder = PRE / Path(edf).stem
        require_train_record(json.loads((folder / 'processing_record.json').read_text(encoding='utf-8')))
        z = np.load(folder / 'epochs_all.npz')
        if float(z['sfreq']) != FS or z['eeg_v'].shape[-1] != N_SAMPLES:
            raise ValueError(f'{edf}: unexpected sampling rate or epoch length')
        ch = [str(c) for c in z['channels']]
        if channels is None:
            channels = ch
        elif ch != channels:
            raise ValueError(f'{edf}: channel order differs')
        rows = decisions[decisions.edf_name == edf]
        if rows.subject_id.nunique() != 1:
            raise ValueError(f'{edf}: more than one subject')
        subject = rows.subject_id.iloc[0]
        position = pd.Series(np.arange(len(z['event_index'])), index=z['event_index'])
        if not rows.event_index.isin(position.index).all():
            raise ValueError(f'{edf}: decisions refer to epochs not in epochs_all.npz')
        kept = rows[rows.would_keep.astype(bool)]
        sums.setdefault(subject, np.zeros((2, len(ch), N_SAMPLES)))
        counts.setdefault(subject, np.zeros(2, dtype=int))
        for k, label in enumerate(['target', 'non-target']):
            idx = position.loc[kept.event_index[kept.label == label]].to_numpy()
            x = z['eeg_v'][idx] * 1e6  # V -> uV
            if not np.isfinite(x).all():
                raise ValueError(f'{edf}: non-finite values in retained epochs')
            sums[subject][k] += x.sum(0)
            counts[subject][k] += len(idx)
    subjects = sorted(sums)
    means = np.stack([sums[s] / counts[s][:, None, None] for s in subjects])
    return channels, subjects, means, {s: counts[s] for s in subjects}


def peak(diff_mean, boot, times):
    in_window = np.flatnonzero((times >= WINDOW_MS[0]) & (times <= WINDOW_MS[1]))
    i = in_window[np.argmax(diff_mean[in_window])]
    low, high = np.percentile(boot[:, i], [2.5, 97.5])
    boundary = i in (in_window[0], in_window[-1])
    return dict(index=int(i), latency_ms=float(times[i]), amplitude_uv=float(diff_mean[i]),
                ci=(float(low), float(high)), boundary=bool(boundary), includes_zero=bool(low <= 0 <= high))


def main():
    if OUT.exists():
        sys.exit(f'{OUT.relative_to(ROOT)} already exists; not overwriting.')
    decisions = load_decisions()
    channels, subjects, means, counts = subject_means(decisions)
    n = len(subjects)
    if n != 10:
        raise ValueError(f'expected 10 subjects, found {n}')
    times = np.arange(N_SAMPLES) / FS * 1000.0
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, n, size=(N_BOOT, n))

    results = {}
    for name in (PRIMARY, FALLBACK):
        c = channels.index(name)
        diff = means[:, 0, c] - means[:, 1, c]
        boot = diff[draws].mean(1)
        results[name] = dict(c=c, diff=diff, boot=boot, peak=peak(diff.mean(0), boot, times))
    chosen = FALLBACK if results[PRIMARY]['peak']['includes_zero'] else PRIMARY
    r = results[chosen]
    c, p = r['c'], r['peak']
    short = chosen.replace('EEG_', '')

    for name in (PRIMARY, FALLBACK):
        q = results[name]['peak']
        print(f"{name}: peak {q['latency_ms']:.1f} ms, {q['amplitude_uv']:.3f} uV, 95% CI "
              f"[{q['ci'][0]:.3f}, {q['ci'][1]:.3f}], boundary={q['boundary']}, includes 0={q['includes_zero']}")
    print(f'channel used: {chosen}')
    for s in subjects:
        print(f'{s}: {counts[s][0]} target, {counts[s][1]} non-target')
    total = np.sum([counts[s] for s in subjects], axis=0)
    print(f'total: {total[0]} target, {total[1]} non-target')

    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(7.2, 6.8),
                                      gridspec_kw=dict(height_ratios=[1.25, 1], hspace=.08))
    for k, style in ((1, NONTARGET), (0, TARGET)):
        subj = means[:, k, c]
        m, se = subj.mean(0), subj.std(0, ddof=1) / np.sqrt(n)
        top.fill_between(times, m - se, m + se, color=style['color'], alpha=BAND_ALPHA, lw=0)
        top.plot(times, m, color=style['color'], lw=style['lw'], label=style['label'])
    top.axhline(0, color='#A6A6A6', lw=.8, zorder=0)
    top.set_ylabel('Amplitude (µV)')
    top.legend(frameon=False, loc='upper right', fontsize=9)
    top.set_title(f'Target vs non-target ERP at {short} (Train, n = {n} subjects)', fontsize=11, loc='left')

    low, high = np.percentile(r['boot'], [2.5, 97.5], axis=0)
    bottom.fill_between(times, low, high, color=DIFF['color'], alpha=.15, lw=0)
    bottom.plot(times, r['diff'].mean(0), color=DIFF['color'], lw=DIFF['lw'], label='Target − non-target')
    bottom.axhline(0, color='#595959', lw=.9, zorder=0)
    bottom.set_ylabel('Difference (µV)')
    bottom.set_xlabel('Time (ms, relative to stimulus onset)')

    diff_mean = r['diff'].mean(0)
    g = int(np.argmax(diff_mean))
    outside = not (WINDOW_MS[0] <= times[g] <= WINDOW_MS[1])
    print(f'largest positive difference over the epoch: {times[g]:.1f} ms, {diff_mean[g]:.3f} uV, '
          f'outside window={outside}')

    ymin, ymax = bottom.get_ylim()
    bottom.set_yticks(np.arange(np.ceil(ymin), np.floor(ymax) + 1))
    bottom.set_ylim(ymin, ymax + .4 * (ymax - ymin))  # headroom for the labels
    xt = bottom.get_xaxis_transform()
    bottom.plot(WINDOW_MS, [.97, .97], transform=xt, color='#8C8C8C', lw=1, clip_on=False)
    for edge in WINDOW_MS:
        bottom.plot([edge, edge], [.94, .97], transform=xt, color='#8C8C8C', lw=1, clip_on=False)
    bottom.text(np.mean(WINDOW_MS), .985, f'pre-set window {WINDOW_MS[0]:.0f}–{WINDOW_MS[1]:.0f} ms',
                transform=xt, ha='center', va='bottom', fontsize=7.5, color='#8C8C8C')
    for ax in (top, bottom):
        ax.axvline(p['latency_ms'], color=TEXT, ls=(0, (4, 3)), lw=1)
        if outside:
            ax.axvline(times[g], color='#8C8C8C', ls=(0, (1, 2)), lw=1)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#E6E6E6', lw=.6)
        ax.set_axisbelow(True)
    bottom.set_xlim(0, 800)
    bottom.set_xticks(np.arange(0, 801, 100))
    label = f"Max in window: {p['latency_ms']:.0f} ms, {p['amplitude_uv']:.2f} µV"
    if p['boundary']:
        label += ' (window boundary)'
    bottom.text(p['latency_ms'] + 8, .86, label, transform=xt, ha='left', va='top', fontsize=8.5, color=TEXT)
    if outside:
        bottom.text(times[g] - 8, .86, f'Largest positive\ndifference:\n{times[g]:.0f} ms, {diff_mean[g]:.2f} µV',
                    transform=xt, ha='right', va='top', fontsize=8.5, color='#595959')

    caption = (f'Grand-average ERPs at {short}, Train data only (n = {n}). Policy A retained epochs. '
               '0.5–30 Hz causal bandpass, 60 Hz notch, no baseline correction. Shaded bands: between-subject '
               'SE (top) and bootstrap 95% CI (bottom). The filter shifts the waveform later than a '
               'zero-phase filter would, so peak latencies are conservative.')
    if outside:
        caption += (f' Dashed line: maximum of the difference inside the pre-set {WINDOW_MS[0]:.0f}–'
                    f'{WINDOW_MS[1]:.0f} ms window (bracket). Dotted line: the largest positive difference '
                    f'({times[g]:.0f} ms), which falls before that window; the window was not changed.')
    if chosen != PRIMARY:
        caption += ' Cz is shown because the Pz peak interval included 0.'
    fig.text(.01, .005, textwrap.fill(caption, 118), fontsize=8, color=TEXT, va='bottom', ha='left')
    fig.subplots_adjust(left=.1, right=.97, top=.94, bottom=.23)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print(f'wrote {OUT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
