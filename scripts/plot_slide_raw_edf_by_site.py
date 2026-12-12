"""Raw EDF signals from one Train file per site (slide 3): stored signal only, no project filtering.

Files (the same first-Train examples as plot_filter_site_examples.py):
- Duke: F_05_SE001_CBCol_Train02.edf
- ETSU: F_03_SE001_CBCol_Train01.edf
Each path comes from the file's processing record and is checked with require_train_record before reading.

Shown: 30-40 s, all 16 EEG channels in the EDF / earlier filter-figure order (F3, Fz, F4, ... Oz, top to
bottom), values exactly as stored in the EDF (converted to uV; no filtering, no detrending, no mean
removal). Within a site every channel shares one vertical scale; the two sites may differ, so each row
carries its own 25 uV scale bar.

Writes docs/figures/slide_raw_edf_by_site.png and refuses to overwrite it.
"""
from pathlib import Path
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('_MNE_FAKE_HOME_DIR', str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
from bigp3bci_continuous_qc import read_bigp3bci_edf  # noqa: E402
from bigp3bci_data_policy import require_train_record  # noqa: E402

PRE = ROOT / 'outputs' / 'studyf_all_preprocessing'
OUT = ROOT / 'docs' / 'figures' / 'slide_raw_edf_by_site.png'
SITES = [
    ('Duke', 'F_05_SE001_CBCol_Train02', 'acquisition filter already applied'),
    ('ETSU', 'F_03_SE001_CBCol_Train01', 'line noise at 60 Hz'),
]
START, STOP = 30.0, 40.0
SCALE_UV = 25.0
TRACE = '#27648c'
TEXT, MUTED = '#333333', '#595959'


def load(stem):
    record = json.loads((PRE / stem / 'processing_record.json').read_text(encoding='utf-8'))
    path = require_train_record(record)
    raw = read_bigp3bci_edf(path)
    channels = record['channels']
    if len(channels) != 16:
        raise ValueError(f'{stem}: expected 16 EEG channels')
    fs = float(raw.info['sfreq'])
    a, b = round(START * fs), round(STOP * fs)
    x = raw.get_data(picks=channels, start=a, stop=b) * 1e6  # V -> uV, stored values
    raw.close()
    if x.shape[1] != b - a or not np.isfinite(x).all():
        raise ValueError(f'{stem}: incomplete or non-finite data in {START}-{STOP} s')
    return channels, np.arange(a, b) / fs, x


def main():
    if OUT.exists():
        sys.exit(f'{OUT.relative_to(ROOT)} already exists; not overwriting.')
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 10.5), gridspec_kw=dict(hspace=.16))
    for ax, (site, stem, note) in zip(axes, SITES):
        channels, t, x = load(stem)
        spacing = max(SCALE_UV, float(np.quantile(np.abs(x), .99)) * 2.3)  # one scale for the whole site
        offset = np.arange(len(channels))[::-1] * spacing
        ax.plot(t, x.T + offset, lw=.5, color=TRACE)
        ax.set_yticks(offset)
        ax.set_yticklabels([c.removeprefix('EEG_') for c in channels], fontsize=8)
        ax.set_ylim(-spacing, offset[0] + spacing)
        ax.set_xlim(START, STOP)
        ax.tick_params(axis='y', length=0)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.set_title(f'{site} (EDF stored signal)', loc='left', fontsize=11, color=TEXT)
        ax.set_title(note, loc='right', fontsize=9, color=MUTED, style='italic')
        # 25 uV scale bar just right of the traces, bottom-aligned with the lowest channel
        xb = STOP + .12
        y0 = -spacing * .6
        ax.plot([xb, xb], [y0, y0 + SCALE_UV], color='black', lw=2, clip_on=False)
        ax.text(xb + .08, y0 + SCALE_UV / 2, f'{SCALE_UV:.0f} µV', ha='left', va='center', fontsize=8,
                color=TEXT, clip_on=False)
        print(f'{site}: {stem}, row spacing {spacing:.1f} uV')
    axes[-1].set_xlabel('Time (s)')
    fig.text(.01, .012, 'Raw EDF signals, Train files, 30–40 s, 16 channels.', fontsize=8.5, color=TEXT,
             ha='left', va='bottom')
    fig.subplots_adjust(left=.07, right=.9, top=.96, bottom=.075)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print(f'wrote {OUT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
