"""Generate Study F preprocessing from Train EDFs without earlier manifests."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('_MNE_FAKE_HOME_DIR', str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import pandas as pd

from bigp3bci_data_policy import require_train_edf
from bigp3bci_expanded_pilot import process_expanded_file
from bigp3bci_policy_comparison import evaluate_policies
from bigp3bci_preprocessing import file_hash
from run_expanded_pilot import selection_manifest

SITES = {
    'F_03': 'ETSU', 'F_05': 'Duke', 'F_06': 'Duke', 'F_07': 'Duke',
    'F_08': 'Duke', 'F_20': 'ETSU', 'F_21': 'ETSU', 'F_23': 'ETSU',
    'F_24': 'ETSU', 'F_25': 'ETSU',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--edf', help='Exact EDF filename for a single-file smoke run')
    parser.add_argument('--output', type=Path, help='New directory under outputs/')
    args = parser.parse_args()
    default = 'studyf_preprocessing_smoke' if args.edf else 'studyf_all_preprocessing'
    out = (ROOT / (args.output or Path('outputs') / default)).resolve()
    output_root = (ROOT / 'outputs').resolve()
    if output_root not in out.parents:
        parser.error('--output must be a directory under outputs/')
    if args.edf and out == output_root / 'studyf_all_preprocessing':
        parser.error('A single-file run requires a separate output directory')
    if out.exists():
        parser.error(f'Output already exists: {out}')

    data = ROOT / 'data/raw/bigP3BCI-data/StudyF'
    cfg = json.loads((ROOT / 'configs/expanded_pilot.json').read_text())
    policy_cfg = json.loads((ROOT / 'configs/three_policy_comparison.json').read_text())
    pilot = set(selection_manifest(data, cfg).edf_name)
    paths = []
    for subject, site in SITES.items():
        for session in ('SE001', 'SE002', 'SE003'):
            edfs = sorted((data / subject / session / 'Train/CBCol').glob('*.edf'))
            if len(edfs) != 3:
                raise ValueError(f'Expected 3 Train EDFs for {subject} {session}')
            paths.extend((path, subject, session, site) for path in edfs)
    if {p for p, *_ in paths} != set(data.glob('*/SE*/Train/*/*.edf')):
        raise ValueError('Study F Train selection is not exhaustive')
    if args.edf:
        paths = [row for row in paths if row[0].name == args.edf]
        if len(paths) != 1:
            parser.error('--edf must match exactly one Study F Train EDF')

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.studyf-', dir=out.parent) as temp:
        stage = Path(temp) / out.name
        stage.mkdir()
        selection, records, decisions = [], [], []
        for index, (path, subject, session, site) in enumerate(paths, 1):
            require_train_edf(path)
            require_train_edf(path.resolve())
            print(f'[{index}/{len(paths)}] {path.name}', flush=True)
            folder = stage / path.stem
            process_expanded_file(path, site, cfg, folder, ROOT)
            record_path = folder / 'processing_record.json'
            record = json.loads(record_path.read_text())
            events = pd.read_csv(folder / 'epoch_candidates.csv', keep_default_na=False)
            raw_links = pd.read_csv(folder / 'raw_quality_epoch_links.csv', keep_default_na=False)
            blink_links = pd.read_csv(folder / 'blink_epoch_links.csv', keep_default_na=False)
            long_ptp = pd.read_csv(folder / 'epoch_ptp_long.csv')
            ptp = long_ptp.pivot(index='event_index', columns='channel', values='ptp_uv')
            ptp = ptp.reindex(index=events.event_index, columns=record['channels']).to_numpy()
            with np.load(folder / 'epochs_all.npz') as epochs:
                expected_shape = (len(events), len(record['channels']), record['epoch_samples'])
                if epochs['eeg_v'].shape != expected_shape:
                    raise ValueError(f'Unexpected epoch shape: {path.name}')
                if not np.array_equal(epochs['event_index'], events.event_index):
                    raise ValueError(f'Epoch/event ID mismatch: {path.name}')
            policies = evaluate_policies(
                events, ptp, raw_links, blink_links, record['channels'], record['sfreq'],
                record['n_samples'], cfg['blink_detector'], policy_cfg,
            )
            policies['in_frozen_pilot'] = path.name in pilot
            decisions.append(policies)
            identity = dict(edf_name=path.name, subject_id=subject, session_id=session, site=site)
            selection.append(dict(**identity, path=str(path), site_status='inferred'))
            records.append(dict(
                **identity, results_path=str((out / path.stem).relative_to(ROOT)),
                source_record_sha256=file_hash(record_path),
                epoch_table_sha256=file_hash(folder / 'epoch_candidates.csv'),
                blink_links_sha256=file_hash(folder / 'blink_epoch_links.csv'),
                in_frozen_pilot=path.name in pilot,
            ))
        pd.DataFrame(selection).to_csv(stage / 'selection_manifest.csv', index=False)
        pd.DataFrame(records).to_csv(stage / 'input_manifest.csv', index=False)
        pd.concat(decisions, ignore_index=True).to_csv(
            stage / 'all_epoch_policy_decisions.csv', index=False,
        )
        stage.rename(out)
    print(f'DONE: {len(paths)} Train EDF(s) written to {out}', flush=True)


if __name__ == '__main__':
    main()
