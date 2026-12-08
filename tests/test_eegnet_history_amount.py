from pathlib import Path
import json
import sys
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from run_eegnet_history_amount import round_half_up, job_list, job_name

CFG = json.loads((ROOT / 'configs/eegnet_history_amount.json').read_text())


class HistoryAmountJobTests(unittest.TestCase):
    def test_round_half_up(self):
        self.assertEqual(round_half_up(86.5), 87)
        self.assertEqual(round_half_up(83.5), 84)
        self.assertEqual(round_half_up(78.0), 78)
        self.assertEqual(round_half_up(80.49), 80)

    def test_config_epochs_follow_protocol_values(self):
        self.assertEqual({int(k): v for k, v in CFG['fixed_epochs'].items()}, {0: 78, 3: 87, 6: 80, 12: 84})

    def test_job_list_skips_undefined_h0_k0(self):
        plan = pd.DataFrame(dict(H=[0, 0, 2], seed=[0, 1, 0], subset_id=['000000', '000000', '000110'],
                                 history_slots=[float('nan'), float('nan'), '3;4']))
        jobs = job_list(plan, CFG)
        self.assertEqual(len(jobs), 3 + 3 + 4)
        self.assertNotIn((0, 0, 0), [(h, s, k) for h, s, k, _, _ in jobs])
        self.assertEqual([j[4] for j in jobs if j[0] == 2], ['3;4'] * 4)
        self.assertEqual([j[4] for j in jobs if j[0] == 0], [''] * 6)

    def test_job_names_are_unique_per_h_seed_k(self):
        names = {job_name('F_03', h, s, k) for h in range(7) for s in range(5) for k in (0, 3, 6, 12)}
        self.assertEqual(len(names), 7 * 5 * 4)


if __name__ == '__main__':
    unittest.main()
