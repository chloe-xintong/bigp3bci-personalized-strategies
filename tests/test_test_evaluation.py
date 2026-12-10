"""Unit tests for the final Test evaluation helpers and config (no data files are read)."""
from pathlib import Path
import json
import sys
import unittest
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bigp3bci_test_evaluation import (CELLS, LinearSwlda, compare_scores, static_character_valid, dyn_character_valid,
                                      character_table, flash_metrics, character_accuracy, bootstrap_mean,
                                      paired_binomial, interval_verdict, binomial_verdict)
from bigp3bci_swlda import window_features
from bigp3bci_feature_variants import soft_clip

FEATURES = dict(channels=[f'C{i}' for i in range(16)], window_seconds=.05, windows_per_channel=16)
CONFIG = json.loads((ROOT / 'configs/test_evaluation.json').read_text(encoding='utf-8'))


class LinearSwldaTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.epochs = rng.normal(0, 20e-6, size=(12, 16, 205))
        self.epochs[3, 2, 10] = np.nan
        self.w = rng.normal(size=256)

    def test_scores_match_window_features_and_skip_unscorable_rows(self):
        model = LinearSwlda(self.w, .5)
        scorable = np.ones(12, bool)
        scorable[5] = False
        scores = model.score(self.epochs, 256., FEATURES, scorable)
        x, _ = window_features(self.epochs, 256., FEATURES)
        expected = x @ self.w + .5
        self.assertTrue(np.isnan(scores[3]) and np.isnan(scores[5]))
        ok = np.isfinite(scores)
        np.testing.assert_allclose(scores[ok], expected[ok], rtol=0, atol=1e-12)

    def test_soft_clip_is_applied_in_volts_before_window_means(self):
        center, scale = np.zeros(16), np.full(16, 10e-6)
        model = LinearSwlda(self.w, 0., center, scale)
        scores = model.score(self.epochs, 256., FEATURES, np.ones(12, bool))
        x, _ = window_features(soft_clip(self.epochs, center, scale), 256., FEATURES)
        ok = np.isfinite(scores)
        np.testing.assert_allclose(scores[ok], (x @ self.w)[ok], rtol=0, atol=1e-12)

    def test_probability_needs_a_calibrator(self):
        self.assertIsNone(LinearSwlda(self.w, 0.).probability(np.zeros(3)))
        cal = dict(slope=1., intercept=0., score_mean=0., score_scale=1.)
        p = LinearSwlda(self.w, 0., calibrator=cal).probability(np.array([0., np.nan]))
        self.assertAlmostEqual(p[0], .5)
        self.assertTrue(np.isnan(p[1]))


class ReconstructionCheckTests(unittest.TestCase):
    def test_compare_scores(self):
        saved = np.array([.1, np.nan, .3])
        self.assertTrue(compare_scores(saved + 1e-8, saved, 1e-6)['passed'])
        self.assertFalse(compare_scores(saved + 1e-3, saved, 1e-6)['passed'])
        self.assertFalse(compare_scores(np.array([.1, .2, .3]), saved, 1e-6)['passed'])  # different scored rows


class CharacterValidityTests(unittest.TestCase):
    def test_static_uses_the_fixed_train_standard(self):
        self.assertTrue(static_character_valid(126, 14, [5] * 126, 0, True))
        self.assertFalse(static_character_valid(125, 14, [5] * 125, 0, True))
        self.assertFalse(static_character_valid(126, 13, [5] * 126, 0, True))
        self.assertFalse(static_character_valid(126, 14, [5] * 125 + [6], 0, True))
        self.assertFalse(static_character_valid(126, 14, [5] * 126, 1, True))
        self.assertFalse(static_character_valid(126, 14, [5] * 126, 0, False))

    def test_dyn_accepts_any_flash_count(self):
        self.assertTrue(dyn_character_valid([7] * 30, ['non-target'] * 26 + ['target'] * 4, range(1, 31), True))
        self.assertFalse(dyn_character_valid([7] * 30, ['non-target'] * 30, range(1, 31), True))
        self.assertFalse(dyn_character_valid([7] * 29 + [8], ['non-target'] * 29 + ['target'], range(1, 31), True))
        self.assertFalse(dyn_character_valid([7] * 3, ['target', 'unknown', 'non-target'], [1, 2, 3], True))
        self.assertFalse(dyn_character_valid([7] * 3, ['target', 'non-target', 'non-target'], [1, 0, 3], True))
        self.assertFalse(dyn_character_valid([7] * 3, ['target', 'non-target', 'non-target'], [1, 2, 3], False))

    def test_character_table(self):
        events = pd.DataFrame(dict(edf_name='a.edf', character_trial_id=[1] * 3 + [2] * 2 + [-1],
                                   character_boundary_known=[True] * 5 + [False], current_target=[4] * 5 + [0],
                                   label=['target', 'non-target', 'non-target', 'non-target', 'non-target', 'unknown'],
                                   stimulus_code=[1, 2, 3, 1, 2, 0]))
        t = character_table(events, 'dyn')
        self.assertEqual(t.character_key.tolist(), ['a_T01', 'a_T02'])
        self.assertEqual(t.valid.tolist(), [True, False])
        self.assertEqual(t.true_character_index.tolist(), [3, 3])
        with self.assertRaises(ValueError):
            character_table(events, 'dynbigram')


class MetricTests(unittest.TestCase):
    def test_flash_metrics_ignore_unscored(self):
        m = flash_metrics([1, 0, 0, 1], [2., 1., np.nan, 3.])
        self.assertEqual(m['flash_roc_auc'], 1.)
        self.assertEqual(m['scored_flashes'], 3)
        self.assertTrue(np.isnan(m['weighted_log_loss']))

    def test_character_accuracy_needs_decision_data(self):
        flashed = np.zeros((4, 36), bool)
        flashed[[0, 1], 2] = True
        flashed[[2, 3], 5] = True
        frame = pd.DataFrame(dict(character_key='c', true_character_index=2, decision_data_available=True), index=range(4))
        evidence = dict(minimum_active_flashes_per_character=1, minimum_inactive_flashes_per_character=1,
                        require_coverage_all_36_characters=False, tie_atol=1e-12)
        scores = np.array([3., 2., 0., 0.])
        self.assertTrue(character_accuracy(frame, flashed, scores, evidence).correct.iloc[0])
        frame.loc[1, 'decision_data_available'] = False
        self.assertFalse(character_accuracy(frame, flashed, scores, evidence).output_available.iloc[0])

    def test_bootstrap_is_reproducible_and_refuses_missing_values(self):
        a = bootstrap_mean([.1, .2, .3, .4], 1000, 20261126)
        self.assertEqual(a, bootstrap_mean([.1, .2, .3, .4], 1000, 20261126))
        self.assertAlmostEqual(a[0], .25)
        self.assertLessEqual(a[1], a[0])
        self.assertGreaterEqual(a[2], a[0])
        with self.assertRaises(ValueError):
            bootstrap_mean([.1, np.nan], 100, 1)

    def test_paired_binomial(self):
        r = paired_binomial([True, True, False, True], [False, True, False, False])
        self.assertEqual((r['second_only_correct'], r['first_only_correct']), (0, 2))
        self.assertAlmostEqual(r['accuracy_difference'], -.5)
        self.assertEqual(paired_binomial([True], [True])['paired_exact_binomial_p'], 1.)


class VerdictTests(unittest.TestCase):
    def test_interval_verdict(self):
        self.assertEqual(interval_verdict(.01, .05, .03, .02, .01, .03), 'replicates')
        self.assertEqual(interval_verdict(.01, .05, .03, .02, -.01, .03), 'not confirmed')
        self.assertEqual(interval_verdict(.01, .05, .03, -.02, -.03, -.01), 'inconsistent')
        self.assertEqual(interval_verdict(.01, .05, .03, 0., -.01, .01), 'not confirmed')
        self.assertTrue(interval_verdict(-.01, .05, .03, .02, .01, .03).startswith('not judged'))

    def test_binomial_verdict(self):
        self.assertEqual(binomial_verdict(-.1, .001, -.05, .01), 'replicates')
        self.assertEqual(binomial_verdict(-.1, .001, -.05, .2), 'not confirmed')
        self.assertEqual(binomial_verdict(-.1, .001, .05, .01), 'inconsistent')
        self.assertEqual(binomial_verdict(-.1, .001, 0., 1.), 'not confirmed')
        self.assertTrue(binomial_verdict(-.02, .2, -.05, .01).startswith('not judged'))


class ConfigTests(unittest.TestCase):
    def test_scope_matches_the_plan(self):
        self.assertEqual(CONFIG['session'], 'SE003')
        self.assertEqual(CONFIG['conditions'], {'primary': 'static', 'check': 'dyn'})
        self.assertEqual(len(CONFIG['subjects']), 10)
        self.assertEqual(set(CONFIG['sites']), set(CONFIG['subjects']))
        self.assertEqual(CELLS, [('current_only', 3), ('current_only', 6), ('current_only', 12),
                                 ('history_plus_current', 0), ('history_plus_current', 3),
                                 ('history_plus_current', 6), ('history_plus_current', 12)])

    def test_families_point_to_train_outputs_only(self):
        for name, f in CONFIG['families'].items():
            with self.subTest(family=name):
                self.assertTrue(f['models'].startswith('outputs/'))
                self.assertNotIn('test_evaluation', f['models'])
                self.assertIn(f['tolerance'], CONFIG['reconstruction_tolerance'])
                if f['kind'] == 'eegnet':
                    self.assertEqual(f['seeds'], [0, 1, 2, 3, 4])
                    # Each EEGNet family is scored on the device its training run used.
                    snapshot = json.loads((ROOT / f['models'] / 'config_snapshot.json').read_text())                         if (ROOT / f['models'] / 'config_snapshot.json').exists() else None
                    self.assertIn(f['device'], ('cpu', 'cuda'))
                    if snapshot is not None:
                        self.assertEqual(f['device'], snapshot['determinism'].get('device', 'cpu'))
        self.assertEqual(set(v for k, v in CONFIG['reconstruction_tolerance'].items() if k != 'note'), {1e-6})
        self.assertEqual({f['policy'] for f in CONFIG['families'].values() if f['kind'] == 'v3'}, {'A', 'B', 'C', 'A8'})
        self.assertEqual(CONFIG['statistics']['seed'], 20261126)
        self.assertEqual(CONFIG['statistics']['replicates'], 10000)

    def test_outputs_are_new_locations(self):
        outputs = CONFIG['outputs']
        self.assertEqual(len(set(outputs.values())), 4)
        for path in outputs.values():
            self.assertNotIn('swlda_all_studyf_v3', path)


if __name__ == '__main__':
    unittest.main()
