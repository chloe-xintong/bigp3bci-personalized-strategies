from pathlib import Path
import json
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch
from bigp3bci_eegnet import (EEGNet, build_model, inner_folds, channel_standardizer, standardize, train_network,
                             predict_proba, select_epoch_count, evaluate_scores, set_determinism)

CFG = json.loads((ROOT / 'configs/eegnet_calibration_budget.json').read_text())


def synthetic(n=192, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 16, 205)).astype(np.float32)
    y = np.zeros(n, int)
    y[::6] = 1
    x[y == 1, 10:13, 80:120] += 1.5  # a parietal "P300" bump
    return x, y


class EEGNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        set_determinism(1)

    def test_architecture_matches_protocol(self):
        model = build_model(CFG, 16, 205)
        self.assertEqual(model.n_features, 96)
        self.assertEqual(model.temporal.kernel_size, (1, 128))
        self.assertEqual(model.depthwise.out_channels, 16)
        self.assertEqual(model.depthwise.groups, 8)
        self.assertEqual(model.separable_depth.kernel_size, (1, 32))
        self.assertEqual(model.separable_point.out_channels, 16)
        model.eval()
        out = model(torch.zeros(3, 1, 16, 205))
        self.assertEqual(tuple(out.shape), (3, 2))

    def test_max_norm_constraints(self):
        model = EEGNet()
        with torch.no_grad():
            model.depthwise.weight.mul_(100)
            model.classifier.weight.mul_(100)
        model.apply_max_norm()
        depth = model.depthwise.weight.flatten(1).norm(dim=1)
        dense = model.classifier.weight.norm(dim=1)
        self.assertTrue(bool((depth <= 1 + 1e-5).all()))
        self.assertTrue(bool((dense <= .25 + 1e-5).all()))

    def test_inner_folds_cycle_within_each_session(self):
        session_of = {f'S1_{i}': 'SE001' for i in range(5)} | {f'S3_{i}': 'SE003' for i in range(4)}
        keys = [f'S1_{i}' for i in range(5)] + [f'S3_{i}' for i in range(4)]
        folds = inner_folds(keys, session_of)
        self.assertEqual([folds[k] for k in keys], [0, 1, 2, 0, 1, 0, 1, 2, 0])
        with self.assertRaises(ValueError):
            inner_folds(['a', 'a'], {'a': 'SE001'})

    def test_standardizer_uses_only_given_epochs(self):
        x, _ = synthetic(30)
        mean, sd = channel_standardizer(x[:20])
        z = standardize(x[:20], mean, sd)
        np.testing.assert_allclose(z.mean(axis=(0, 2)), 0, atol=1e-5)
        np.testing.assert_allclose(z.std(axis=(0, 2)), 1, atol=1e-4)
        with self.assertRaises(ValueError):
            channel_standardizer(np.full((2, 16, 205), np.nan))

    def test_same_seed_reproduces_weights_and_scores(self):
        x, y = synthetic()
        a, _, _ = train_network(x, y, CFG, seed=3, max_epochs=2)
        b, _, _ = train_network(x, y, CFG, seed=3, max_epochs=2)
        c, _, _ = train_network(x, y, CFG, seed=4, max_epochs=2)
        for (name, wa), wb in zip(a.state_dict().items(), b.state_dict().values()):
            self.assertTrue(torch.equal(wa, wb), name)
        np.testing.assert_array_equal(predict_proba(a, x), predict_proba(b, x))
        self.assertFalse(np.array_equal(predict_proba(a, x), predict_proba(c, x)))

    def test_fixed_epoch_training_runs_exactly_e_epochs(self):
        x, y = synthetic()
        _, history, best = train_network(x, y, CFG, seed=0, max_epochs=3)
        self.assertEqual([h['epoch'] for h in history], [1, 2, 3])
        self.assertEqual(best, 3)

    def test_early_stopping_reports_lowest_held_loss_epoch(self):
        x, y = synthetic(256)
        cfg = json.loads(json.dumps(CFG))
        cfg['stopping']['patience'] = 2
        _, history, best = train_network(x[:192], y[:192], cfg, seed=0, max_epochs=40, monitor=(x[192:], y[192:]))
        losses = {h['epoch']: h['held_weighted_log_loss'] for h in history}
        self.assertEqual(best, min(losses, key=lambda e: (losses[e], e)))
        self.assertLessEqual(len(history), 40)
        self.assertTrue(history[-1]['epoch'] == 40 or history[-1]['epoch'] - best >= 2)

    def test_epoch_count_is_fold_median(self):
        self.assertEqual(select_epoch_count([40, 12, 77]), 40)
        with self.assertRaises(ValueError):
            select_epoch_count([10, 11])

    def test_rejected_flashes_have_no_score_and_do_not_count(self):
        y = np.array([0, 1, 0, 1, 0])
        p = np.array([.1, .9, np.nan, np.nan, .2])
        m = evaluate_scores(y, p)
        self.assertEqual(m['flash_roc_auc'], 1.0)
        self.assertTrue(np.isfinite(m['weighted_log_loss']))

    def test_training_set_smaller_than_one_batch_is_refused(self):
        x, y = synthetic(60)
        with self.assertRaises(ValueError):
            train_network(x, y, CFG, seed=0, max_epochs=1)


if __name__ == '__main__':
    unittest.main()
