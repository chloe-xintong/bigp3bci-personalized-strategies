"""AT robustness analysis (docs/at_robustness_protocol.md): device option and soft-clip plumbing."""
from pathlib import Path
import hashlib
import json
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
import torch
from bigp3bci_eegnet import set_determinism, train_network, predict_proba, channel_standardizer, standardize
from bigp3bci_feature_variants import (check_soft_clip_config, soft_clip_params, soft_clip_record, soft_clip,
                                       robust_channel_scale, soft_clip_window_features)
from bigp3bci_swlda import window_features

CFG = json.loads((ROOT / 'configs/eegnet_calibration_budget.json').read_text())
AT_CFG = json.loads((ROOT / 'configs/eegnet_calibration_budget_at_gpu.json').read_text())
CLIP = AT_CFG['soft_clip']

# Digests of the CPU training below, computed with src/bigp3bci_eegnet.py as merged at 348953d
# (before the device option existed), in both the bigp3bci (2.15.0+cpu) and bigp3bci-gpu
# (2.15.0+cu132) environments.
GOLDEN = {'fixed': 'af57521f41e5aaf7b0aa094f0efac3e0710c2475e86f53a8b9c25960654404f9',
          'monitor': '0075e15ea6949176b76b2f831ff72653b8024b85ed2c6928e5f6a98bcdde2ee7'}


def golden_data():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((200, 16, 205)).astype(np.float32)
    y = (np.arange(200) % 6 == 0).astype(int)
    x[y == 1, :, 60:90] += 0.8
    xh = rng.standard_normal((70, 16, 205)).astype(np.float32)
    yh = (np.arange(70) % 6 == 0).astype(int)
    return x, y, xh, yh


def digest(model, p, history):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    h.update(np.asarray(p, np.float64).tobytes())
    h.update(np.asarray([r['train_loss'] for r in history], np.float64).tobytes())
    return h.hexdigest()


class DeviceOptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        set_determinism(1)

    @unittest.skipUnless(torch.__version__.split('+')[0] == '2.15.0', 'golden digests recorded with torch 2.15.0')
    def test_cpu_training_is_bit_identical_to_pre_device_code(self):
        x, y, xh, yh = golden_data()
        for device in [None, 'cpu']:
            kw = {} if device is None else dict(device=device)
            m, hist, _ = train_network(x, y, CFG, 3, 4, **kw)
            self.assertEqual(digest(m, predict_proba(m, xh), hist), GOLDEN['fixed'])
            m, hist, best = train_network(x, y, CFG, 3, 5, monitor=(xh, yh), **kw)
            self.assertEqual(best, 1)
            self.assertEqual(digest(m, predict_proba(m, xh), hist), GOLDEN['monitor'])

    def test_unknown_device_is_refused(self):
        with self.assertRaises(ValueError):
            set_determinism(1, 'mps')

    @unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
    def test_cuda_training_repeats_exactly_and_returns_cpu_probabilities(self):
        set_determinism(1, 'cuda')
        x, y, xh, _ = golden_data()
        runs = []
        for _ in range(2):
            m, hist, _ = train_network(x, y, CFG, 3, 3, device='cuda')
            p = predict_proba(m, xh)
            self.assertIsInstance(p, np.ndarray)
            runs.append(digest(m, p, hist))
        self.assertEqual(runs[0], runs[1])


class SoftClipTests(unittest.TestCase):
    def test_configs_use_the_frozen_constants(self):
        names = ['eegnet_calibration_budget_at_gpu.json', 'eegnet_history_amount_at_gpu.json',
                 'at_swlda_calibration_budget.json', 'at_swlda_history_amount.json']
        clips = [json.loads((ROOT / 'configs' / n).read_text())['soft_clip'] for n in names]
        self.assertTrue(all(c == clips[0] for c in clips))
        self.assertIs(check_soft_clip_config(clips[0]), clips[0])
        self.assertIsNone(check_soft_clip_config(None))
        blink = json.loads((ROOT / 'configs/swlda_all_studyf_blink_sensitivity.json').read_text())['variants']['AT']['soft_clip']
        for key in ['multiplier', 'mad_to_sd']:
            self.assertEqual(clips[0][key], blink[key])
            with self.assertRaises(ValueError):
                check_soft_clip_config(dict(clips[0], **{key: clips[0][key] + .5}))

    def test_a_configs_have_no_soft_clip_and_gpu_configs_use_cuda(self):
        for n in ['eegnet_calibration_budget.json', 'eegnet_calibration_budget_a_gpu.json', 'eegnet_history_amount_a_gpu.json',
                  'swlda_calibration_budget.json', 'history_amount_exploratory.json']:
            self.assertIsNone(json.loads((ROOT / 'configs' / n).read_text()).get('soft_clip'), n)
        for n in ['eegnet_calibration_budget_a_gpu.json', 'eegnet_calibration_budget_at_gpu.json']:
            d = json.loads((ROOT / 'configs' / n).read_text())
            self.assertEqual(d['determinism']['device'], 'cuda')
            for part in ['architecture', 'optimizer', 'stopping', 'seeds', 'schemes', 'statistics', 'policy']:
                self.assertEqual(d[part], CFG[part], part)

    def test_history_gpu_configs_fixed_epochs(self):
        from run_eegnet_history_amount import fixed_epochs
        recorded = {'a_gpu': {0: 74, 3: 79, 6: 73, 12: 83}, 'at_gpu': {0: 82, 3: 76, 6: 69, 12: 77}}
        for tag, e_k in recorded.items():
            d = json.loads((ROOT / f'configs/eegnet_history_amount_{tag}.json').read_text())
            self.assertEqual({int(k): v for k, v in d['fixed_epochs'].items()}, e_k)
            with self.assertRaisesRegex(ValueError, 'fixed_epochs is not set'):
                fixed_epochs(dict(d, fixed_epochs=None))
            if (ROOT / d['main_eegnet_experiment'] / 'seed_results.csv').exists():
                self.assertEqual(fixed_epochs(d), e_k)
                wrong = dict(d, fixed_epochs={str(k): v + 1 for k, v in e_k.items()})
                with self.assertRaisesRegex(ValueError, 'differ from the main run'):
                    fixed_epochs(wrong)

    def test_params_ignore_nonfinite_epochs_and_match_blink_scale(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(30, 3, 50))
        x[0, 1, 5] = np.nan
        center, scale = soft_clip_params(x, CLIP)
        c2, sd = robust_channel_scale(x[1:], 1.4826)
        np.testing.assert_array_equal(center, c2)
        np.testing.assert_array_equal(scale, 3.0 * sd)
        rec = soft_clip_record(center, scale, x, ['a', 'b', 'c'])
        self.assertEqual([r['channel'] for r in rec], ['a', 'b', 'c'])
        self.assertTrue(all(0 <= r['training_fraction_beyond_scale'] < .01 for r in rec))

    def test_eegnet_inputs_fit_on_training_only(self):
        from run_eegnet_calibration_budget import prepare_inputs
        rng = np.random.default_rng(2)
        fit = rng.normal(size=(40, 2, 20)).astype(np.float32)
        other = rng.normal(size=(10, 2, 20)).astype(np.float32)
        # Policy A: exactly the previous standardization.
        a_fit, (a_other,), record = prepare_inputs(fit, [other], None, ['a', 'b'])
        mean, sd = channel_standardizer(fit)
        np.testing.assert_array_equal(a_fit, standardize(fit, mean, sd))
        np.testing.assert_array_equal(a_other, standardize(other, mean, sd))
        self.assertIsNone(record)
        # AT: an extreme held-out epoch changes neither the clip nor the standardization.
        t_fit, (t_other,), record = prepare_inputs(fit, [other], CLIP, ['a', 'b'])
        spiked = other.copy()
        spiked[0] += 1e4
        t_fit2, (t_spiked,), record2 = prepare_inputs(fit, [spiked], CLIP, ['a', 'b'])
        np.testing.assert_array_equal(t_fit, t_fit2)
        np.testing.assert_array_equal(t_other[1:], t_spiked[1:])
        self.assertEqual(record, record2)
        center, scale = soft_clip_params(fit, CLIP)
        clipped = soft_clip(fit, center, scale)
        mean, sd = channel_standardizer(clipped)
        np.testing.assert_array_equal(t_fit, standardize(clipped, mean, sd))
        self.assertTrue(np.all(np.abs(t_spiked[0]) < np.abs(standardize(spiked[:1], mean, sd)[0]).max()))

    def test_swlda_window_features_fit_on_training_only(self):
        fcfg = dict(channels=['a', 'b'], windows_per_channel=4, window_seconds=.25)
        rng = np.random.default_rng(3)
        fit = rng.normal(size=(30, 2, 8)) * 1e-6
        other = rng.normal(size=(5, 2, 8)) * 1e-6
        f1, o1, c1, s1 = soft_clip_window_features(fit, other, 8., fcfg, CLIP)
        other[0] += 1.
        f2, o2, c2, s2 = soft_clip_window_features(fit, other, 8., fcfg, CLIP)
        np.testing.assert_array_equal(f1, f2)
        np.testing.assert_array_equal(c1, c2)
        np.testing.assert_array_equal(o1[1:], o2[1:])
        expected, _ = window_features(soft_clip(fit, c1, s1), 8., fcfg)
        np.testing.assert_array_equal(f1, expected)


if __name__ == '__main__':
    unittest.main()
