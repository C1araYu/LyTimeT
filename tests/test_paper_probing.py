import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from lytime_paper.probing import (evaluate_probe, fit_probe_ranking,
                                load_probe_artifact, predict_probe,
                                save_probe_artifact, validate_probe_artifact)
from lytime_paper.checkpoints import load_checkpoint, save_checkpoint
from lytime_paper.model import LyTimeT


def example():
    train = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=float)
    val = train * 2 + [3, -5]
    train = np.column_stack([train, np.ones(4)])
    val = np.column_stack([val, np.ones(4)])
    return train, 7 + 3 * train[:, :1], val, 7 + 3 * val[:, :1]


class ProbeTests(unittest.TestCase):
    def test_training_statistics_and_physical_probe_roundtrip(self):
        x, y, vx, vy = example()
        artifact = fit_probe_ranking(x, y, vx, vy, 1,
                                    train_ids=[[1, i] for i in range(4)],
                                    val_ids=[[2, i] for i in range(4)])
        self.assertEqual(artifact['selected_indices'], [0])
        self.assertEqual(artifact['latent_center'], [0, 0, 1])
        self.assertEqual(artifact['target_center'], [7])
        self.assertEqual(artifact['train_trajectory_ids'], [1])
        self.assertEqual(artifact['constant_latent_indices'], [2])
        np.testing.assert_allclose(predict_probe(vx, artifact), vy)
        self.assertLess(evaluate_probe(vx, vy, artifact, selected=True)['amse'], 1e-20)
        before = json.dumps(artifact, sort_keys=True)
        evaluate_probe(vx + [100, -200, 0], vy + 300, artifact)
        self.assertEqual(json.dumps(artifact, sort_keys=True), before)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'probe.json'
            save_probe_artifact(path, artifact)
            self.assertEqual(load_probe_artifact(path), artifact)

    def test_validation_changes_ranking_without_refitting_coefficients(self):
        x = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=float)
        y = x.sum(axis=1, keepdims=True)
        vx = np.array([[-2, 2], [-1, 1], [1, -1], [2, -2]], dtype=float)
        first = fit_probe_ranking(x, y, vx, vx[:, :1], 1)
        second = fit_probe_ranking(x, y, vx, vx[:, 1:], 1)
        self.assertEqual(first['selected_indices'], [0])
        self.assertEqual(second['selected_indices'], [1])
        self.assertEqual(first['univariate_coefficients'], second['univariate_coefficients'])
        self.assertEqual(first['full_probe_coefficients'], second['full_probe_coefficients'])

    def test_ties_and_split_validation(self):
        x = np.array([[-2, -2], [-1, -1], [1, 1], [2, 2]], dtype=float)
        y = x[:, :1]
        self.assertEqual(fit_probe_ranking(x, y, x, y, 2)['selected_indices'], [0, 1])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            fit_probe_ranking(x, y, x, y, 1, train_ids=[[1, i] for i in range(4)],
                              val_ids=[[1, i + 4] for i in range(4)])
        with self.assertRaisesRegex(ValueError, 'both'):
            fit_probe_ranking(x, y, x, y, 1, train_ids=[1] * 4)

    def test_selected_probe_uses_model_coordinate_order_not_importance_order(self):
        # An orthogonal factorial design makes coordinate 2 more predictive than 0.
        from itertools import product
        x = np.array(list(product((-1., 1.), repeat=4)))
        y = 4 * x[:, 2:3] + x[:, :1]
        artifact = fit_probe_ranking(x, y, 2 * x, 2 * y, 2)
        self.assertEqual(artifact['ranked_indices'][:2], [2, 0])
        self.assertEqual(artifact['selected_indices'], [0, 2])
        model = CheckpointTests.model()
        model.configure_selection(artifact['selected_indices'],
                                  artifact['latent_center'], artifact['latent_scale'])
        with torch.no_grad():
            features = model.active_state(torch.tensor(2 * x, dtype=torch.float32)).numpy()
        predictions = ((features @ np.asarray(artifact['selected_probe_coefficients']))
                       * artifact['target_scale'] + artifact['target_center'])
        np.testing.assert_allclose(predictions, 2 * y, atol=1e-12)
        np.testing.assert_allclose(predict_probe(2 * x, artifact, selected=True), predictions)

    def test_corrupt_artifacts_fail_validation(self):
        changes = [
            lambda a: a.update(method_version='legacy'),
            lambda a: a.update(schema_version=99),
            lambda a: a.update(schema_version=True),
            lambda a: a['latent_scale'].__setitem__(0, 0),
            lambda a: a['full_probe_coefficients'][0].__setitem__(0, float('nan')),
            lambda a: a.update(latent_dim=200),
            lambda a: a.update(selected_indices=[2]),
            lambda a: a.update(ranked_indices=[2, 1, 0]),
            lambda a: a.update(constant_latent_indices=[5]),
        ]
        artifact = fit_probe_ranking(*example(), 1)
        for index, change in enumerate(changes):
            with self.subTest(index=index):
                bad = copy.deepcopy(artifact)
                change(bad)
                with self.assertRaises(ValueError):
                    validate_probe_artifact(bad)

    def test_invalid_samples_and_constant_targets(self):
        x, y, vx, vy = example()
        with self.assertRaisesRegex(ValueError, 'finite'):
            fit_probe_ranking(x * np.nan, y, vx, vy, 1)
        with self.assertRaisesRegex(ValueError, 'variance'):
            fit_probe_ranking(x, np.ones_like(y), vx, vy, 1)
        with self.assertRaisesRegex(ValueError, 'constant'):
            fit_probe_ranking(x, y, vx, np.ones_like(vy), 1)


class CheckpointTests(unittest.TestCase):
    @staticmethod
    def model(latent_dim=4):
        return LyTimeT(image_size=(8, 8), patch_size=4, latent_dim=latent_dim,
                       embed_dim=4, depth=1, heads=1, max_frames=4,
                       transition_hidden_dim=4, decoder_channels=16)

    def test_phase_one_and_phase_two_state_and_freeze_roundtrip(self):
        torch.set_num_threads(1)
        for phase in (1, 2):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as folder:
                original = self.model()
                if phase == 2:
                    original.configure_selection([3, 1], [1, 2, 3, 4], [2, 3, 4, 5])
                path = Path(folder) / 'checkpoint.pt'
                training = {'completed_epoch': 3, 'torch_rng': torch.get_rng_state(),
                            'optimizer': {'state': {0: {'step': torch.tensor(3.)}},
                                          'param_groups': [{'params': [0], 'lr': .01}]},
                            'python_rng': (3, (1, 2), None)}
                save_checkpoint(path, original, phase=phase,
                                extra_metadata={'dataset': 'synthetic'}, training_state=training)
                loaded, meta = load_checkpoint(path, expected_phase=phase, return_metadata=True)
                self.assertEqual(loaded.phase, phase)
                self.assertEqual(meta['training_state']['completed_epoch'], 3)
                self.assertTrue(torch.equal(meta['training_state']['torch_rng'], training['torch_rng']))
                self.assertEqual(meta['extra_metadata'], {'dataset': 'synthetic'})
                self.assertEqual(loaded.config, original.config)
                for name, value in original.state_dict().items():
                    self.assertTrue(torch.equal(loaded.state_dict()[name], value), name)
                self.assertEqual(loaded.patch_embedding.weight.requires_grad, phase == 1)
                self.assertTrue(loaded.transition.net[1].weight.requires_grad)
                loaded.train()
                self.assertEqual(loaded.patch_embedding.training, phase == 1)
                inputs = torch.rand(1, 2, 3, 8, 8)
                original.eval()
                loaded.eval()
                with torch.no_grad():
                    expected, _ = original.forecast(inputs, 1)
                    actual, _ = loaded.forecast(inputs, 1)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_legacy_architecture_keys_and_selection_tampering_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'checkpoint.pt'
            model = self.model()
            torch.save({'state_dict': model.state_dict()}, path)
            with self.assertRaisesRegex(ValueError, 'legacy'):
                load_checkpoint(path)
            save_checkpoint(path, model)
            with self.assertRaisesRegex(ValueError, 'architecture'):
                load_checkpoint(path, model=self.model(latent_dim=3))
            with self.assertRaisesRegex(ValueError, 'phase'):
                load_checkpoint(path, expected_phase=2)
            payload = torch.load(path, weights_only=True)
            bad = copy.deepcopy(payload)
            bad['state_dict'].pop('transition.net.1.weight')
            torch.save(bad, path)
            with self.assertRaisesRegex(ValueError, 'keys mismatch'):
                load_checkpoint(path)
            bad = copy.deepcopy(payload)
            bad['selection']['center'][0] = 1
            torch.save(bad, path)
            with self.assertRaisesRegex(ValueError, 'coordinate system'):
                load_checkpoint(path)
            bad = copy.deepcopy(payload)
            bad['state_dict']['transition.net.1.weight'] = torch.zeros(1, 1)
            torch.save(bad, path)
            with self.assertRaisesRegex(ValueError, 'shape/dtype'):
                load_checkpoint(path)


if __name__ == '__main__':
    unittest.main()
