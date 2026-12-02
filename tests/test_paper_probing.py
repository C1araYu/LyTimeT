import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from lytime_paper.probing import (GREEDY_RANKING_METHOD, RANKING_METHOD,
                                evaluate_probe, fit_probe_ranking,
                                load_probe_artifact, predict_probe,
                                save_probe_artifact, validate_probe_artifact,
                                fit_active_readout, predict_active_readout, evaluate_active_readout,
                                save_active_readout, load_active_readout, validate_active_readout)
from lytime_paper.checkpoints import load_checkpoint, save_checkpoint
from lytime_paper.model import LyTimeT


def example():
    train = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=float)
    val = train * 2 + [3, -5]
    train = np.column_stack([train, np.ones(4)])
    val = np.column_stack([val, np.ones(4)])
    return train, 7 + 3 * train[:, :1], val, 7 + 3 * val[:, :1]


class ProbeTests(unittest.TestCase):
    def test_large_state_offset_does_not_destroy_affine_rank(self):
        rng = np.random.default_rng(4)
        offset = np.array([-2e8, 3e7])
        x = offset + rng.normal(size=(4096, 2))
        vx = offset + rng.normal(size=(32, 2))
        weights = np.array([[2., -3.], [4., 1.]])
        target_center = np.array([7., -6.])
        y = (x - offset) @ weights + target_center
        vy = (vx - offset) @ weights + target_center
        raw_design = np.column_stack((x, np.ones(len(x))))
        raw_fitted, _, raw_rank, _ = np.linalg.lstsq(raw_design, y, rcond=None)
        self.assertLess(raw_rank, raw_design.shape[1])
        self.assertGreater(np.mean((raw_design @ raw_fitted - y) ** 2), 1.)
        arguments = dict(train_ids=[[0, t] for t in range(len(x))],
                         val_ids=[[1, t] for t in range(len(vx))], selected_indices=[0, 1])
        readout = fit_active_readout(x, y, vx, vy, **arguments)
        self.assertEqual(readout["design_rank"], 3)
        self.assertFalse(readout["design_rank_deficient"])
        self.assertEqual(readout["fit_solver"], "train_centered_affine_ols_v1")
        self.assertEqual(readout["design_coordinates"], "train_centered_active_states_with_intercept")
        np.testing.assert_allclose(readout["coefficients"], weights, atol=1e-12)
        np.testing.assert_allclose(readout["intercept"], target_center - offset @ weights, atol=1e-6)
        np.testing.assert_allclose(predict_active_readout(vx, readout), vy, atol=3e-7)
        # Neither validation states nor labels may influence the fit or centers.
        changed = fit_active_readout(x, y, vx + 1e6, vy * 3 + 12, **arguments)
        for key in ("coefficients", "intercept", "fit_state_center", "fit_target_center"):
            self.assertEqual(readout[key], changed[key])

    def test_current_readout_uses_train_only_intercept_and_exposes_state_contraction(self):
        x = np.array([[2, 3], [3, 3], [2, 4], [4, 5], [6, 3]], dtype=float)
        vx = np.array([[1, 6], [2, 2], [4, 1]], dtype=float)
        coefficients, intercept = np.array([[2, -3], [4, 1]]), np.array([7, -6])
        y, vy = x @ coefficients + intercept, vx @ coefficients + intercept
        arguments = dict(train_ids=[[0, t] for t in range(len(x))],
                         val_ids=[[1, t] for t in range(len(vx))], selected_indices=[2, 7],
                         source={"checkpoint_sha256": "a" * 64}, initial_train_states=x)
        readout = fit_active_readout(x, y, vx, vy, **arguments)
        changed = fit_active_readout(x, y, vx, 2 * vy + 5, **arguments)
        self.assertEqual(readout["coefficients"], changed["coefficients"])
        self.assertEqual(readout["intercept"], changed["intercept"])
        np.testing.assert_allclose(readout["coefficients"], coefficients, atol=1e-12)
        np.testing.assert_allclose(readout["intercept"], intercept, atol=1e-12)
        np.testing.assert_allclose(predict_active_readout(vx, readout), vy)
        self.assertLess(evaluate_active_readout(vx, vy, readout)["amse"], 1e-20)
        contracted = fit_active_readout(x * 1e-4, y, vx * 1e-4, vy, **arguments)
        np.testing.assert_allclose(contracted["coefficient_norm_per_target"],
                                   np.asarray(readout["coefficient_norm_per_target"]) * 1e4, rtol=1e-8)
        np.testing.assert_allclose(contracted["current_train_state_statistics"]["variance_over_initial_per_coordinate"], [1e-8, 1e-8])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "readout.json"
            save_active_readout(path, readout)
            self.assertEqual(load_active_readout(path), readout)
        with self.assertRaisesRegex(ValueError, "overlap"):
            fit_active_readout(x, y, vx, vy, **dict(arguments, val_ids=[[0, t] for t in range(len(vx))]))
        invalid = copy.deepcopy(readout)
        invalid["selected_indices"] = [2, 2]
        with self.assertRaisesRegex(ValueError, "indices"):
            validate_active_readout(invalid)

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


class GreedyProbeTests(unittest.TestCase):
    @staticmethod
    def complementary_example():
        from itertools import product
        position, velocity, noise = np.array(list(product((-1., 1.), repeat=3))).T
        # Two accurate position coordinates outrank a noisier velocity coordinate
        # individually, but choosing both discards all information about velocity.
        x = np.column_stack((position, position + .1 * noise,
                             velocity + .5 * noise, np.ones_like(position)))
        y = np.column_stack((position, velocity))
        return x, y

    def test_complementary_coordinates_replace_redundant_position(self):
        x, y = self.complementary_example()
        default = fit_probe_ranking(x, y, x, y, 2)
        greedy = fit_probe_ranking(x, y, x, y, 2, ranking_method='greedy_forward')
        self.assertEqual(default['selected_indices'], [0, 1])
        self.assertEqual(greedy['selected_indices'], [0, 2])
        self.assertEqual(greedy['ranked_indices'], [0, 2, 1, 3])
        self.assertEqual(greedy['ranking_method'], GREEDY_RANKING_METHOD)
        self.assertEqual(len(greedy['forward_selection_steps']), x.shape[1])
        self.assertLess(default['selected_probe_validation_r2'][1], 1e-12)
        self.assertGreater(greedy['selected_probe_validation_r2'][1], .79)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'greedy.json'
            save_probe_artifact(path, greedy)
            loaded = load_probe_artifact(path)
            self.assertEqual(loaded, greedy)
            np.testing.assert_allclose(predict_probe(x, loaded, selected=True),
                                       predict_probe(x, greedy, selected=True))
            self.assertLess(evaluate_probe(x, y, loaded, selected=True)['amse'], .21)

    def test_default_artifacts_remain_unchanged_and_old_schema_is_readable(self):
        default = fit_probe_ranking(*example(), 1)
        for name in ('max_positive', 'univariate', RANKING_METHOD):
            self.assertEqual(fit_probe_ranking(*example(), 1, ranking_method=name), default)
        self.assertEqual(default['schema_version'], 1)
        self.assertNotIn('forward_selection_steps', default)
        self.assertIs(validate_probe_artifact(default), default)
        expected = fit_probe_ranking(*example(), 1, ranking_method='greedy_forward')
        self.assertEqual(fit_probe_ranking(*example(), 1,
                                          ranking_method=GREEDY_RANKING_METHOD), expected)
        for invalid in ('unsupported', None, True, []):
            with self.subTest(method=invalid), self.assertRaisesRegex(ValueError, 'ranking_method'):
                fit_probe_ranking(*example(), 1, ranking_method=invalid)

    def test_validation_selects_but_does_not_fit_coefficients(self):
        x = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=float)
        y = 7 + x.sum(axis=1, keepdims=True)
        vx = np.array([[-2, 2], [-1, 1], [1, -1], [2, -2]], dtype=float)
        first = fit_probe_ranking(x, y, vx, 7 + vx[:, :1], 1, ranking_method='greedy_forward')
        second = fit_probe_ranking(x, y, vx, 7 + vx[:, 1:], 1, ranking_method='greedy_forward')
        self.assertEqual(first['selected_indices'], [0])
        self.assertEqual(second['selected_indices'], [1])
        for key in ('univariate_coefficients', 'full_probe_coefficients',
                    'latent_center', 'latent_scale', 'target_center', 'target_scale'):
            self.assertEqual(first[key], second[key])
        for artifact in (first, second):
            selected = artifact['selected_indices']
            design = np.column_stack((np.ones(len(x)), x[:, selected]))
            coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
            expected = np.column_stack((np.ones(len(vx)), vx[:, selected])) @ coefficients
            np.testing.assert_allclose(predict_probe(vx, artifact, selected=True), expected)

    def test_compressed_forward_scores_match_direct_training_ols(self):
        rng = np.random.default_rng(811)
        # Include duplicate and constant coordinates and validation mean shift.
        x = rng.normal(size=(47, 6))
        vx = rng.normal(size=(31, 6)) + .3
        x[:, 1], vx[:, 1] = x[:, 0], vx[:, 0]
        x[:, 5], vx[:, 5] = 3, 3
        coefficients = rng.normal(size=(6, 2))
        y = 13 + x @ coefficients + rng.normal(size=(47, 2)) * .2
        vy = 13 + vx @ coefficients + rng.normal(size=(31, 2)) * .2
        artifact = fit_probe_ranking(x, y, vx, vy, 3, ranking_method='greedy_forward')
        tx = (x - artifact['latent_center']) / artifact['latent_scale']
        ty = (y - artifact['target_center']) / artifact['target_scale']
        validation_x = (vx - artifact['latent_center']) / artifact['latent_scale']
        validation_y = (vy - artifact['target_center']) / artifact['target_scale']
        variance = ((validation_y - validation_y.mean(axis=0)) ** 2).sum(axis=0)
        prefix = []
        for step in artifact['forward_selection_steps']:
            direct_scores = []
            for candidate in step['candidate_indices']:
                columns = prefix + [candidate]
                probe = np.linalg.lstsq(tx[:, columns], ty, rcond=None)[0]
                residual = validation_y - validation_x[:, columns] @ probe
                direct_scores.append(1 - (residual ** 2).sum(axis=0) / variance)
            np.testing.assert_allclose(step['validation_r2_per_candidate_target'],
                                       direct_scores, atol=1e-12, rtol=1e-12)
            mean_scores = np.mean(direct_scores, axis=1)
            best = np.flatnonzero(mean_scores >= mean_scores.max() - 1e-12)[0]
            self.assertEqual(step['selected_index'], step['candidate_indices'][best])
            prefix.append(step['selected_index'])
        self.assertEqual(prefix, artifact['ranked_indices'])
        self.assertEqual(artifact['selected_indices'], sorted(prefix[:3]))

    def test_negative_validation_scores_are_not_clipped(self):
        x, y, vx, vy = example()
        artifact = fit_probe_ranking(x, y, vx, vy + 100, 2, ranking_method='greedy_forward')
        self.assertTrue(all(score < 0 for score in artifact['ranking_scores']))
        for step in artifact['forward_selection_steps']:
            best = step['candidate_indices'].index(step['selected_index'])
            self.assertEqual(artifact['ranking_scores'][step['selected_index']],
                             np.mean(step['validation_r2_per_candidate_target'][best]))

    def test_corrupt_forward_artifacts_fail_validation(self):
        x, y = self.complementary_example()
        artifact = fit_probe_ranking(x, y, x, y, 2, ranking_method='greedy_forward')
        changes = [
            lambda a: a.update(ranking_method='unsupported'),
            lambda a: a.pop('forward_selection_steps'),
            lambda a: a['forward_selection_steps'].pop(),
            lambda a: a.update(ranking_tie_atol=1),
            lambda a: a.update(ranking_score_semantics='univariate'),
            lambda a: a['forward_selection_steps'][0].update(candidate_indices=[1, 0, 2, 3]),
            lambda a: a['forward_selection_steps'][1].update(selected_index=1),
            lambda a: a['forward_selection_steps'][0].update(selected_index=False),
            lambda a: a['forward_selection_steps'][0]['validation_r2_per_candidate_target'][0]
                .__setitem__(0, float('nan')),
            lambda a: a['forward_selection_steps'][0]['validation_r2_per_candidate_target'][0]
                .__setitem__(0, 2),
            lambda a: a['ranking_scores'].__setitem__(0, 2),
            lambda a: a.update(ranked_indices=[0, 1, 2, 3]),
            lambda a: a.update(selected_indices=[2, 0]),
        ]
        for index, change in enumerate(changes):
            with self.subTest(index=index), self.assertRaises(ValueError):
                bad = copy.deepcopy(artifact)
                change(bad)
                validate_probe_artifact(bad)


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
