"""Synthetic behavioral checks; no datasets, pretrained weights, or training runs."""

import copy
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from lytime_paper.augmentations import ClipAugmentations
from lytime_paper.checkpoints import load_checkpoint, save_checkpoint
from lytime_paper.model import LyTimeT


def tiny_model(**kwargs):
    config = dict(image_size=(8, 8), patch_size=4, latent_dim=8,
                  depth=2, heads=2, max_frames=12, decoder_channels=16,
                  transition_hidden_dim=16)
    config.update(kwargs)
    return LyTimeT(**config)


class ClockModel(LyTimeT):
    """Known transition/decoder make temporal target shifts testable exactly."""

    def __init__(self, **kwargs):
        super().__init__(image_size=(2, 2), patch_size=2, latent_dim=2,
                         depth=1, heads=1, in_channels=1, decoder_channels=4, **kwargs)
        self.increment = nn.Parameter(torch.tensor(1.0))
        self.seen_skips = []

    def encode_clip(self, frames):
        clock = frames[..., 0, 0, 0]
        return torch.stack([clock, clock * 0], dim=-1), clock[..., None, None, None]

    def decode_state(self, full_states, skip_features=None):
        self.seen_skips.append(None if skip_features is None else skip_features.detach().clone())
        return full_states[..., :1, None, None].expand(*full_states.shape[:-1], 1, 2, 2)

    def step_state(self, full_states):
        return full_states + torch.stack([self.increment, self.increment * 0])


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(19)

    def test_causal_encoder_has_no_future_frame_leakage(self):
        model = tiny_model().eval()
        clips = torch.rand(2, 6, 3, 8, 8)
        changed = clips.clone()
        changed[:, 3:] = torch.rand_like(changed[:, 3:])
        with torch.no_grad():
            original, _ = model.encode_clip(clips)
            modified, _ = model.encode_clip(changed)
            prefix, _ = model.encode_clip(clips[:, :3])
        torch.testing.assert_close(original[:, :3], modified[:, :3], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(original[:, :3], prefix, rtol=1e-5, atol=1e-6)
        self.assertGreater((original[:, 3:] - modified[:, 3:]).abs().max().item(), 1e-4)

    def test_temporal_attention_keeps_patch_identity_before_pooling(self):
        model = tiny_model().eval()
        calls = []
        handles = []
        for block in model.blocks:
            handles.append(block.temporal_attention.register_forward_pre_hook(
                lambda module, args: calls.append(("time", tuple(args[0].shape)))))
            handles.append(block.spatial_attention.register_forward_pre_hook(
                lambda module, args: calls.append(("space", tuple(args[0].shape)))))
        try:
            states, skips = model.encode_clip(torch.rand(2, 3, 3, 8, 8))
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(calls, [("time", (8, 3, 8)), ("space", (6, 4, 8))] * 2)
        self.assertEqual(states.shape, (2, 3, 8))
        self.assertEqual(skips.shape, (2, 3, 8, 2, 2))

    def test_multistep_targets_and_recurrence_are_exact(self):
        model = ClockModel()
        frames = torch.arange(5.0).reshape(1, 5, 1, 1, 1).expand(1, 5, 1, 2, 2)
        losses = model.compute_losses(frames, prediction_horizon=2)
        self.assertEqual(losses["rec_loss"].item(), 0)
        self.assertEqual(losses["pred_loss"].item(), 0)
        torch.testing.assert_close(losses["predictions"][0, ..., 0, 0, 0],
                                   torch.tensor([[1., 2.], [2., 3.], [3., 4.]]))
        # The second rollout step must use its own previous prediction, not x_(t+1).
        with torch.no_grad():
            model.increment.fill_(0.5)
        losses = model.compute_losses(frames, 2)
        self.assertAlmostEqual(losses["pred_loss"].item(), 2.5)
        losses["pred_loss"].backward()
        self.assertAlmostEqual(model.increment.grad.item(), -10.0)

    def test_forecasts_and_training_unrolls_reuse_only_anchor_skips(self):
        model = ClockModel()
        frames = torch.arange(5.0).reshape(1, 5, 1, 1, 1).expand(1, 5, 1, 2, 2)
        predicted, states = model.forecast(frames[:, :2], 3)
        torch.testing.assert_close(predicted[0, :, 0, 0, 0], torch.tensor([2., 3., 4.]))
        for skip in model.seen_skips:
            torch.testing.assert_close(skip.flatten(), torch.tensor([1.]))
        model.seen_skips.clear()
        model.compute_losses(frames, 2)
        # First call reconstructs; both subsequent calls retain starts 0,1,2.
        for skip in model.seen_skips[1:]:
            torch.testing.assert_close(skip.flatten(), torch.tensor([0., 1., 2.]))
        self.assertEqual(states.shape, (1, 3, 2))

    def test_none_policy_omits_forecast_skips_and_preserves_reconstruction_skips(self):
        model = ClockModel(forecast_skip_policy="none")
        frames = torch.arange(5.0).reshape(1, 5, 1, 1, 1).expand(1, 5, 1, 2, 2)
        predicted, states = model.forecast(frames[:, :2], 3)
        torch.testing.assert_close(predicted[0, :, 0, 0, 0], torch.tensor([2., 3., 4.]))
        self.assertEqual(states.shape, (1, 3, 2))
        self.assertEqual(model.seen_skips, [None] * 3)
        for context in (None, 2):
            with self.subTest(context_frames=context):
                model.seen_skips.clear()
                losses = model.compute_losses(frames, 2, context_frames=context)
                start = 0 if context is None else context - 1
                torch.testing.assert_close(model.seen_skips[0].flatten(),
                                           torch.arange(float(start), 5.))
                self.assertEqual(model.seen_skips[1:], [None, None])
                self.assertEqual(losses["rec_loss"].item(), 0)
                self.assertEqual(losses["pred_loss"].item(), 0)
        model.seen_skips.clear()
        model(frames)
        torch.testing.assert_close(model.seen_skips[0].flatten(), torch.arange(5.))

    def test_none_forecast_has_state_gradients_without_patch_skip_gradients(self):
        model = tiny_model(forecast_skip_policy="none").eval()
        frames = torch.rand(2, 4, 3, 8, 8)
        losses = model.compute_losses(frames, 2)
        losses["pred_loss"].backward()
        self.assertIsNone(model.decoder.skip_projection.weight.grad)
        self.assertGreater(model.decoder.seed.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.transition.net[-1].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.patch_embedding.weight.grad.abs().sum().item(), 0)
        model.zero_grad(set_to_none=True)
        model.compute_losses(frames, 2)["rec_loss"].backward()
        self.assertGreater(model.decoder.skip_projection.weight.grad.abs().sum().item(), 0)

    def test_forecast_policy_config_and_checkpoint_roundtrip(self):
        frames = torch.rand(1, 3, 3, 8, 8)
        default = tiny_model().eval()
        explicit = tiny_model(forecast_skip_policy="fixed_last_observed").eval()
        explicit.load_state_dict(default.state_dict(), strict=True)
        self.assertNotIn("forecast_skip_policy", default.config)
        self.assertEqual(default.config, explicit.config)
        self.assertEqual(default.get_method()["forecast_skip_policy"], "fixed_last_observed")
        with torch.no_grad():
            for actual, expected in zip(explicit.forecast(frames, 2), default.forecast(frames, 2)):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            implicit_losses = default.compute_losses(frames, 1)
            for name, value in explicit.compute_losses(frames, 1).items():
                torch.testing.assert_close(value, implicit_losses[name], atol=0, rtol=0)
        no_skips = tiny_model(forecast_skip_policy="none").eval()
        self.assertEqual(no_skips.config["forecast_skip_policy"], "none")
        self.assertEqual(no_skips.get_method()["forecast_skip_policy"], "none")
        with tempfile.TemporaryDirectory() as folder:
            for policy, model in (("fixed_last_observed", default), ("none", no_skips)):
                with self.subTest(policy=policy):
                    path = Path(folder) / (policy + ".pt")
                    save_checkpoint(path, model)
                    payload = torch.load(path, weights_only=True)
                    self.assertEqual("forecast_skip_policy" in payload["config"], policy == "none")
                    restored = load_checkpoint(path).eval()
                    self.assertEqual(restored.config, model.config)
                    self.assertEqual(restored.forecast_skip_policy, policy)
                    with torch.no_grad():
                        for actual, expected in zip(restored.forecast(frames, 2),
                                                    model.forecast(frames, 2)):
                            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    if policy == "fixed_last_observed":
                        load_checkpoint(path, model=explicit)
                    else:
                        with self.assertRaisesRegex(ValueError, "config"):
                            load_checkpoint(path, model=explicit)
        with self.assertRaisesRegex(ValueError, "forecast_skip_policy"):
            tiny_model(forecast_skip_policy="future_target")

    def test_selected_subspace_is_closed_and_roundtrips_strictly(self):
        model = tiny_model()
        mean, scale = torch.arange(8.0), torch.arange(8.0) + 1
        model.configure_selection([1, 5], mean, scale)
        active = torch.randn(2, 4, 2, requires_grad=True)
        lifted = model.lift_state(active)
        torch.testing.assert_close(model.active_state(lifted), active)
        inactive = ~model.selected_mask
        torch.testing.assert_close(lifted[..., inactive], mean[inactive].expand(2, 4, -1))
        changed = lifted.detach().clone()
        changed[..., inactive] += 100
        first, second = model.step_state(lifted), model.step_state(changed)
        torch.testing.assert_close(first, second)
        torch.testing.assert_close(first[..., inactive], mean[inactive].expand(2, 4, -1))
        model.active_state(first).square().sum().backward()
        self.assertGreater(active.grad.abs().sum().item(), 0)
        self.assertTrue(any(p.grad is not None for p in model.transition.parameters()))
        self.assertFalse(model.patch_embedding.weight.requires_grad)
        model.train()
        self.assertFalse(model.blocks[0].training)
        self.assertTrue(model.decoder.training)
        restored = LyTimeT(**model.config)
        restored.load_state_dict(copy.deepcopy(model.state_dict()), strict=True)
        self.assertEqual(restored.phase, 2)
        self.assertFalse(restored.patch_embedding.weight.requires_grad)
        torch.testing.assert_close(restored.step_state(lifted.detach()), first.detach())

    def test_evaluation_is_deterministic_and_prediction_gradients_reach_encoder(self):
        model = tiny_model().eval()
        frames = torch.rand(2, 4, 3, 8, 8)
        one, two = model(frames), model(frames)
        torch.testing.assert_close(one["state"], two["state"], rtol=0, atol=0)
        torch.testing.assert_close(one["reconstruction"], two["reconstruction"], rtol=0, atol=0)
        result = model.compute_losses(frames, 2)
        result["pred_loss"].backward()
        self.assertGreater(model.patch_embedding.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.transition.net[-1].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.decoder.seed.weight.grad.abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(result["loss"]))

    def test_fixed_identity_lyapunov_penalty_has_expected_value(self):
        model = ClockModel()
        frames = torch.arange(4.0).reshape(1, 4, 1, 1, 1).expand(1, 4, 1, 2, 2)
        result = model.compute_losses(frames, 2, lambda_lyap=0.25)
        # Anchors 0,1: energy increases [1,3] then [3,5], mean=3.
        self.assertAlmostEqual(result["lyap_loss"].item(), 3.0)
        self.assertAlmostEqual(result["loss"].item(), 0.75)

    def test_learned_lyapunov_matrix_value_gradient_and_checkpoint(self):
        model = ClockModel(lyapunov_matrix="learned")
        with torch.no_grad():
            model.lyapunov_weight.copy_(torch.diag(torch.tensor([2., 3.])))
        frames = torch.arange(4.0).reshape(1, 4, 1, 1, 1).expand(1, 4, 1, 2, 2)
        result = model.compute_losses(frames, 2, lambda_lyap=0.25)
        self.assertAlmostEqual(result["lyap_loss"].item(), 12.0)
        result["loss"].backward()
        self.assertGreater(model.lyapunov_weight.grad.abs().sum().item(), 0)
        restored = LyTimeT(**model.config)
        # ClockModel has a test-only transition parameter.
        restored.load_state_dict({k: v for k, v in model.state_dict().items() if k != "increment"})
        restored.configure_selection([1], [0, 0], [1, 1])
        torch.testing.assert_close(restored.lyapunov_energy(torch.tensor([[2.]])), torch.tensor([36.]))
        legacy = tiny_model()
        self.assertNotIn("lyapunov_weight", legacy.state_dict())
        LyTimeT(**legacy.config).load_state_dict(legacy.state_dict(), strict=True)

    def test_activation_checkpointing_preserves_outputs_and_gradients(self):
        plain = tiny_model()
        checked = tiny_model(activation_checkpointing=True)
        checked.load_state_dict(plain.state_dict())
        frames = torch.rand(1, 4, 3, 8, 8)
        a = plain.compute_losses(frames, 2)["loss"]
        b = checked.compute_losses(frames, 2)["loss"]
        torch.testing.assert_close(a, b)
        a.backward()
        b.backward()
        for left, right in zip(plain.parameters(), checked.parameters()):
            torch.testing.assert_close(left.grad, right.grad)

    def test_fixed_context_export_and_forecast_use_the_same_states(self):
        model = tiny_model().eval()
        frames = torch.rand(2, 6, 3, 8, 8)
        states, skips = model.encode_windows(frames, 2, window_batch_size=3)
        self.assertEqual(states.shape, (2, 5, 8))
        for time in range(5):
            window = frames[:, time:time + 2]
            encoded, features = model.encode_clip(window)
            torch.testing.assert_close(states[:, time], encoded[:, -1], atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(skips[:, time], features[:, -1], atol=1e-6, rtol=1e-5)
            future, active = model.forecast(window, 1)
            expected = model.step_state(states[:, time])
            torch.testing.assert_close(active[:, 0], model.active_state(expected), atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(future[:, 0], model.decode_state(expected, skips[:, time]),
                                       atol=1e-6, rtol=1e-5)
        changed = frames.clone()
        changed[:, 4:] = torch.rand_like(changed[:, 4:])
        changed_states, _ = model.encode_windows(changed, 2)
        torch.testing.assert_close(states[:, :3], changed_states[:, :3], atol=1e-6, rtol=1e-5)

    def test_fixed_context_training_targets_start_after_observed_window(self):
        model = ClockModel()
        frames = torch.arange(6.0).reshape(1, 6, 1, 1, 1).expand(1, 6, 1, 2, 2)
        result = model.compute_losses(frames, 2, context_frames=3)
        self.assertEqual(result["state"].shape, (1, 4, 2))
        torch.testing.assert_close(result["target"], frames[:, 2:])
        torch.testing.assert_close(result["predictions"][0, ..., 0, 0, 0],
                                   torch.tensor([[3., 4.], [4., 5.]]))
        self.assertEqual(result["pred_loss"].item(), 0)
        for skip in model.seen_skips[1:]:
            torch.testing.assert_close(skip.flatten(), torch.tensor([2., 3.]))


class AugmentationTests(unittest.TestCase):
    def test_nuisances_are_clip_consistent_and_eval_is_identity(self):
        augment = ClipAugmentations(brightness=0.3, texture=0.1,
                                   occlusion_probability=1, occlusion_fraction=0.25)
        frames = torch.full((2, 5, 3, 8, 8), 0.5)
        output = augment(frames, generator=torch.Generator().manual_seed(11))
        for time in range(1, 5):
            torch.testing.assert_close(output[:, 0], output[:, time], rtol=0, atol=0)
        self.assertFalse(torch.equal(output, frames))
        torch.testing.assert_close(augment.eval()(frames), frames, rtol=0, atol=0)

    def test_background_replacement_requires_mask_and_preserves_foreground(self):
        augment = ClipAugmentations(brightness=0, texture=0, occlusion_probability=0,
                                   background_probability=1)
        frames = torch.full((1, 3, 3, 8, 8), 0.5)
        with self.assertRaisesRegex(ValueError, "foreground_mask"):
            augment(frames)
        mask = torch.zeros(1, 1, 1, 8, 8)
        mask[..., 2:4, 2:4] = 1
        result = augment(frames, mask, torch.zeros(1, 3, 8, 8))
        torch.testing.assert_close(result[..., 2:4, 2:4], frames[..., 2:4, 2:4])
        self.assertEqual(result[..., :2, :2].count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
