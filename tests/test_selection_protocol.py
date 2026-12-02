import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset


PATH = Path(__file__).resolve().parents[1] / "scripts" / "select_implementation.py"
SPEC = importlib.util.spec_from_file_location("selection_harness", PATH)
harness = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(harness)


class TinyValidation(Dataset):
    split = "val"

    def __len__(self):
        return 1

    def __getitem__(self, index):
        frames = torch.arange(6, dtype=torch.float32)[:, None, None, None].expand(6, 3, 1, 1)
        return {"frames": frames, "ids": torch.tensor([[1, t] for t in range(6)])}


class PersistenceModel(torch.nn.Module):
    def forecast(self, frames, horizon):
        return frames[:, -1:].expand(-1, horizon, -1, -1, -1), torch.zeros(len(frames), horizon, 2)


class SelectionProtocolTests(unittest.TestCase):
    def test_active_readout_fits_train_only_with_intercept_in_initial_units(self):
        model = harness.LyTimeT(image_size=[8, 8], patch_size=2, latent_dim=4, depth=1,
                               heads=2, max_frames=2, decoder_channels=4)
        center, scale = np.array([5, 3, -2, 0], dtype=np.float32), np.array([2, 1, 4, 1], dtype=np.float32)
        model.configure_selection([0, 2], center, scale, freeze_encoder=False)
        coefficients = np.array([[2., -3.], [4., 1.]])
        intercept = np.array([7., -6.])

        def rows(active, trajectory):
            active = np.asarray(active, dtype=np.float32)
            raw = np.broadcast_to(center, (len(active), 4)).copy()
            raw[:, [0, 2]] += active * scale[[0, 2]]
            return {"latent": raw, "targets": active @ coefficients + intercept,
                    "ids": np.column_stack((np.full(len(active), trajectory), np.arange(len(active))))}

        train = rows([[2, 3], [3, 3], [2, 4], [4, 5], [6, 3]], 0)
        val = rows([[1, 6], [2, 2], [4, 1]], 1)
        probe = harness.fit_probe_ranking(train["latent"], train["targets"], val["latent"], val["targets"], 2)
        statistics = harness.active_state_statistics(harness.active_probe_rows(model, train))
        readout = harness.fit_active_readout(model, train, val, probe, statistics)
        np.testing.assert_allclose(readout["coefficients"], coefficients, atol=1e-12)
        np.testing.assert_allclose(readout["intercept"], intercept, atol=1e-12)
        np.testing.assert_allclose(readout["validation_encoded"]["r2_per_target"], [1, 1], atol=1e-12)
        changed_validation = dict(val, targets=val["targets"] * 3 + 12)
        changed = harness.fit_active_readout(model, train, changed_validation, probe, statistics)
        self.assertEqual(changed["coefficients"], readout["coefficients"])
        self.assertEqual(changed["intercept"], readout["intercept"])
        np.testing.assert_allclose(readout["current_train_state_statistics"]["variance_over_initial_per_coordinate"], [1, 1])
        json.dumps(readout, allow_nan=False)

    def test_common_metric_has_known_persistence_and_variance_values(self):
        result = harness.validation_forecasts(PersistenceModel(), DataLoader(TinyValidation()),
                                              context=2, common_horizon=2, anchors=[0, 2], long_horizon=4)
        self.assertAlmostEqual(result["primary"], 2.5)
        self.assertAlmostEqual(result["common"]["mse_over_persistence"], 1)
        self.assertAlmostEqual(result["common"]["target_temporal_variance"], 0.25)
        self.assertEqual(result["common"]["predicted_temporal_variance"], 0)
        self.assertAlmostEqual(result["long"]["pixel_mse"], 7.5)
        self.assertEqual(result["selection_metric"], "common.pixel_mse")
        invalid = TinyValidation()
        invalid.split = "test"
        with self.assertRaisesRegex(ValueError, "validation split"):
            harness.validation_forecasts(PersistenceModel(), DataLoader(invalid))

    def test_future_physical_readout_uses_active_coordinates_without_renormalizing(self):
        class PhysicalValidation(TinyValidation):
            def __getitem__(self, index):
                batch = super().__getitem__(index)
                t = torch.arange(6, dtype=torch.float32)
                batch["targets"] = torch.stack((3 * t + 7, -2 * t + 1), dim=-1)
                return batch

        class ExactForecast(torch.nn.Module):
            def forecast(self, frames, horizon):
                future = frames[:, -1, 0, 0, 0, None] + torch.arange(1, horizon + 1)[None]
                pixels = future[:, :, None, None, None].expand(-1, -1, 3, 1, 1)
                active = torch.stack((future + 5, 2 * future - 3), dim=-1)
                return pixels, active

        readout = {"coefficients": [[3, -2], [0, 0]], "intercept": [-8, 11], "target_scale": [2, 3]}
        result = harness.validation_forecasts(ExactForecast(), DataLoader(PhysicalValidation()),
            context=2, common_horizon=2, anchors=[0, 2], long_horizon=4, active_readout=readout)
        for horizon in ("common", "long"):
            self.assertEqual(result[horizon]["pixel_mse"], 0)
            self.assertEqual(result[horizon]["physical_mse_per_target"], [0, 0])

    def test_bounded_two_phase_candidates_never_open_test_and_preserve_provenance(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                data = root / "data" / "system"
                data.mkdir(parents=True)
                split = root / "split.json"
                split.write_text(json.dumps({"train": [0], "val": [1], "test": [2]}))
                targets = np.zeros((3, 8, 2), dtype=np.float32)
                for trajectory in (0, 1):
                    folder = data / str(trajectory)
                    folder.mkdir()
                    for frame in range(8):
                        pixels = np.full((8, 8, 3), 15 * frame + trajectory, dtype=np.uint8)
                        pixels[frame, :, 1] = 200
                        Image.fromarray(pixels).save(folder / f"{frame}.png")
                        targets[trajectory, frame] = [np.sin(frame / 3 + trajectory), np.cos(frame / 3 + trajectory)]
                # Trajectory 2 deliberately has no image folder: constructing a test
                # dataset would fail, so this exercises the no-test-data guarantee.
                np.save(data / "states.npy", targets)
                cfg = {"phase": 1, "run_dir": str(root / "phase1"), "data_root": str(root / "data"),
                       "split_file": str(split), "dataset": "system", "seed": 1,
                       "steps": 2, "eval_every": 1, "batch_size": 2, "num_workers": 0,
                       "context": 2, "horizon": 1, "device": "cpu", "common_horizon": 2,
                       "probe_rank_diagnostics": True,
                       "long_horizon": 4, "anchors": [0, 3],
                       "model_config": {"image_size": [8, 8], "patch_size": 2, "latent_dim": 4,
                                        "depth": 1, "heads": 2, "max_frames": 2, "decoder_channels": 4,
                                        "lyapunov_matrix": "learned"}}
                with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(
                        harness, "collect_probe_rows", wraps=harness.collect_probe_rows) as collect:
                    report = harness.run_candidate(cfg)
                self.assertEqual(collect.call_count, 2)  # Once per split, shared by both rankings.
                self.assertEqual(report["completed_updates"], 2)
                self.assertFalse(report["test_dataset_opened"])
                records = [json.loads(line) for line in (root / "phase1" / "progress.jsonl").read_text().splitlines()]
                self.assertEqual([record["step"] for record in records], [0, 1, 2])
                self.assertEqual(records[0]["lyapunov_matrix"]["identity_relative_norm"], 1.0)
                self.assertEqual(set(report["probe_rank_diagnostics"]["rankings"]), {"max_positive", "greedy_forward"})
                for step in (0, 1, 2):
                    self.assertTrue((root / "phase1" / "checkpoints" / f"step_{step}.pt").is_file())
                with mock.patch.object(harness, "collect_probe_rows", side_effect=AssertionError("Cache should avoid encoding")):
                    cached = harness.diagnose_phase1_run(root / "phase1", device="cpu")
                self.assertTrue(cached["cache_reused"])
                self.assertEqual(cached["rankings"], report["probe_rank_diagnostics"]["rankings"])
                self.assertEqual(report["best_validation"]["primary"], min(record["validation"]["primary"] for record in records))
                with self.assertRaises(FileExistsError):
                    harness.run_candidate(cfg)
                # One effective batch of four must match two microbatches of
                # two when augmentation/dropout do not consume random draws.
                deterministic = dict(cfg, steps=1, batch_size=4, lr=1e-4,
                    probe_rank_diagnostics=False, run_dir=str(root/'batch_four'),
                    augmentation=dict(brightness=0.,texture=0.,occlusion_probability=0.,
                                      occlusion_fraction=0.,background_probability=0.))
                with contextlib.redirect_stdout(io.StringIO()):
                    plain = harness.run_candidate(deterministic)
                    accumulated = harness.run_candidate(dict(deterministic,batch_size=2,
                        gradient_accumulation=2,run_dir=str(root/'accumulated')))
                self.assertEqual(plain['training_clip_presentations'],4)
                self.assertEqual(accumulated['training_clip_presentations'],4)
                a=harness.load_checkpoint(root/'batch_four'/'final.pt').state_dict()
                b=harness.load_checkpoint(root/'accumulated'/'final.pt').state_dict()
                for key in a:
                    torch.testing.assert_close(a[key],b[key],atol=2e-5,rtol=1e-5)
                stage_two = dict(cfg, phase=2, run_dir=str(root / "phase2_zero"), steps=1,
                                 phase1_checkpoint=str(root / "phase1" / "best.pt"), lambda_lyap=0.0)
                with contextlib.redirect_stdout(io.StringIO()):
                    zero = harness.run_candidate(stage_two)
                self.assertIn("physical_mse_per_target", zero["final_validation"]["common"])
                self.assertEqual(len(zero["final_validation"]["common"]["physical_mse_per_target"]), 2)
                alternative = dict(stage_two, run_dir=str(root / "phase2_positive"), lambda_lyap=10.0,
                                   probe_artifact=str(root / "phase2_zero" / "probe.json"))
                with contextlib.redirect_stdout(io.StringIO()):
                    harness.run_candidate(alternative)
                first = json.loads((root / "phase2_zero" / "progress.jsonl").read_text().splitlines()[0])
                second = json.loads((root / "phase2_positive" / "progress.jsonl").read_text().splitlines()[0])
                self.assertEqual(first["validation"], second["validation"])
                self.assertEqual(first["coordinate_selection_validation_r2_per_target"], second["coordinate_selection_validation_r2_per_target"])
                joint = dict(stage_two, run_dir=str(root / "phase2_joint"), phase2_encoder="finetune",
                             probe_artifact=str(root / "phase2_zero" / "probe.json"))
                gradient_norms = []
                compute_losses = harness.LyTimeT.compute_losses

                def record_encoder_gradient(model, *args, **kwargs):
                    model.patch_embedding.weight.register_hook(lambda grad: gradient_norms.append(float(grad.abs().sum())))
                    return compute_losses(model, *args, **kwargs)

                with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(
                        harness.LyTimeT, "compute_losses", record_encoder_gradient):
                    joint_report = harness.run_candidate(joint)
                self.assertGreater(max(gradient_norms), 0)
                original = harness.load_checkpoint(root / "phase1" / "best.pt")
                frozen = harness.load_checkpoint(root / "phase2_zero" / "final.pt")
                finetuned, metadata = harness.load_checkpoint(root / "phase2_joint" / "final.pt", return_metadata=True)
                self.assertTrue(torch.equal(frozen.patch_embedding.weight, original.patch_embedding.weight))
                self.assertFalse(torch.equal(finetuned.patch_embedding.weight, original.patch_embedding.weight))
                self.assertTrue(bool(frozen.encoder_frozen))
                self.assertFalse(bool(finetuned.encoder_frozen))
                for field in ("selected_mask", "center", "scale"):
                    self.assertTrue(torch.equal(getattr(frozen, field), getattr(finetuned, field)))
                self.assertEqual(metadata["extra_metadata"]["selection_protocol"]["phase2_encoder"], "finetune")
                self.assertIn("initial_probe", joint_report["final_validation"]["common"])
                self.assertNotIn("physical_mse_per_target", joint_report["final_validation"]["common"])
                calibrated = joint_report["best_checkpoint_current_readout"]
                self.assertIn("physical_mse_per_target", calibrated["validation_forecasts"]["common"])
                self.assertIn("initial_probe", calibrated["validation_forecasts"]["common"])
                self.assertEqual(calibrated["source"]["checkpoint_sha256"], harness.digest(root / "phase2_joint" / "best.pt"))
                self.assertEqual(joint_report["selected_indices"], zero["selected_indices"])
                incompatible = dict(stage_two, run_dir=str(root / "wrong_seed"), seed=3)
                with self.assertRaisesRegex(ValueError, "checkpoint does not match"):
                    harness.run_candidate(incompatible)
                probe = json.loads((root / "phase2_zero" / "probe.json").read_text())
                self.assertEqual(probe["train_trajectory_ids"], [0])
                self.assertEqual(probe["val_trajectory_ids"], [1])
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    unittest.main()
