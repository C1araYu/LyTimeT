import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch
import yaml

from lytime_paper.data import FrameClipDataset


class FrameClipDatasetTests(unittest.TestCase):
    def test_full_trajectory_losses_weight_frames_and_forecast_samples_separately(self):
        from lytime_paper.runner import _epoch

        class KnownLosses(torch.nn.Module):
            def compute_losses(self, frames, prediction_horizon, context_frames, **kwargs):
                length = frames.shape[1]
                rec, pred, lyap = torch.tensor(float(length)), torch.tensor(10. * length), torch.tensor(.1 * length)
                return {"rec_loss": rec, "pred_loss": pred, "lyap_loss": lyap,
                        "loss": rec + kwargs["lambda_pred"] * pred + kwargs["lambda_lyap"] * lyap,
                        "target": frames[:, context_frames - 1:],
                        "prediction_states": torch.zeros(1, length - context_frames - prediction_horizon + 1,
                                                         prediction_horizon, 2)}

        batches = [{"frames": torch.zeros(1, length, 3, 1, 1)} for length in (5, 7)]
        cfg = {"model_name": "vit-tide-2", "context_frames": 2, "prediction_horizon": 1,
               "lambda_pred": .5, "lambda_lyap": .1}
        metrics = _epoch(KnownLosses(), batches, cfg, "cpu")
        self.assertAlmostEqual(metrics["rec_loss"], (5 * 4 + 7 * 6) / 10)
        self.assertAlmostEqual(metrics["pred_loss"], (50 * 3 + 70 * 5) / 8)
        self.assertAlmostEqual(metrics["lyap_loss"], (.5 * 3 + .7 * 5) / 8)
        self.assertAlmostEqual(metrics["loss"], metrics["rec_loss"] + .5 * metrics["pred_loss"] + .1 * metrics["lyap_loss"])

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.data = self.root / "system"
        (self.data / "datainfo").mkdir(parents=True)
        self.split = self.data / "datainfo" / "data_split_dict_1.json"
        self.split.write_text(json.dumps({"train": [0], "val": [1], "test": [2]}))
        states = np.zeros((3, 6, 2), dtype=np.float32)
        for trajectory in range(3):
            folder = self.data / str(trajectory)
            folder.mkdir()
            for time in range(6):
                pixels = np.full((8, 8, 3), 20 * time + trajectory, dtype=np.uint8)
                pixels[time % 8, :, 1] = 200
                Image.fromarray(pixels).save(folder / f"{time}.png")
                states[trajectory, time] = [trajectory + time / 10, trajectory - time / 20]
        np.save(self.data / "states.npy", states)

    def tearDown(self):
        self.temporary.cleanup()

    def dataset(self, split="train", **kwargs):
        return FrameClipDataset(self.root, "system", 1, split, image_size=(8, 8), **kwargs)

    def test_frames_and_labels_share_exact_ids_without_pairing(self):
        dataset = self.dataset(clip_length=3, stride=2, target_file="states.npy")
        example = dataset[1]
        self.assertEqual(tuple(example["frames"].shape), (3, 3, 8, 8))
        self.assertEqual(example["ids"].tolist(), [[0, 2], [0, 3], [0, 4]])
        self.assertAlmostEqual(float(example["frames"][0, 0, 0, 0]), 40 / 255)
        np.testing.assert_allclose(example["targets"][:, 0], [0.2, 0.3, 0.4])
        seen = set(int(t) for i in range(len(dataset)) for t in dataset[i]["ids"][:, 1])
        self.assertEqual(seen, set(range(6)))

    def test_split_overlap_and_missing_frames_fail(self):
        self.split.write_text(json.dumps({"train": [0], "val": [0], "test": [2]}))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.dataset(clip_length=3)
        self.split.write_text(json.dumps({"train": [0], "val": [1], "test": [2]}))
        (self.data / "0" / "2.png").unlink()
        with self.assertRaisesRegex(ValueError, "Missing frame"):
            self.dataset(clip_length=3)

    def test_labels_are_opt_in_and_full_trajectory_ids_are_complete(self):
        (self.data / "states.npy").unlink()
        dataset = self.dataset("test", clip_length=None)
        self.assertEqual(len(dataset), 1)
        self.assertEqual(dataset[0]["ids"].tolist(), [[2, t] for t in range(6)])
        self.assertNotIn("targets", dataset[0])
        with self.assertRaises(FileNotFoundError):
            self.dataset(clip_length=3, target_file="auto")

    def test_target_columns_are_explicit_and_aligned(self):
        values = {"position": np.arange(18).reshape(3, 6), "velocity": np.ones((3, 6))}
        np.save(self.data / "physics.npy", values)
        with self.assertRaisesRegex(ValueError, "explicit named target_fields"):
            self.dataset(clip_length=3, target_file="physics.npy")
        dataset = self.dataset("val", clip_length=3, target_file="physics.npy", target_fields=["position"])
        self.assertEqual(dataset[0]["targets"].shape, (3, 1))
        self.assertEqual(dataset[0]["targets"][:, 0].tolist(), [6, 7, 8])

    def test_foreground_masks_preserve_system_pixels_and_validation_exports_pairs(self):
        from lytime_paper.augmentations import ClipAugmentations
        from lytime_paper.model import LyTimeT
        from lytime_paper.validation import evaluate_nuisance_invariance, paired_invariance_metrics
        (self.data / "states.npy").unlink()  # This diagnostic must not need physical labels.
        for trajectory in range(3):
            folder = self.data / "masks" / str(trajectory)
            folder.mkdir(parents=True)
            for frame in range(6):
                pixels = np.zeros((8, 8), dtype=np.uint8)
                pixels[2:6, 2:6] = 255
                Image.fromarray(pixels).save(folder / f"{frame}.png")
        dataset = self.dataset("test", clip_length=None, foreground_mask_dir="masks")
        sample = dataset[0]
        self.assertEqual(tuple(sample["foreground_mask"].shape), (6, 1, 8, 8))
        parameters = {"brightness": 0, "texture": 0, "occlusion_probability": 0,
                      "background_probability": 1}
        changed = ClipAugmentations(**parameters)(sample["frames"][None], sample["foreground_mask"][None])
        foreground = sample["foreground_mask"][None].expand_as(changed).bool()
        torch.testing.assert_close(changed[foreground], sample["frames"][None][foreground], rtol=0, atol=0)
        self.assertFalse(torch.equal(changed[~foreground], sample["frames"][None][~foreground]))
        model = LyTimeT(image_size=(8, 8), patch_size=2, latent_dim=4, depth=1, heads=2,
                        max_frames=2, decoder_channels=4)
        model.configure_selection([1, 3], [0] * 4, [1] * 4)
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            report = evaluate_nuisance_invariance(model, dataset, self.root / "validation", context_frames=2,
                        conditions={"identity": dict(parameters, background_probability=0), "background": parameters},
                        seed=123, plot_trajectories=1)
        finally:
            torch.set_num_threads(previous_threads)
        self.assertEqual(report["conditions"]["identity"]["standardized_mse"], 0)
        self.assertGreater(report["conditions"]["background"]["input_pixel_mse"], 0)
        self.assertEqual(report["conditions"]["background"]["trajectory_ids"], [2])
        folder = self.root / "validation" / "nuisance_validation" / "background"
        values = np.load(folder / "paired_states.npz")
        np.testing.assert_array_equal(values["ids"], [[2, t] for t in range(1, 6)])
        self.assertEqual(values["clean"].shape, (5, 2))
        self.assertTrue((folder / "trajectory_2.png").is_file())
        metrics = paired_invariance_metrics([[0, 0], [1, 1]], [[0, 2], [1, 3]], [0, 0], [10, 2])
        self.assertAlmostEqual(metrics["standardized_mse"], 0.5)
        (self.data / "masks" / "2" / "3.png").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "exact frame ID"):
            self.dataset("test", clip_length=None, foreground_mask_dir="masks")

    def test_evaluation_routes_versioned_checkpoints_and_preserves_cnn_dispatch(self):
        from lytime_paper.entrypoints import dispatch_evaluation
        config = self.root / "routing.yaml"
        config.write_text(yaml.safe_dump({"model_name": "vit-tide-2"}))
        checkpoint = self.root / "best.pt"
        checkpoint.touch()
        with mock.patch("lytime_paper.runner.main") as run:
            self.assertTrue(dispatch_evaluation([str(config), "NA", str(checkpoint), "eval-refine-train"]))
            run.assert_called_once_with([str(config), "--mode", "test", "--checkpoint", str(checkpoint)])
        with self.assertRaisesRegex(ValueError, "variational"):
            dispatch_evaluation([str(config), "NA", str(self.root / "old.ckpt"), "eval-eval"])
        config.write_text(yaml.safe_dump({"model_name": "encoder-decoder-64"}))
        with mock.patch("lytime_paper.runner.main") as run:
            self.assertFalse(dispatch_evaluation([str(config), "old", "NA", "eval-eval"]))
            run.assert_not_called()

    def test_runner_trains_probes_initializes_phase_two_and_resumes_on_synthetic_data(self):
        from lytime_paper.checkpoints import load_checkpoint
        from lytime_paper.runner import main
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cfg = {"model_name": "vit-tide", "dataset": "system", "data_filepath": str(self.root),
               "seed": 1, "if_cuda": False, "epochs": 1, "num_workers": 0,
               "train_batch": 2, "val_batch": 2, "test_batch": 2,
               "image_size": [8, 8], "patch_size": 2, "latent_dim": 4,
               "embed_dim": 4, "heads": 2, "depth": 1, "decoder_channels": 4,
               "context_frames": 2, "max_frames": 2, "prediction_horizon": 1,
               "forecast_skip_policy": "fixed_last_observed", "ranking_method": "greedy_forward",
               "forecast_report_horizon": 2, "forecast_report_long_horizon": 4,
               "selected_dim": 2, "target_file": "states.npy", "target_fields": [0],
               "augmentation": {"brightness": 0, "texture": 0, "occlusion_probability": 0},
               "nuisance_validation": {"plot_trajectories": 0, "conditions": {
                   "identity": {"brightness": 0, "texture": 0, "occlusion_probability": 0}}},
               "export_after_train": True, "log_dir": str(self.root / "runs")}
        config = self.root / "config.yaml"
        config.write_text(yaml.safe_dump(cfg))
        try:
            for script in ("main.py", "eval.py", "test.py"):
                command = [sys.executable, str(Path(__file__).resolve().parents[1] / script), str(config)]
                checked = subprocess.run(command + ["--mode", "check"], check=True, capture_output=True, text=True)
                self.assertEqual(json.loads(checked.stdout)["training_clip_frames"], 3)
            with contextlib.redirect_stdout(io.StringIO()):
                main([str(config), "--mode", "train"])
                first = self.root / "runs" / "system_vit-tide_1"
                main([str(config), "--mode", "probe"])
                ids = np.load(first / "variables" / "test" / "ids.npy")
                np.testing.assert_array_equal(ids, [[2, t] for t in range(1, 6)])
                artifact = json.loads((first / "probe.json").read_text())
                self.assertEqual(artifact["source"]["context_frames"], 2)
                phase_two = dict(cfg, model_name="vit-tide-2", lambda_lyap=0.1,
                                 phase1_checkpoint=str(first / "checkpoints" / "best.pt"),
                                 probe_artifact=str(first / "probe.json"))
                config.write_text(yaml.safe_dump(phase_two))
                main([str(config), "--mode", "train"])
                second = self.root / "runs" / "system_vit-tide-2_1"
                model = load_checkpoint(second / "checkpoints" / "last.pt", expected_phase=2)
                self.assertTrue(bool(model.encoder_frozen))
                self.assertEqual(np.load(second / "variables" / "test" / "state.npy").shape, (5, 2))
                main([str(config), "--mode", "validate"])
                validation = json.loads((second / "nuisance_validation" / "report.json").read_text())
                self.assertEqual(validation["conditions"]["identity"]["standardized_mse"], 0)
                mismatched = torch.load(second / "checkpoints" / "last.pt", weights_only=True)
                mismatched["extra_metadata"]["probe_artifact"]["latent_center"][0] += 1
                bad_checkpoint = second / "checkpoints" / "mismatched.pt"
                torch.save(mismatched, bad_checkpoint)
                with self.assertRaisesRegex(ValueError, "normalization"):
                    main([str(config), "--mode", "train", "--resume", str(bad_checkpoint)])
                phase_two["epochs"] = 2
                config.write_text(yaml.safe_dump(phase_two))
                main([str(config), "--mode", "train", "--resume"])
                _, metadata = load_checkpoint(second / "checkpoints" / "last.pt", return_metadata=True)
                self.assertEqual(metadata["training_state"]["completed_epoch"], 1)
                from lytime_paper import runner
                joint_cfg = dict(phase_two, epochs=1, phase2_encoder="finetune")
                joint_cfg.pop("export_after_train")
                joint_path = self.root / "runs" / "joint"
                config.write_text(yaml.safe_dump(joint_cfg))
                make_dataset = runner.make_dataset

                def training_splits_only(configuration, split, **kwargs):
                    self.assertNotEqual(split, "test", "Calibration must never consume a test dataset")
                    return make_dataset(configuration, split, **kwargs)

                with mock.patch.object(runner, "make_dataset", side_effect=training_splits_only):
                    main([str(config), "--mode", "train", "--output-dir", str(joint_path)])
                joint = load_checkpoint(joint_path / "checkpoints" / "last.pt")
                initial = load_checkpoint(first / "checkpoints" / "best.pt")
                self.assertFalse(bool(joint.encoder_frozen))
                self.assertFalse(torch.equal(joint.patch_embedding.weight, initial.patch_embedding.weight))
                for key in ("selected_mask", "center", "scale"):
                    self.assertTrue(torch.equal(getattr(joint, key), getattr(model, key)))
                readout = json.loads((joint_path / "current_readout.json").read_text())
                self.assertEqual(readout["train_trajectory_ids"], [0])
                self.assertEqual(readout["val_trajectory_ids"], [1])
                self.assertEqual(readout["source"]["phase2_encoder"], "finetune")
                with mock.patch.object(runner, "fit_active_readout", side_effect=AssertionError("Test must reuse calibration")):
                    main([str(config), "--mode", "test", "--output-dir", str(joint_path)])
                exported = json.loads((joint_path / "variables" / "metadata.json").read_text())["splits"]["test"]
                self.assertIn("current_readout", exported)
                self.assertIn("initial_probe", exported)
                forecast = json.loads((joint_path / "test_forecasts.json").read_text())
                self.assertTrue(forecast["common"]["available"])
                self.assertIn("physical_mse_per_target", forecast["long"])
                phase_two["context_frames"] = 1
                config.write_text(yaml.safe_dump(phase_two))
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    main([str(config), "--mode", "train", "--resume"])
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    unittest.main()
