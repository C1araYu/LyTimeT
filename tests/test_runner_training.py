"""Execution checks for full-model runner batch semantics and test isolation."""

import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch
import yaml

from lytime_paper import runner
from lytime_paper.model import LyTimeT


class RunnerTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_accumulation_matches_effective_batch_including_partial_group(self):
        torch.manual_seed(51)
        frames = torch.rand(11, 3, 3, 8, 8, dtype=torch.float64)
        for phase in (1, 2):
            with self.subTest(phase=phase):
                model = LyTimeT(image_size=(8, 8), patch_size=2, latent_dim=4,
                                embed_dim=4, heads=2, depth=1, max_frames=2,
                                decoder_channels=4, lyapunov_matrix="learned").double()
                if phase == 2:
                    model.configure_selection([0, 2], [0] * 4, [1] * 4,
                                              freeze_encoder=False)
                accumulated = copy.deepcopy(model)
                cfg = dict(model_name="vit-tide" if phase == 1 else "vit-tide-2",
                           context_frames=2, prediction_horizon=1,
                           lambda_pred=1.6, lambda_lyap=0.0 if phase == 1 else 0.2,
                           gradient_clip=0.4, window_batch_size=2)
                histories = []
                for current, batch_size, accumulation in ((model, 8, 1), (accumulated, 2, 4)):
                    optimizer = torch.optim.AdamW(current.parameters(), lr=3e-4, weight_decay=0)
                    history = []
                    step = optimizer.step

                    def recorded_step(*args, **kwargs):
                        result = step(*args, **kwargs)
                        history.append({name: value.detach().clone()
                                        for name, value in current.state_dict().items()})
                        return result

                    batches = [{"frames": frames[start:start + batch_size]}
                               for start in range(0, len(frames), batch_size)]
                    with mock.patch.object(optimizer, "step", side_effect=recorded_step):
                        runner._epoch(current, batches,
                                      dict(cfg, accumulate_grad_batches=accumulation),
                                      "cpu", optimizer=optimizer)
                    histories.append(history)
                self.assertEqual([len(value) for value in histories], [2, 2])
                for full_step, accumulated_step in zip(*histories):
                    for name in full_step:
                        torch.testing.assert_close(full_step[name], accumulated_step[name],
                                                   rtol=1e-9, atol=1e-10, msg=name)

    def test_loss_window_chunk_limit_applies_during_train_and_validation(self):
        model = LyTimeT(image_size=(8, 8), patch_size=2, latent_dim=4,
                        embed_dim=4, heads=2, depth=1, max_frames=2, decoder_channels=4)
        cfg = dict(model_name="vit-tide", context_frames=2, prediction_horizon=1,
                   window_batch_size=2)
        batches = [{"frames": torch.rand(3, 4, 3, 8, 8)}]
        for training in (False, True):
            with self.subTest(training=training):
                optimizer = torch.optim.SGD(model.parameters(), lr=1e-4) if training else None
                with mock.patch.object(model, "encode_clip", wraps=model.encode_clip) as encode:
                    runner._epoch(model, batches, cfg, "cpu", optimizer=optimizer)
                self.assertEqual(len(encode.call_args_list), 5)
                self.assertTrue(all(call.args[0].shape[0] <= 2 for call in encode.call_args_list))

    def test_default_train_does_not_open_held_out_split(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "system"
            (dataset / "datainfo").mkdir(parents=True)
            (dataset / "datainfo" / "data_split_dict_1.json").write_text(
                json.dumps({"train": [0], "val": [1], "test": [2]}))
            # The held-out directory is deliberately absent.
            for trajectory in (0, 1):
                folder = dataset / str(trajectory)
                folder.mkdir()
                for frame in range(4):
                    Image.fromarray(np.full((8, 8, 3), frame * 20, dtype=np.uint8)).save(
                        folder / f"{frame}.png")
            cfg = dict(model_name="vit-tide", dataset="system", data_filepath=str(root),
                       seed=1, if_cuda=False, epochs=1, num_workers=0, train_batch=1,
                       accumulate_grad_batches=2, window_batch_size=2,
                       image_size=[8, 8], patch_size=2, latent_dim=4, embed_dim=4,
                       heads=2, depth=1, decoder_channels=4,
                       context_frames=2, max_frames=2, prediction_horizon=1,
                       augmentation=dict(brightness=0, texture=0, occlusion_probability=0))
            config = root / "config.yaml"
            config.write_text(yaml.safe_dump(cfg))
            output = root / "run"
            original_make_dataset = runner.make_dataset
            splits = []

            def only_training_splits(configuration, split, **kwargs):
                self.assertNotEqual(split, "test")
                splits.append(split)
                return original_make_dataset(configuration, split, **kwargs)

            with mock.patch.object(runner, "make_dataset", side_effect=only_training_splits), \
                    mock.patch.object(runner, "_export", side_effect=AssertionError("Unexpected export")), \
                    contextlib.redirect_stdout(io.StringIO()):
                runner.main([str(config), "--mode", "train", "--output-dir", str(output)])
            self.assertEqual(splits, ["train", "val"])
            self.assertTrue((output / "checkpoints" / "best.pt").is_file())
            self.assertFalse((output / "variables" / "test").exists())


if __name__ == "__main__":
    unittest.main()
