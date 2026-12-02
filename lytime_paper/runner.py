"""Train, probe, and evaluate the deterministic video/state model.

The numerical choices in this runner are explicit configuration choices, not
recovered settings or evidence of the implementation used for published figures.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from .augmentations import ClipAugmentations
from .data import FrameClipDataset
from .intrinsic_dimension import two_nn
from .metrics import gaussian_kde_mutual_information
from .model import LyTimeT
from .probing import (evaluate_probe, fit_probe_ranking, load_probe_artifact,
                      save_probe_artifact, validate_probe_artifact,
                      RANKING_METHOD, GREEDY_RANKING_METHOD,
                      active_state_statistics, fit_active_readout, predict_active_readout,
                      evaluate_active_readout, save_active_readout, load_active_readout, predict_probe)


REPOSITORY = Path(__file__).resolve().parents[1]
MODEL_KEYS = ("image_size", "patch_size", "latent_dim", "depth", "heads", "max_frames",
              "dropout", "in_channels", "embed_dim", "mlp_ratio", "transition_hidden_dim",
              "transition_depth", "decoder_channels", "forecast_skip_policy", "lyapunov_matrix",
              "activation_checkpointing")


def _path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else REPOSITORY / path).resolve()


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _settings(cfg):
    name = cfg.get("model_name")
    if name not in {"vit-tide", "vit-tide-2"}:
        raise ValueError("This runner accepts model_name vit-tide or vit-tide-2")
    context = int(cfg.get("context_frames", 2))
    horizon = int(cfg.get("prediction_horizon", 8))
    if context < 1 or horizon < 1:
        raise ValueError("context_frames and prediction_horizon must be positive")
    for key, default in (("train_batch", 8), ("accumulate_grad_batches", 1), ("window_batch_size", 32)):
        value = cfg.get(key, default)
        if isinstance(value, bool) or int(value) != value or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if cfg.get("phase2_encoder", "frozen") not in {"frozen", "finetune"}:
        raise ValueError("phase2_encoder must be frozen or finetune")
    _ranking_method(cfg)
    model_cfg = {key: cfg[key] for key in MODEL_KEYS if key in cfg}
    model_cfg.setdefault("image_size", [128, 128])
    model_cfg.setdefault("max_frames", context)
    if model_cfg["max_frames"] < context:
        raise ValueError("max_frames must be at least context_frames")
    return (1 if name == "vit-tide" else 2), context, horizon, model_cfg


def _lyapunov_weight(cfg):
    default = 30.0 if cfg.get("model_name") == "vit-tide-2" else 0.0
    return float(cfg.get("lambda_lyap", default))


def _ranking_method(cfg):
    methods = {"max_positive": RANKING_METHOD, "univariate": RANKING_METHOD, RANKING_METHOD: RANKING_METHOD,
               "greedy_forward": GREEDY_RANKING_METHOD, GREEDY_RANKING_METHOD: GREEDY_RANKING_METHOD}
    name = cfg.get("ranking_method", "greedy_forward")
    if name not in methods:
        raise ValueError("ranking_method must be max_positive or greedy_forward")
    return methods[name]


def _target_sha256(cfg, dataset):
    value = cfg.get("target_file", "auto")
    path = Path("states.npy" if value == "auto" else value)
    if not path.is_absolute():
        path = dataset.dataset_root / path
    return _sha256(path)


def make_dataset(cfg, split, *, full_trajectories=False, labels=False):
    """Construct a checked dataset; label access is opt-in at every call site."""
    _, context, horizon, model_cfg = _settings(cfg)
    target_file = cfg.get("target_file", "auto") if labels else None
    if labels and target_file is None:
        raise ValueError("Supervised probing requires target_file (for example states.npy)")
    if target_file not in (None, "auto"):
        candidate = Path(target_file)
        if candidate.is_absolute():
            target_file = str(candidate)
    return FrameClipDataset(
        data_root=_path(cfg["data_filepath"]), dataset=cfg["dataset"],
        seed=cfg["seed"], split=split,
        clip_length=None if full_trajectories else context + horizon,
        stride=None if full_trajectories else cfg.get("clip_stride", 1),
        image_size=model_cfg["image_size"], target_file=target_file,
        target_fields=cfg.get("target_fields"),
        split_file=_path(cfg["split_file"]) if cfg.get("split_file") else None,
        foreground_mask_dir=cfg.get("foreground_mask_dir"),
    )


def _identity(cfg, dataset):
    phase, context, horizon, _ = _settings(cfg)
    return {
        "dataset": cfg["dataset"], "seed": int(cfg["seed"]), "phase": phase,
        "context_frames": context, "prediction_horizon": horizon,
        "data_root": str(dataset.data_root), "split_file_sha256": _sha256(dataset.split_file),
        "lr": float(cfg.get("lr", 0.001)), "weight_decay": float(cfg.get("weight_decay", 0.0)),
        "lr_schedule": list(cfg.get("lr_schedule", [])), "gamma": float(cfg.get("gamma", 0.5)),
        "lambda_pred": float(cfg.get("lambda_pred", 1.0)),
        "lambda_lyap": _lyapunov_weight(cfg),
        "train_batch": int(cfg.get("train_batch", 8)),
        "accumulate_grad_batches": int(cfg.get("accumulate_grad_batches", 1)),
        "window_batch_size": int(cfg.get("window_batch_size", 32)),
        "gradient_clip": float(cfg.get("gradient_clip", 1.0)),
        "clip_stride": cfg.get("clip_stride", 1), "augmentation": cfg.get("augmentation", {}),
        "validation_sampling": "full_trajectories_sample_weighted",
        "ranking_method": _ranking_method(cfg), "phase2_encoder": cfg.get("phase2_encoder", "frozen"),
        "selected_dim": cfg.get("selected_dim"), "target_fields": cfg.get("target_fields"),
        "target_file": cfg.get("target_file", "auto"),
        "foreground_mask_dir": cfg.get("foreground_mask_dir"),
    }


def _checkpoint_guard(metadata, cfg, dataset, *, resume=False):
    saved = metadata.get("extra_metadata", {}).get("run_identity")
    if saved is None:
        raise ValueError("Checkpoint is missing the run identity required for this runner")
    current = _identity(cfg, dataset)
    keys = list(current) if resume else ["dataset", "seed", "context_frames", "data_root", "split_file_sha256"]
    legacy_defaults = {"accumulate_grad_batches": 1, "window_batch_size": 32}
    mismatches = [key for key in keys if saved.get(key, legacy_defaults.get(key)) != current[key]]
    if mismatches:
        raise ValueError(f"Checkpoint/configuration mismatch: {', '.join(mismatches)}")
    _, _, _, requested = _settings(cfg)
    for key, value in requested.items():
        old = metadata["config"].get(key, "fixed_last_observed" if key == "forecast_skip_policy" else None)
        value = list(value) if isinstance(value, tuple) else value
        if old != value:
            raise ValueError(f"Checkpoint model setting differs: {key}: {old!r} != {value!r}")


def _rng_state():
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(), "torch": torch.get_rng_state(),
        "numpy": [numpy_state[0], numpy_state[1].tolist(), int(numpy_state[2]),
                  int(numpy_state[3]), float(numpy_state[4])],
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    value = state["numpy"]
    np.random.set_state((value[0], np.asarray(value[1], dtype=np.uint32), value[2], value[3], value[4]))
    if state["cuda"]:
        if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Resume requires the same CUDA device count as the saved RNG state")
        torch.cuda.set_rng_state_all(state["cuda"])


def _device(cfg, override):
    if override:
        device = torch.device(override)
    else:
        device = torch.device("cuda" if cfg.get("if_cuda", True) else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; use --device cpu for a CPU run")
    return device


def _epoch(model, loader, cfg, device, optimizer=None, augmentation=None):
    training = optimizer is not None
    model.train(training)
    _, context, horizon, _ = _settings(cfg)
    totals = {key: 0.0 for key in ("loss", "rec_loss", "pred_loss", "lyap_loss")}
    counts = {key: 0 for key in ("rec_loss", "pred_loss", "lyap_loss")}
    accumulation = int(cfg.get("accumulate_grad_batches", 1))
    pending_batches, pending_samples = 0, 0
    if training:
        optimizer.zero_grad(set_to_none=True)

    def step_accumulated_gradients():
        # Training clips have fixed length, so weighting by clip count matches
        # the loss on their concatenation, including a smaller final batch.
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(pending_samples)
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get("gradient_clip", 1.0)),
                                       error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    with torch.set_grad_enabled(training):
        for batch in loader:
            frames = batch["frames"].to(device)
            if training and augmentation is not None:
                foreground_mask = batch.get("foreground_mask")
                if foreground_mask is not None:
                    foreground_mask = foreground_mask.to(device)
                frames = augmentation(frames, foreground_mask=foreground_mask)
            result = model.compute_losses(frames, prediction_horizon=horizon,
                                          lambda_pred=float(cfg.get("lambda_pred", 1.0)),
                                          lambda_lyap=_lyapunov_weight(cfg),
                                          context_frames=context,
                                          window_batch_size=int(cfg.get("window_batch_size", 32)))
            if not bool(torch.isfinite(result["loss"])):
                raise FloatingPointError("Non-finite training/evaluation loss")
            if training:
                samples = frames.shape[0]
                (result["loss"] * samples).backward()
                pending_batches += 1
                pending_samples += samples
                if pending_batches == accumulation:
                    step_accumulated_gradients()
                    pending_batches, pending_samples = 0, 0
            reconstructed = result["target"].shape[0] * result["target"].shape[1]
            forecasted = int(np.prod(result["prediction_states"].shape[:3]))
            for key, count in (("rec_loss", reconstructed), ("pred_loss", forecasted), ("lyap_loss", forecasted)):
                totals[key] += float(result[key].detach()) * count
                counts[key] += count
        if training and pending_batches:
            step_accumulated_gradients()
    if not counts["rec_loss"]:
        raise ValueError("No clips available")
    result = {key: totals[key] / counts[key] for key in counts}
    result["loss"] = (result["rec_loss"] + float(cfg.get("lambda_pred", 1)) * result["pred_loss"]
                      + _lyapunov_weight(cfg) * result["lyap_loss"])
    return result


def collect_latents(model, cfg, split, device, *, labels=False):
    """Export one aligned row per observed frame with exactly C context frames."""
    dataset = make_dataset(cfg, split, full_trajectories=True, labels=labels)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=int(cfg.get("num_workers", 0)))
    _, context, _, _ = _settings(cfg)
    rows = {"latent": [], "state": [], "ids": []}
    if labels:
        rows["targets"] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            frames = batch["frames"].to(device)
            latent, _ = model.encode_windows(frames, context, window_batch_size=int(cfg.get("window_batch_size", 32)))
            state = model.active_state(latent)
            ids = batch["ids"][:, context - 1:]
            if latent.shape[:2] != ids.shape[:2]:
                raise RuntimeError("Encoder outputs and frame IDs are not aligned")
            rows["latent"].append(latent.flatten(0, 1).cpu().numpy())
            rows["state"].append(state.flatten(0, 1).cpu().numpy())
            rows["ids"].append(ids.flatten(0, 1).numpy())
            if labels:
                rows["targets"].append(batch["targets"][:, context - 1:].flatten(0, 1).numpy())
    result = {key: np.concatenate(values) for key, values in rows.items()}
    if len(np.unique(result["ids"], axis=0)) != len(result["ids"]):
        raise ValueError("Duplicate trajectory/frame rows in latent export")
    return result


def _export(model, cfg, output_dir, device, probe=None, readout=None):
    metadata = {"dataset": cfg["dataset"], "seed": int(cfg["seed"]),
                "model_config": model.config, "method": model.get_method(),
                "context_frames": _settings(cfg)[1], "frame_offset": _settings(cfg)[1] - 1,
                "selected_coordinate_order": model.selected_mask.nonzero().flatten().cpu().tolist(),
                "splits": {}}
    for split in ("train", "val", "test"):
        # Ground truth from test is opened only for the explicit held-out report.
        with_targets = split == "test" and probe is not None
        values = collect_latents(model, cfg, split, device, labels=with_targets)
        folder = output_dir / "variables" / split
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("ids", "latent", "state"):
            np.save(folder / f"{name}.npy", values[name])
        if readout is not None:
            np.save(folder / "physical_readout.npy", predict_active_readout(values["state"], readout))
        info = {"rows": len(values["ids"]), "trajectories": len(np.unique(values["ids"][:, 0]))}
        if split in {"train", "test"}:
            for key in ("latent", "state"):
                try:
                    info[f"{key}_two_nn"] = two_nn(values[key], return_metadata=True)
                except ValueError as error:
                    info[f"{key}_two_nn"] = {"estimate": None, "reason": str(error)}
        if with_targets:
            info["state_target_mi"] = gaussian_kde_mutual_information(
                values["state"], values["targets"],
                max_samples=int(cfg.get("mi_max_samples", 2048)), seed=int(cfg["seed"]))
            scores = {"probe_full": evaluate_probe(values["latent"], values["targets"], probe, selected=False),
                      "probe_selected": evaluate_probe(values["latent"], values["targets"], probe, selected=True)}
            if readout is None:
                info.update(scores)
            else:
                info["initial_probe"] = scores
                info["current_readout"] = evaluate_active_readout(values["state"], values["targets"], readout)
        metadata["splits"][split] = info
    _write_json(output_dir / "variables" / "metadata.json", metadata)
    return metadata


def run_probe(model, cfg, output_dir, device, checkpoint_path):
    if bool(model.selection_enabled):
        raise ValueError("Coordinate selection must be fitted from a phase-one checkpoint")
    selected_dim = cfg.get("selected_dim")
    if selected_dim is None:
        raise ValueError("Set selected_dim explicitly; a dimensionality prior is not an inferred result")
    train = collect_latents(model, cfg, "train", device, labels=True)
    val = collect_latents(model, cfg, "val", device, labels=True)
    artifact = fit_probe_ranking(train["latent"], train["targets"], val["latent"], val["targets"],
                                 selected_dim=selected_dim, train_ids=train["ids"], val_ids=val["ids"],
                                 ranking_method=_ranking_method(cfg))
    dataset = make_dataset(cfg, "train")
    artifact["source"] = {"checkpoint_sha256": _sha256(checkpoint_path),
                          "dataset": cfg["dataset"], "seed": int(cfg["seed"]),
                          "context_frames": _settings(cfg)[1],
                          "split_file_sha256": _sha256(dataset.split_file),
                          "target_fields": cfg.get("target_fields"),
                          "target_file": cfg.get("target_file", "auto"),
                          "target_file_sha256": _target_sha256(cfg, dataset)}
    path = output_dir / "probe.json"
    save_probe_artifact(path, artifact)
    print(f"Saved train/validation-only probe selection to {path}")
    return artifact


def _verify_probe(artifact, checkpoint_path, cfg, dataset):
    validate_probe_artifact(artifact)
    expected = {"checkpoint_sha256": _sha256(checkpoint_path), "dataset": cfg["dataset"],
                "seed": int(cfg["seed"]), "context_frames": _settings(cfg)[1],
                "split_file_sha256": _sha256(dataset.split_file),
                "target_fields": cfg.get("target_fields"),
                "target_file": cfg.get("target_file", "auto"),
                "target_file_sha256": _target_sha256(cfg, dataset)}
    if artifact.get("source") != expected:
        raise ValueError("Probe artifact does not match this phase-one checkpoint, split, or context setting")
    if cfg.get("selected_dim") != artifact["selected_dim"]:
        raise ValueError("selected_dim must match the fitted probe artifact")
    if artifact["ranking_method"] != _ranking_method(cfg):
        raise ValueError("ranking_method must match the fitted probe artifact")


def _validate_bound_probe(artifact, model, cfg, dataset):
    """Bind initial selection and normalization to the actual coordinate system."""
    validate_probe_artifact(artifact)
    if (not bool(model.selection_enabled)
            or bool(model.encoder_frozen) != (cfg.get("phase2_encoder", "frozen") == "frozen")):
        raise ValueError("Phase two encoder mode differs from the selected model/configuration")
    if (artifact["latent_dim"] != model.latent_dim
            or artifact["selected_indices"] != model.selected_indices.cpu().tolist()
            or artifact["selected_dim"] != cfg.get("selected_dim")
            or artifact["ranking_method"] != _ranking_method(cfg)):
        raise ValueError("Embedded probe selection does not match the model or configuration")
    for key, buffer in (("latent_center", model.center), ("latent_scale", model.scale)):
        expected = torch.as_tensor(artifact[key], dtype=buffer.dtype)
        if not torch.equal(buffer.detach().cpu(), expected):
            raise ValueError("Embedded probe normalization does not match the model")
    source = artifact.get("source", {})
    digest = source.get("checkpoint_sha256", "")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Embedded probe lacks a source checkpoint digest")
    expected = {"dataset": cfg["dataset"], "seed": int(cfg["seed"]),
                "context_frames": _settings(cfg)[1], "split_file_sha256": _sha256(dataset.split_file),
                "target_fields": cfg.get("target_fields"), "target_file": cfg.get("target_file", "auto"),
                "target_file_sha256": _target_sha256(cfg, dataset)}
    if any(source.get(key) != value for key, value in expected.items()):
        raise ValueError("Embedded probe provenance does not match this dataset, split, or target configuration")
    if (not artifact["split_provenance_checked"]
            or set(artifact["train_trajectory_ids"]) != set(dataset.splits["train"])
            or set(artifact["val_trajectory_ids"]) != set(dataset.splits["val"])):
        raise ValueError("Embedded probe train/validation trajectory IDs do not match the data split")


def calibrate_readout(model, cfg, output_dir, device, checkpoint_path, probe, initial_statistics=None):
    """Load a bound calibration or fit it from clean train/validation rows only."""
    dataset = make_dataset(cfg, "train")
    _validate_bound_probe(probe, model, cfg, dataset)
    source = {"checkpoint_sha256": _sha256(checkpoint_path),
              "phase1_checkpoint_sha256": probe["source"]["checkpoint_sha256"],
              "initial_probe_sha256": hashlib.sha256(json.dumps(probe, sort_keys=True).encode()).hexdigest(),
              "target_file_sha256": _target_sha256(cfg, dataset), "target_fields": cfg.get("target_fields"),
              "split_file_sha256": _sha256(dataset.split_file), "dataset": cfg["dataset"], "seed": int(cfg["seed"]),
              "data_root": str(dataset.data_root), "context_frames": _settings(cfg)[1],
              "phase2_encoder": cfg.get("phase2_encoder", "frozen"),
              "selected_indices": model.selected_indices.cpu().tolist(),
              "initial_latent_center": model.center.cpu().tolist(), "initial_latent_scale": model.scale.cpu().tolist()}
    destination = output_dir / "readouts" / f"{source['checkpoint_sha256']}.json"
    if destination.is_file():
        artifact = load_active_readout(destination)
        if (artifact["source"] != source or artifact["selected_indices"] != source["selected_indices"]
                or set(artifact["train_trajectory_ids"]) != set(dataset.splits["train"])
                or set(artifact["val_trajectory_ids"]) != set(dataset.splits["val"])):
            raise ValueError("Stored readout does not match the current checkpoint, targets, or split")
    else:
        train = collect_latents(model, cfg, "train", device, labels=True)
        val = collect_latents(model, cfg, "val", device, labels=True)
        artifact = fit_active_readout(train["state"], train["targets"], val["state"], val["targets"],
            train_ids=train["ids"], val_ids=val["ids"], selected_indices=model.selected_indices.cpu().tolist(),
            source=source, initial_train_statistics=initial_statistics)
        artifact["initial_probe"] = {
            "validation_encoded_full": evaluate_probe(val["latent"], val["targets"], probe),
            "validation_encoded_selected": evaluate_probe(val["latent"], val["targets"], probe, selected=True)}
        save_active_readout(destination, artifact)
    save_active_readout(output_dir / "current_readout.json", artifact)
    return artifact


def forecast_report(model, cfg, split, device, *, readout, initial_probe):
    """Score fixed-anchor forecasts using saved readouts, without refitting."""
    context = _settings(cfg)[1]
    horizons = {"common": int(cfg.get("forecast_report_horizon", 16)),
                "long": int(cfg.get("forecast_report_long_horizon", 58))}
    if min(horizons.values()) < 1:
        raise ValueError("Forecast report horizons must be positive")
    anchors = cfg.get("forecast_report_anchors", [0, 20, 40])
    totals = {key: {"pixel_squared_error": 0., "persistence_squared_error": 0.,
                   "predicted_variation": 0., "target_variation": 0., "pixels": 0,
                   "physical_squared_error": np.zeros(readout["target_dim"]),
                   "initial_physical_squared_error": np.zeros(readout["target_dim"]),
                   "frames": 0, "anchors": 0, "horizon_counts": {}} for key in horizons}
    dataset = make_dataset(cfg, split, full_trajectories=True, labels=True)
    data_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=int(cfg.get("num_workers", 0)))
    model.eval()
    with torch.no_grad():
        for batch in data_loader:
            frames = batch["frames"].to(device)
            for name, horizon in horizons.items():
                for start in anchors if name == "common" else [0]:
                    if type(start) is not int or start < 0:
                        raise ValueError("Forecast anchors must be nonnegative integer offsets")
                    actual = horizon if name == "common" else min(horizon, frames.shape[1] - context)
                    if actual < 1 or start + context + actual > frames.shape[1]:
                        continue
                    observed = frames[:, start:start + context]
                    predicted, states = model.forecast(observed, actual)
                    target = frames[:, start + context:start + context + actual]
                    physical = batch["targets"][:, start + context:start + context + actual].flatten(0, 1).numpy()
                    current = predict_active_readout(states.flatten(0, 1).cpu().numpy(), readout)
                    original = predict_probe(model.lift_state(states).flatten(0, 1).cpu().numpy(), initial_probe, selected=True)
                    total = totals[name]
                    total["pixel_squared_error"] += float((predicted - target).square().sum())
                    total["persistence_squared_error"] += float((observed[:, -1:] - target).square().sum())
                    total["predicted_variation"] += float((predicted - predicted.mean(1, keepdim=True)).square().sum())
                    total["target_variation"] += float((target - target.mean(1, keepdim=True)).square().sum())
                    total["physical_squared_error"] += np.square(current - physical).sum(axis=0)
                    total["initial_physical_squared_error"] += np.square(original - physical).sum(axis=0)
                    total["pixels"] += target.numel()
                    total["frames"] += len(physical)
                    total["anchors"] += 1
                    total["horizon_counts"][str(actual)] = total["horizon_counts"].get(str(actual), 0) + 1
    report = {"split": split, "context_frames": context, "requested_horizons": horizons,
              "anchors": anchors, "readout_checkpoint_sha256": readout["source"]["checkpoint_sha256"],
              "trajectory_ids": list(dataset.trajectory_ids), "denominator_floor": 1e-8}
    for name, total in totals.items():
        if not total["pixels"]:
            report[name] = {"available": False, "reason": "No trajectory accommodates this fixed horizon"}
            continue
        mse = total["physical_squared_error"] / total["frames"]
        initial_mse = total["initial_physical_squared_error"] / total["frames"]
        report[name] = {"available": True, "pixel_mse": total["pixel_squared_error"] / total["pixels"],
            "persistence_pixel_mse": total["persistence_squared_error"] / total["pixels"],
            "mse_over_persistence": total["pixel_squared_error"] / max(total["persistence_squared_error"], 1e-8 * total["pixels"]),
            "predicted_temporal_variance": total["predicted_variation"] / total["pixels"],
            "target_temporal_variance": total["target_variation"] / total["pixels"],
            "physical_mse_per_target": mse.tolist(),
            "train_standardized_physical_mse_per_target": (mse / np.square(readout["target_scale"])).tolist(),
            "initial_probe": {"physical_mse_per_target": initial_mse.tolist(),
                              "train_standardized_physical_mse_per_target": (initial_mse / np.square(initial_probe["target_scale"])).tolist()},
            "forecast_frames": total["frames"], "forecast_anchors": total["anchors"], "horizon_counts": total["horizon_counts"]}
    return report


def run_nuisance_validation(model, cfg, output_dir, device, checkpoint_path=None):
    """Construct datasets and pass training-only statistics to shared validation."""
    from .validation import evaluate_nuisance_invariance
    settings = cfg.get("nuisance_validation", {})
    center = scale = None
    if not bool(model.selection_enabled):
        train = collect_latents(model, cfg, "train", device, labels=False)["latent"]
        center, scale = train.mean(axis=0, dtype=np.float64), train.std(axis=0, dtype=np.float64)
        scale = np.where(scale > 0, scale, 1.0)
    source = {"dataset": cfg["dataset"], "seed": int(cfg["seed"]),
              "checkpoint_sha256": _sha256(checkpoint_path) if checkpoint_path is not None else None}
    return evaluate_nuisance_invariance(
        model, make_dataset(cfg, "test", full_trajectories=True, labels=False), output_dir,
        context_frames=_settings(cfg)[1], device=device, train_center=center, train_scale=scale,
        conditions=settings.get("conditions"), seed=int(settings.get("seed", int(cfg["seed"]) + 10000)),
        max_trajectories=settings.get("max_trajectories"),
        plot_trajectories=settings.get("plot_trajectories", 3),
        window_batch_size=int(cfg.get("window_batch_size", 32)), source_metadata=source,
    )


def _train(cfg, args, output_dir, device):
    from .checkpoints import load_checkpoint, save_checkpoint
    phase, _, _, model_cfg = _settings(cfg)
    train_data, val_data = make_dataset(cfg, "train"), make_dataset(cfg, "val", full_trajectories=True)
    probe = None
    initial_statistics = None
    resume_path = args.resume or cfg.get("resume")
    if resume_path:
        resume_path = output_dir / "checkpoints" / "last.pt" if resume_path == "auto" else _path(resume_path)
        if resume_path.parent.parent.resolve() != output_dir.resolve():
            raise ValueError("Resume must use this run's checkpoint directory; select its original --output-dir")
        model, metadata = load_checkpoint(resume_path, expected_phase=phase, return_metadata=True)
        _checkpoint_guard(metadata, cfg, train_data, resume=True)
        if metadata.get("training_state") is None:
            raise ValueError("This checkpoint has no optimizer/RNG state; it cannot resume training")
        probe = metadata.get("extra_metadata", {}).get("probe_artifact")
        initial_statistics = metadata.get("extra_metadata", {}).get("initial_train_state_statistics")
        if phase == 2 and probe is None:
            raise ValueError("Phase-two resume checkpoint is missing its probe artifact")
    else:
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(f"Run directory is not empty: {output_dir}; resume or choose --output-dir")
        if phase == 2:
            source_path = args.phase1_checkpoint or cfg.get("phase1_checkpoint")
            probe_path = args.probe_artifact or cfg.get("probe_artifact")
            if not source_path or not probe_path:
                raise ValueError("Phase two needs phase1_checkpoint and probe_artifact")
            source_path = _path(source_path)
            model, metadata = load_checkpoint(source_path, expected_phase=1, return_metadata=True)
            _checkpoint_guard(metadata, cfg, train_data)
            probe = load_probe_artifact(_path(probe_path))
            _verify_probe(probe, source_path, cfg, train_data)
            model.configure_selection(probe["selected_indices"], probe["latent_center"],
                                      probe["latent_scale"], freeze_encoder=cfg.get("phase2_encoder", "frozen") == "frozen")
        else:
            if _lyapunov_weight(cfg) != 0.0:
                raise ValueError("Lyapunov refinement belongs to phase two; phase one lambda_lyap must be zero")
            model = LyTimeT(**model_cfg)
    model.to(device)
    if phase == 2:
        _validate_bound_probe(probe, model, cfg, train_data)
        if not resume_path:
            initial_statistics = active_state_statistics(collect_latents(model, cfg, "train", device)["state"])
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=float(cfg.get("lr", 0.001)), weight_decay=float(cfg.get("weight_decay", 0.0)))
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, cfg.get("lr_schedule", []), gamma=float(cfg.get("gamma", 0.5)))
    start_epoch, best_loss = 0, float("inf")
    if resume_path:
        training = metadata["training_state"]
        optimizer.load_state_dict(training["optimizer"])
        scheduler.load_state_dict(training["scheduler"])
        start_epoch, best_loss = int(training["completed_epoch"]) + 1, float(training["best_val_loss"])
        history_path = output_dir / "history.jsonl"
        if history_path.exists():
            records = [json.loads(line) for line in history_path.read_text().splitlines() if line.strip()]
            if records and int(records[-1]["epoch"]) != start_epoch - 1:
                raise ValueError("Run history disagrees with the resume checkpoint epoch")
        _restore_rng(training["rng"])
    epochs = int(cfg.get("epochs", 1000))
    if epochs <= start_epoch:
        raise ValueError(f"epochs={epochs} leaves no epochs after completed epoch {start_epoch - 1}")
    workers = int(cfg.get("num_workers", 0))
    train_loader = DataLoader(train_data, batch_size=int(cfg.get("train_batch", 8)), shuffle=True, num_workers=workers)
    val_loader = DataLoader(val_data, batch_size=1, shuffle=False, num_workers=workers)
    augmentation_cfg = cfg.get("augmentation", {})
    augmentation = ClipAugmentations(**augmentation_cfg).to(device)
    if augmentation.config["background_probability"] and train_data.foreground_mask_root is None:
        raise ValueError("Background replacement requires foreground_mask_dir with explicit per-frame masks")
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "run_config.json", cfg)
    extra = {"run_identity": _identity(cfg, train_data), "probe_artifact": probe,
             "initial_train_state_statistics": initial_statistics}
    for epoch in range(start_epoch, epochs):
        train_metrics = _epoch(model, train_loader, cfg, device, optimizer=optimizer, augmentation=augmentation)
        val_metrics = _epoch(model, val_loader, cfg, device)
        scheduler.step()
        improved = val_metrics["loss"] < best_loss
        best_loss = min(best_loss, val_metrics["loss"])
        record = {"epoch": epoch, "train": train_metrics, "val": val_metrics, "lr": optimizer.param_groups[0]["lr"]}
        with (output_dir / "history.jsonl").open("a") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        training = {"completed_epoch": epoch, "best_val_loss": best_loss,
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "rng": _rng_state()}
        save_checkpoint(output_dir / "checkpoints" / "last.pt", model, phase=phase,
                        extra_metadata=extra, training_state=training)
        if improved:
            save_checkpoint(output_dir / "checkpoints" / "best.pt", model, phase=phase,
                            extra_metadata=extra, training_state=training)
        print(json.dumps(record), flush=True)
    best_path = output_dir / "checkpoints" / "best.pt"
    best = load_checkpoint(best_path, expected_phase=phase).to(device)
    readout = None
    if phase == 2:
        readout = calibrate_readout(best, cfg, output_dir, device, best_path, probe, initial_statistics)
        _write_json(output_dir / "validation_forecasts.json", forecast_report(
            best, cfg, "val", device, readout=readout, initial_probe=probe))
    # Held-out evaluation is explicit (--mode test). Retain the opt-in flag
    # for older workflows that deliberately export all splits after training.
    if cfg.get("export_after_train", False):
        _export(best, cfg, output_dir, device, probe=probe, readout=readout)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="YAML configuration")
    parser.add_argument("high_dim_ckpt_dir", nargs="?", help="Unused compatibility argument (NA for phase one)")
    parser.add_argument("--mode", choices=("train", "test", "probe", "validate", "check"), default="train")
    parser.add_argument("--checkpoint", help="Checkpoint for test/probe")
    parser.add_argument("--phase1-checkpoint", help="Strict phase-one initialization for phase two")
    parser.add_argument("--probe-artifact", help="Train/validation-fitted coordinate ranking")
    parser.add_argument("--resume", nargs="?", const="auto", help="Resume the last checkpoint or a specific file")
    parser.add_argument("--output-dir")
    parser.add_argument("--device", help="For example cpu or cuda:0")
    args = parser.parse_args(argv)
    with Path(args.config).open() as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError("Configuration must be a YAML mapping")
    phase, context, horizon, model_cfg = _settings(cfg)
    if args.mode == "probe" and phase != 1:
        raise ValueError("Run supervised probing with the phase-one configuration")
    if args.high_dim_ckpt_dir not in (None, "NA", "None", "none"):
        if phase == 2 and not args.phase1_checkpoint:
            args.phase1_checkpoint = args.high_dim_ckpt_dir
        else:
            raise ValueError("Use --checkpoint or --phase1-checkpoint with an explicit checkpoint file")
    run_name = f"{cfg['dataset']}_{cfg['model_name']}_{cfg['seed']}"
    output_dir = _path(args.output_dir) if args.output_dir else _path(cfg.get("log_dir", "logs")) / run_name
    if args.mode == "check":
        datasets = {split: make_dataset(cfg, split) for split in ("train", "val", "test")}
        print(json.dumps({"phase": phase, "context_frames": context, "prediction_horizon": horizon,
                          "training_clip_frames": context + horizon, "model": model_cfg,
                          "output_dir": str(output_dir),
                          "splits": {k: {"clips": len(v), "trajectories": len(v.trajectory_ids)} for k, v in datasets.items()}}, indent=2))
        return
    device = _device(cfg, args.device)
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    if args.mode == "train":
        _train(cfg, args, output_dir, device)
        return
    from .checkpoints import load_checkpoint
    checkpoint = _path(args.checkpoint or cfg.get("checkpoint", output_dir / "checkpoints" / "best.pt"))
    expected_phase = 1 if args.mode == "probe" else phase
    model, metadata = load_checkpoint(checkpoint, expected_phase=expected_phase, return_metadata=True)
    _checkpoint_guard(metadata, cfg, make_dataset(cfg, "train"))
    model.to(device)
    if args.mode == "probe":
        run_probe(model, cfg, output_dir, device, checkpoint)
    else:
        probe = metadata.get("extra_metadata", {}).get("probe_artifact")
        if phase == 2:
            _validate_bound_probe(probe, model, cfg, make_dataset(cfg, "train"))
        if args.mode == "validate":
            report = run_nuisance_validation(model, cfg, output_dir, device, checkpoint_path=checkpoint)
            print(json.dumps(report, indent=2))
            return
        probe_path = args.probe_artifact or cfg.get("probe_artifact")
        if probe_path and phase == 1:
            probe = load_probe_artifact(_path(probe_path))
            _verify_probe(probe, checkpoint, cfg, make_dataset(cfg, "train"))
        readout = None
        if phase == 2:
            readout = calibrate_readout(model, cfg, output_dir, device, checkpoint, probe,
                metadata["extra_metadata"].get("initial_train_state_statistics"))
        metrics = _epoch(model, DataLoader(make_dataset(cfg, "test", full_trajectories=True), batch_size=1,
                                         shuffle=False, num_workers=int(cfg.get("num_workers", 0))), cfg, device)
        _write_json(output_dir / "test_metrics.json", metrics)
        _export(model, cfg, output_dir, device, probe=probe, readout=readout)
        if readout is not None:
            _write_json(output_dir / "test_forecasts.json", forecast_report(
                model, cfg, "test", device, readout=readout, initial_probe=probe))
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
