#!/usr/bin/env python3
"""Bounded train/validation experiments with a shared forecasting criterion.

This script never constructs a test dataset. Its results describe the measured
candidate and update budget, not an optimum or recovered publication settings.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lytime_paper.augmentations import ClipAugmentations
from lytime_paper.checkpoints import load_checkpoint, save_checkpoint
from lytime_paper.data import FrameClipDataset
from lytime_paper.model import LyTimeT
from lytime_paper.metrics import gaussian_kde_mutual_information
from lytime_paper.intrinsic_dimension import two_nn
from lytime_paper.probing import (fit_probe_ranking, load_probe_artifact, predict_probe,
                                 save_probe_artifact, fit_affine_map)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def loader(dataset, batch_size, workers, shuffle=False, seed=0):
    lengths = {len(item[1]) for item in dataset.clips}
    if len(lengths) != 1:
        batch_size = 1
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      generator=torch.Generator().manual_seed(seed),
                      pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)


def collect_probe_rows(model, dataset, *, context, device, workers=0, batch_size=8):
    rows = {"latent": [], "targets": [], "ids": []}
    model.eval()
    with torch.no_grad():
        for batch in loader(dataset, batch_size, workers):
            latent, _ = model.encode_windows(batch["frames"].to(device), context)
            rows["latent"].append(latent.flatten(0, 1).cpu().numpy())
            rows["targets"].append(batch["targets"][:, context - 1:].flatten(0, 1).numpy())
            rows["ids"].append(batch["ids"][:, context - 1:].flatten(0, 1).numpy())
    return {key: np.concatenate(parts) for key, parts in rows.items()}


def active_probe_rows(model, rows):
    """Use the model's fixed initial normalization exactly once."""
    indices = model.selected_mask.nonzero().flatten().cpu().numpy()
    center, scale = model.center.detach().cpu().numpy(), model.scale.detach().cpu().numpy()
    return (rows["latent"][:, indices] - center[indices]) / scale[indices]


def active_state_statistics(states):
    states = np.asarray(states, dtype=np.float64)
    if states.ndim != 2 or len(states) < 2 or not np.isfinite(states).all():
        raise ValueError("Active states must be a finite matrix with at least two rows")
    mean = states.mean(axis=0)
    covariance = (states - mean).T @ (states - mean) / len(states)
    energy = np.square(states).sum(axis=1)
    return {"samples": len(states), "mean": mean.tolist(), "std": states.std(axis=0).tolist(),
            "covariance": covariance.tolist(),
            "covariance_eigenvalues": np.maximum(np.linalg.eigvalsh(covariance), 0).tolist(),
            "mean_squared_norm": float(energy.mean()),
            "squared_norm_quantiles": {str(q): float(np.quantile(energy, q)) for q in (0, 0.1, 0.5, 0.9, 1)},
            "units": "initial_phase1_train_standardized_selected_coordinates"}


def physical_scores(targets, predicted, target_scale):
    targets, predicted = np.asarray(targets, dtype=np.float64), np.asarray(predicted, dtype=np.float64)
    residual = np.square(targets - predicted)
    variance = np.square(targets - targets.mean(axis=0)).sum(axis=0)
    if np.any(variance <= 0) or not np.isfinite(residual).all():
        raise ValueError("Physical scores require varying targets and finite predictions")
    return {"r2_per_target": (1 - residual.sum(axis=0) / variance).tolist(),
            "amse": float(residual.mean(axis=0).sum()),
            "mse_per_target": residual.mean(axis=0).tolist(),
            "train_standardized_mse_per_target": (residual / np.square(target_scale)).mean(axis=0).tolist()}


def fit_active_readout(model, train_rows, val_rows, initial_probe, initial_statistics):
    """Calibrate fixed coordinates using only current clean training encodings."""
    if model.selected_indices.cpu().tolist() != initial_probe["selected_indices"]:
        raise ValueError("Readout must retain the initial selected coordinates")
    if set(train_rows["ids"][:, 0]) & set(val_rows["ids"][:, 0]):
        raise ValueError("Readout training and validation trajectories overlap")
    x = np.asarray(active_probe_rows(model, train_rows), dtype=np.float64)
    vx = np.asarray(active_probe_rows(model, val_rows), dtype=np.float64)
    y = np.asarray(train_rows["targets"], dtype=np.float64)
    vy = np.asarray(val_rows["targets"], dtype=np.float64)
    if not all(np.isfinite(array).all() for array in (x, vx, y, vy)):
        raise ValueError("Readout inputs must be finite")
    if len(x) != len(y) or len(vx) != len(vy):
        raise ValueError("Readout states and targets must be aligned")
    target_scale = y.std(axis=0)
    if np.any(target_scale <= 0):
        raise ValueError("Readout training targets must have nonzero variance")
    fitted = fit_affine_map(x, y)
    coefficients = np.asarray(fitted["coefficients"])
    intercept = np.asarray(fitted["intercept"])
    statistics = active_state_statistics(x)
    variance_floor = 1e-12
    statistics["variance_over_initial_per_coordinate"] = (
        np.square(statistics["std"]) / np.maximum(np.square(initial_statistics["std"]), variance_floor)).tolist()
    statistics["covariance_eigenvalues_over_initial"] = (
        np.asarray(statistics["covariance_eigenvalues"])
        / np.maximum(initial_statistics["covariance_eigenvalues"], variance_floor)).tolist()
    statistics["variance_ratio_denominator_floor"] = variance_floor
    artifact = {"method_version": "train_affine_active_readout_v1", "selected_indices": initial_probe["selected_indices"],
                **fitted,
                "target_scale": target_scale.tolist(), "train_samples": len(x), "val_samples": len(vx),
                "train_trajectory_ids": sorted(set(train_rows["ids"][:, 0].tolist())),
                "val_trajectory_ids": sorted(set(val_rows["ids"][:, 0].tolist())),
                "selection_and_normalization_fixed": True,
                "coefficient_norm_per_target": np.linalg.norm(coefficients, axis=0).tolist(),
                "target_standardized_coefficient_norm_per_target": np.linalg.norm(coefficients / target_scale, axis=0).tolist(),
                "initial_train_state_statistics": initial_statistics, "current_train_state_statistics": statistics,
                "train_encoded": physical_scores(y, x @ coefficients + intercept, target_scale),
                "validation_encoded": physical_scores(vy, vx @ coefficients + intercept, target_scale),
                "initial_probe": {"validation_encoded": physical_scores(
                    vy, predict_probe(val_rows["latent"], initial_probe, selected=True), target_scale)}}
    return artifact


def diagnose_phase1_run(run_dir, *, device="cpu", workers=0, batch_size=8,
                        ranking_methods=("max_positive", "greedy_forward")):
    """Fit coordinate rankings from one cached train/validation encoding pass."""
    output = Path(run_dir).resolve()
    checkpoint = output / "best.pt"
    model, metadata = load_checkpoint(checkpoint, expected_phase=1, return_metadata=True)
    protocol = metadata["extra_metadata"]["selection_protocol"]
    if digest(protocol["split_file"]) != protocol["split_sha256"]:
        raise ValueError("The split file changed since this checkpoint was trained")
    label_path = Path("states.npy" if protocol["target_file"] == "auto" else protocol["target_file"])
    if not label_path.is_absolute():
        label_path = Path(protocol["data_root"]) / protocol["dataset"] / label_path
    if digest(label_path) != protocol["target_file_sha256"]:
        raise ValueError("Physical target contents changed since this checkpoint was trained")
    binding = {"phase1_checkpoint_sha256": digest(checkpoint),
               **{key: protocol[key] for key in ("dataset", "seed", "context", "data_root", "split_sha256",
                                                 "target_fields", "target_file", "target_file_sha256")}}
    folder = output / "probe_cache" / binding["phase1_checkpoint_sha256"][:16]
    cache_file, cache_metadata = folder / "inputs.npz", folder / "metadata.json"
    reused = cache_file.is_file() and cache_metadata.is_file()
    if reused:
        cache_info = json.loads(cache_metadata.read_text())
        if cache_info.get("selection_source") != binding or cache_info.get("inputs_sha256") != digest(cache_file):
            raise ValueError("Cached probe inputs have incompatible provenance or contents")
        with np.load(cache_file, allow_pickle=False) as cached:
            rows = {split: {key: cached[f"{split}_{key}"] for key in ("latent", "targets", "ids")}
                    for split in ("train", "val")}
    else:
        if cache_file.exists() or cache_metadata.exists():
            raise ValueError("Incomplete probe input cache; preserve/repair it before retrying")
        model.to(device)
        rows = {}
        for split in ("train", "val"):
            dataset = FrameClipDataset(protocol["data_root"], protocol["dataset"], protocol["seed"], split,
                           clip_length=None, image_size=model.image_size, split_file=protocol["split_file"],
                           target_file=protocol["target_file"], target_fields=protocol["target_fields"])
            rows[split] = collect_probe_rows(model, dataset, context=protocol["context"],
                                             device=device, workers=workers, batch_size=batch_size)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_file, **{f"{split}_{key}": value for split, values in rows.items()
                                         for key, value in values.items()})
        write_json(cache_metadata, {"selection_source": binding, "inputs_sha256": digest(cache_file),
                                   "latent_dim": model.latent_dim, "train_rows": len(rows["train"]["ids"]),
                                   "val_rows": len(rows["val"]["ids"])})
    for split, values in rows.items():
        if (values["latent"].shape != (len(values["ids"]), model.latent_dim)
                or values["targets"].ndim != 2 or len(values["targets"]) != len(values["ids"])
                or values["ids"].ndim != 2 or values["ids"].shape[1] != 2
                or set(values["ids"][:, 0].tolist()) != set(protocol[f"{split}_trajectory_ids"])):
            raise ValueError("Cached probe row shapes or trajectory IDs do not match the trained split")
    methods = ["max_positive" if name == "univariate" else name for name in ranking_methods]
    report = {"selection_source": binding, "checkpoint_step": metadata["extra_metadata"]["step"],
              "cache_file": str(cache_file), "cache_reused": reused, "selected_dim": protocol.get("selected_dim", 2),
              "target_fields": protocol["target_fields"], "rankings": {},
              "probe_code_sha256": digest(Path(__file__).resolve().parents[1] / "lytime_paper" / "probing.py")}
    for method in dict.fromkeys(methods):
        if method not in {"max_positive", "greedy_forward"}:
            raise ValueError("Unknown ranking method")
        train, val = rows["train"], rows["val"]
        probe = fit_probe_ranking(train["latent"], train["targets"], val["latent"], val["targets"], selected_dim=protocol.get("selected_dim", 2),
                                 train_ids=train["ids"], val_ids=val["ids"], ranking_method=method)
        probe["selection_source"] = binding
        save_probe_artifact(output / f"probe_{method}.json", probe)
        report["rankings"][method] = {
            "selected_indices": probe["selected_indices"], "ranking_method": probe["ranking_method"],
            "full_validation_r2_per_target": probe["full_probe_validation_r2"],
            "selected_validation_r2_per_target": probe["selected_probe_validation_r2"],
            "full_minus_selected_r2_per_target": (np.asarray(probe["full_probe_validation_r2"])
                                                   - np.asarray(probe["selected_probe_validation_r2"])).tolist(),
            "minimum_selected_validation_r2": min(probe["selected_probe_validation_r2"])}
    write_json(output / "probe_rank_diagnostics.json", report)
    return report


def _empty_forecast_totals():
    return {"squared_error": 0.0, "persistence_squared_error": 0.0,
            "target_variation": 0.0, "predicted_variation": 0.0,
            "values": 0, "forecast_anchors": 0, "horizon_counts": {},
            "physical_squared_error": None, "normalized_physical_squared_error": None,
            "physical_rows": 0}


def _accumulate_physical(totals, predictions, physical, target_scale):
    difference = predictions - physical
    if not np.isfinite(difference).all():
        raise FloatingPointError("Physical readout produced non-finite predictions")
    squared = np.square(difference).sum(axis=0)
    normalized = np.square(difference / np.asarray(target_scale)).sum(axis=0)
    if totals["physical_squared_error"] is None:
        totals["physical_squared_error"] = squared
        totals["normalized_physical_squared_error"] = normalized
    else:
        totals["physical_squared_error"] += squared
        totals["normalized_physical_squared_error"] += normalized
    totals["physical_rows"] += len(physical)


def _physical_report(totals):
    return {"physical_mse_per_target": (totals["physical_squared_error"] / totals["physical_rows"]).tolist(),
            "train_standardized_physical_mse_per_target": (
                totals["normalized_physical_squared_error"] / totals["physical_rows"]).tolist()}


def _accumulate(totals, predicted, target, persistence, states=None, physical=None, probe=None,
                active_states=None, active_readout=None):
    if not bool(torch.isfinite(predicted).all()):
        raise FloatingPointError("Forecast produced non-finite pixels")
    totals["squared_error"] += float((predicted - target).square().sum())
    totals["persistence_squared_error"] += float((persistence - target).square().sum())
    totals["target_variation"] += float((target - target.mean(dim=1, keepdim=True)).square().sum())
    totals["predicted_variation"] += float((predicted - predicted.mean(dim=1, keepdim=True)).square().sum())
    totals["values"] += target.numel()
    totals["forecast_anchors"] += len(target)
    horizon = str(target.shape[1])
    totals["horizon_counts"][horizon] = totals["horizon_counts"].get(horizon, 0) + len(target)
    if physical is not None and probe is not None:
        predicted_physics = predict_probe(states, probe, selected=True)
        comparison = totals.setdefault("initial_probe", _empty_forecast_totals()) if active_readout is not None else totals
        _accumulate_physical(comparison, predicted_physics, physical, probe["target_scale"])
    if physical is not None and active_readout is not None:
        predicted_physics = (active_states @ np.asarray(active_readout["coefficients"])
                             + np.asarray(active_readout["intercept"]))
        _accumulate_physical(totals, predicted_physics, physical, active_readout["target_scale"])


def _finish(totals, epsilon):
    if not totals["values"]:
        raise ValueError("No validation trajectory has enough frames for the common forecast horizon")
    mse = totals["squared_error"] / totals["values"]
    persistence = totals["persistence_squared_error"] / totals["values"]
    target_variance = totals["target_variation"] / totals["values"]
    predicted_variance = totals["predicted_variation"] / totals["values"]
    report = {"pixel_mse": mse, "persistence_pixel_mse": persistence,
              "mse_over_persistence": mse / max(persistence, epsilon),
              "mse_over_target_temporal_variance": mse / max(target_variance, epsilon),
              "target_temporal_variance": target_variance,
              "predicted_temporal_variance": predicted_variance,
              "predicted_over_target_temporal_variance": predicted_variance / max(target_variance, epsilon),
              "denominator_floor": epsilon, "forecast_anchors": totals["forecast_anchors"],
              "forecast_images": sum(int(horizon) * count for horizon, count in totals["horizon_counts"].items()),
              "pixel_values": totals["values"],
              "horizon_counts": totals["horizon_counts"]}
    if totals["physical_rows"]:
        report.update(_physical_report(totals))
    if "initial_probe" in totals:
        report["initial_probe"] = _physical_report(totals["initial_probe"])
    return report


def validation_forecasts(model, data_loader, *, context=2, common_horizon=16,
                         anchors=(0, 20, 40), long_horizon=58, device="cpu", probe=None,
                         denominator_floor=1e-8, active_readout=None):
    """Compare every candidate on the same raw-frame validation forecasting task."""
    if getattr(data_loader.dataset, "split", None) != "val":
        raise ValueError("Selection scores must use the validation split")
    if context < 1 or common_horizon < 1 or long_horizon < 1 or denominator_floor <= 0:
        raise ValueError("Context, horizons, and denominator floor must be positive")
    common, extended = _empty_forecast_totals(), _empty_forecast_totals()
    model.eval()
    with torch.no_grad():
        for batch in data_loader:
            frames = batch["frames"].to(device)
            for start in anchors:
                start = int(start)
                if start < 0:
                    raise ValueError("Validation anchors must be nonnegative")
                if start + context + common_horizon > frames.shape[1]:
                    continue
                observed = frames[:, start:start + context]
                predicted, states = model.forecast(observed, common_horizon)
                target = frames[:, start + context:start + context + common_horizon]
                physical = raw_states = active_states = None
                if probe is not None or active_readout is not None:
                    if probe is not None:
                        raw_states = model.lift_state(states).flatten(0, 1).cpu().numpy()
                    if active_readout is not None:
                        active_states = states.flatten(0, 1).cpu().numpy()
                    physical = batch["targets"][:, start + context:start + context + common_horizon].flatten(0, 1).numpy()
                _accumulate(common, predicted, target, observed[:, -1:].expand_as(target), raw_states, physical, probe,
                            active_states, active_readout)
            actual_horizon = min(long_horizon, frames.shape[1] - context)
            if actual_horizon > 0:
                observed = frames[:, :context]
                predicted, states = model.forecast(observed, actual_horizon)
                target = frames[:, context:context + actual_horizon]
                physical = raw_states = active_states = None
                if probe is not None or active_readout is not None:
                    if probe is not None:
                        raw_states = model.lift_state(states).flatten(0, 1).cpu().numpy()
                    if active_readout is not None:
                        active_states = states.flatten(0, 1).cpu().numpy()
                    physical = batch["targets"][:, context:context + actual_horizon].flatten(0, 1).numpy()
                _accumulate(extended, predicted, target, observed[:, -1:].expand_as(target), raw_states, physical, probe,
                            active_states, active_readout)
    result = {"common": _finish(common, denominator_floor), "long": _finish(extended, denominator_floor),
              "context_frames": context, "common_horizon": common_horizon, "anchors": list(anchors),
              "long_horizon_requested": long_horizon,
              "selection_metric": "common.pixel_mse"}
    result["primary"] = result["common"]["pixel_mse"]
    return result


def run_candidate(configuration):
    total_started = time.monotonic()
    cfg = dict(configuration)
    defaults = dict(phase=1, dataset="spring_mass", seed=1, steps=1200, eval_every=300,
                    batch_size=8, num_workers=4, context=2, horizon=4, lr=0.001,
                    lambda_pred=1.0, lambda_lyap=0.0, ranking_method="max_positive",
                    device="cuda", model_config=None, phase1_checkpoint=None, probe_artifact=None,
                    target_file="states.npy", target_fields=[0, 1], common_horizon=16,
                    long_horizon=58, anchors=[0, 20, 40], denominator_floor=1e-8,
                    probe_diagnostics=False, probe_rank_diagnostics=False, phase2_encoder="frozen",
                    selected_dim=2, augmentation=None, foreground_mask_dir=None, gradient_accumulation=1)
    for key, value in defaults.items():
        cfg.setdefault(key, value)
    if (isinstance(cfg['gradient_accumulation'], bool)
            or not isinstance(cfg['gradient_accumulation'], int) or cfg['gradient_accumulation'] < 1):
        raise ValueError('gradient_accumulation must be a positive integer')
    if cfg["phase"] not in (1, 2) or min(cfg["steps"], cfg["eval_every"], cfg["batch_size"], cfg["context"], cfg["horizon"]) < 1:
        raise ValueError("Phase must be 1/2 and update/batch/context/horizon counts positive")
    if cfg["lr"] <= 0 or min(cfg["lambda_pred"], cfg["lambda_lyap"]) < 0:
        raise ValueError("Learning rate must be positive and objective weights nonnegative")
    if cfg["phase"] == 1 and cfg["lambda_lyap"] != 0:
        raise ValueError("Phase one must have lambda_lyap=0")
    if cfg["ranking_method"] not in {"max_positive", "univariate", "greedy_forward"}:
        raise ValueError("Unknown coordinate ranking method")
    if cfg["phase2_encoder"] not in {"frozen", "finetune"}:
        raise ValueError("Phase-two encoder mode must be frozen or finetune")
    if cfg["phase"] != 2 and cfg["phase2_encoder"] != "frozen":
        raise ValueError("Encoder finetuning is a phase-two ablation")
    if isinstance(cfg["selected_dim"], bool) or not isinstance(cfg["selected_dim"], int) or cfg["selected_dim"] < 1:
        raise ValueError("selected_dim must be a positive integer")
    output = Path(cfg["run_dir"]).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty run directory: {output}")
    device = torch.device(cfg["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)
    model_config = cfg["model_config"] or {}
    if isinstance(model_config, (str, Path)):
        with Path(model_config).open() as handle:
            model_config = yaml.safe_load(handle)
    model_config = dict(model_config)
    model_config.setdefault("image_size", [128, 128])
    model_config.setdefault("latent_dim", 64)
    model_config.setdefault("depth", 6)
    model_config.setdefault("heads", 8)
    model_config.setdefault("patch_size", 16)
    model_config.setdefault("max_frames", cfg["context"])
    data_root, split_file = Path(cfg["data_root"]).resolve(), Path(cfg["split_file"]).resolve()
    protocol = {key: cfg[key] for key in ("phase", "dataset", "seed", "context", "horizon", "lr",
                 "lambda_pred", "lambda_lyap", "ranking_method", "batch_size", "eval_every",
                 "common_horizon", "long_horizon", "anchors", "denominator_floor", "target_fields", "target_file")}
    protocol.update(data_root=str(data_root), split_file=str(split_file), split_sha256=digest(split_file),
                    training_stride=1, optimizer="AdamW", weight_decay=0.0, scheduler="constant",
                    gradient_clip=1.0, selected_dim=cfg["selected_dim"], planned_updates=cfg["steps"])
    protocol.update(gradient_accumulation=cfg['gradient_accumulation'],
                    effective_batch_size=cfg['batch_size'] * cfg['gradient_accumulation'])
    if cfg["phase"] == 2:
        protocol["phase2_encoder"] = cfg["phase2_encoder"]
        protocol["selected_indices_and_normalization_fixed"] = True
    repository = Path(__file__).resolve().parents[1]
    source_paths = ["scripts/select_implementation.py", "lytime_paper/model.py", "lytime_paper/data.py",
                    "lytime_paper/augmentations.py", "lytime_paper/probing.py", "lytime_paper/checkpoints.py"]
    protocol["source_files_sha256"] = {name: digest(repository / name) for name in source_paths}
    protocol["source_bundle_sha256"] = hashlib.sha256(json.dumps(protocol["source_files_sha256"], sort_keys=True).encode()).hexdigest()
    label_path = Path("states.npy" if cfg["target_file"] == "auto" else cfg["target_file"])
    if not label_path.is_absolute():
        label_path = data_root / cfg["dataset"] / label_path
    protocol["target_file_sha256"] = digest(label_path) if label_path.is_file() else None
    source_checkpoint = None
    if cfg["phase"] == 2:
        if not cfg["phase1_checkpoint"]:
            raise ValueError("Phase two requires --phase1-checkpoint")
        source_checkpoint = Path(cfg["phase1_checkpoint"]).resolve()
        model, source = load_checkpoint(source_checkpoint, expected_phase=1, return_metadata=True)
        previous = source["extra_metadata"].get("selection_protocol")
        if previous is None or any(previous.get(key) != protocol[key] for key in
                                   ("dataset", "seed", "context", "data_root", "split_sha256")):
            raise ValueError("Phase-one checkpoint does not match the selection dataset, split, seed, and context")
        if cfg["model_config"] and model.config != LyTimeT(**model_config).config:
            raise ValueError("Requested architecture differs from the phase-one checkpoint")
        protocol["phase1_checkpoint_sha256"] = digest(source_checkpoint)
    else:
        model = LyTimeT(**model_config)
    model.to(device)
    protocol["model_config"] = model.config

    def dataset(split, full=False, labels=False):
        if split not in {"train", "val"}:
            raise ValueError("The selection harness never opens a test dataset")
        return FrameClipDataset(data_root, cfg["dataset"], seed, split,
                    clip_length=None if full else cfg["context"] + cfg["horizon"],
                    stride=None if full else 1, image_size=model.image_size, split_file=split_file,
                    target_file=cfg["target_file"] if labels else None,
                    target_fields=cfg["target_fields"] if labels else None,
                    foreground_mask_dir=cfg["foreground_mask_dir"])

    train_data = dataset("train")
    val_data = dataset("val", full=True, labels=cfg["phase"] == 2)
    protocol["train_trajectory_ids"] = list(train_data.trajectory_ids)
    protocol["val_trajectory_ids"] = list(val_data.trajectory_ids)
    protocol["training_clip_count"] = len(train_data)
    protocol["training_frames_per_clip"] = cfg["context"] + cfg["horizon"]
    probe = None
    initial_train_rows = None

    def fit_probes():
        nonlocal initial_train_rows
        train_rows = collect_probe_rows(model, dataset("train", full=True, labels=True),
                                       context=cfg["context"], device=device, workers=cfg["num_workers"], batch_size=cfg["batch_size"])
        val_rows = collect_probe_rows(model, dataset("val", full=True, labels=True),
                                     context=cfg["context"], device=device, workers=cfg["num_workers"], batch_size=cfg["batch_size"])
        initial_train_rows = train_rows
        return fit_probe_ranking(train_rows["latent"], train_rows["targets"], val_rows["latent"], val_rows["targets"],
                                 selected_dim=cfg["selected_dim"], train_ids=train_rows["ids"], val_ids=val_rows["ids"],
                                 ranking_method=cfg["ranking_method"])

    if cfg["phase"] == 2:
        binding = {key: protocol[key] for key in ("phase1_checkpoint_sha256", "dataset", "seed", "context",
                                                "data_root", "split_sha256", "target_fields", "target_file", "target_file_sha256")}
        if cfg["probe_artifact"]:
            probe = load_probe_artifact(cfg["probe_artifact"])
            expected = ("train_forward_ols_mean_validation_r2_index_ties_v1" if cfg["ranking_method"] == "greedy_forward"
                        else "train_univariate_ols_max_positive_validation_r2_index_ties_v1")
            if (probe.get("selection_source") != binding or probe["ranking_method"] != expected
                    or probe["selected_dim"] != cfg["selected_dim"] or probe["latent_dim"] != model.latent_dim
                    or not probe["split_provenance_checked"]
                    or set(probe["train_trajectory_ids"]) != set(train_data.trajectory_ids)
                    or set(probe["val_trajectory_ids"]) != set(val_data.trajectory_ids)):
                raise ValueError("Cached probe artifact does not match this source, ranking, or split")
        else:
            probe = fit_probes()
            probe["selection_source"] = binding
        model.configure_selection(probe["selected_indices"], probe["latent_center"], probe["latent_scale"],
                                  freeze_encoder=cfg["phase2_encoder"] == "frozen")
        if initial_train_rows is None:
            initial_train_rows = collect_probe_rows(model, dataset("train", full=True, labels=True),
                context=cfg["context"], device=device, workers=cfg["num_workers"], batch_size=cfg["batch_size"])
        initial_statistics = active_state_statistics(active_probe_rows(model, initial_train_rows))
        del initial_train_rows
    augmentation = ClipAugmentations(**(cfg["augmentation"] or {})).to(device)
    if augmentation.config["background_probability"] and train_data.foreground_mask_root is None:
        raise ValueError("Background replacement requires explicit foreground masks")
    protocol["augmentation"] = augmentation.config
    output.mkdir(parents=True, exist_ok=True)
    if probe is not None:
        save_probe_artifact(output / "probe.json", probe)
        protocol["initial_probe_sha256"] = digest(output / "probe.json")
        write_json(output / "initial_train_state_statistics.json", initial_statistics)
    write_json(output / "protocol.json", protocol)
    training_loader = loader(train_data, cfg["batch_size"], cfg["num_workers"], shuffle=True, seed=seed)
    validation_loader = loader(val_data, cfg["batch_size"], cfg["num_workers"])
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=0.0)
    started = time.monotonic()
    preparation_seconds = started - total_started
    training_clip_presentations = training_frame_presentations = 0
    best_score, best_step, best_metrics = float("inf"), 0, None
    recent = {key: 0.0 for key in ("loss", "rec_loss", "pred_loss", "lyap_loss")}
    recent_count = 0
    extra = {"selection_protocol": protocol, "probe_artifact": probe}

    def evaluate(step):
        nonlocal best_score, best_step, best_metrics, recent_count
        metrics = validation_forecasts(model, validation_loader, context=cfg["context"],
                    common_horizon=cfg["common_horizon"], anchors=cfg["anchors"], long_horizon=cfg["long_horizon"],
                    device=device, probe=probe, denominator_floor=cfg["denominator_floor"])
        if probe is not None:
            for forecast in (metrics["common"], metrics["long"]):
                keys = ("physical_mse_per_target", "train_standardized_physical_mse_per_target")
                forecast["initial_probe"] = {key: forecast[key] for key in keys}
                if cfg["phase2_encoder"] == "finetune":
                    for key in keys:
                        del forecast[key]
        record = {"step": step, "elapsed_seconds": time.monotonic() - started,
                  "train": {key: value / recent_count for key, value in recent.items()} if recent_count else None,
                  "validation": metrics}
        if model.lyapunov_matrix == "learned":
            with torch.no_grad():
                indices = model.selected_indices
                matrix = model.lyapunov_weight[indices][:, indices].float()
                singular = torch.linalg.svdvals(matrix)
                record["lyapunov_matrix"] = {
                    "frobenius_norm": float(matrix.norm()),
                    "min_singular_value": float(singular.min()),
                    "max_singular_value": float(singular.max()),
                    "identity_relative_norm": float(matrix.norm() / len(indices) ** .5),
                }
        if probe is not None:
            record["initial_probe"] = {
                "coordinate_selection_validation_r2_per_target": probe["selected_probe_validation_r2"],
                "full_encoded_validation_r2_per_target": probe["full_probe_validation_r2"]}
            if cfg["phase2_encoder"] == "frozen":
                record.update(record["initial_probe"])
        with (output / "progress.jsonl").open("a") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        if metrics["primary"] < best_score:
            best_score, best_step, best_metrics = metrics["primary"], step, metrics
            save_checkpoint(output / "best.pt", model, extra_metadata=dict(extra, step=step, validation=metrics))
        save_checkpoint(output / "last.pt", model, extra_metadata=dict(extra, step=step, validation=metrics),
                        training_state={"completed_updates": step, "optimizer": optimizer.state_dict(),
                                        "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
                                        "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []})
        save_checkpoint(output / "checkpoints" / f"step_{step}.pt", model,
                        extra_metadata=dict(extra, step=step, validation=metrics))
        print(json.dumps(record, allow_nan=False), flush=True)
        for key in recent:
            recent[key] = 0.0
        recent_count = 0
        return metrics

    evaluate(0)
    iterator = iter(training_loader)
    for step in range(1, int(cfg["steps"]) + 1):
        batches=[]
        for _ in range(cfg['gradient_accumulation']):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(training_loader)
                batch = next(iterator)
            batches.append(batch)
        samples=sum(len(batch['frames']) for batch in batches)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for batch in batches:
            mask = batch.get("foreground_mask")
            frames = augmentation(batch["frames"].to(device),
                                  foreground_mask=None if mask is None else mask.to(device))
            training_clip_presentations += len(frames)
            training_frame_presentations += frames.shape[0] * frames.shape[1]
            losses = model.compute_losses(frames, prediction_horizon=cfg["horizon"], context_frames=cfg["context"],
                                          lambda_pred=cfg["lambda_pred"], lambda_lyap=cfg["lambda_lyap"])
            if not bool(torch.isfinite(losses["loss"])):
                raise FloatingPointError("Non-finite optimization loss")
            (losses["loss"] * (len(frames) / samples)).backward()
            for key in recent:
                recent[key] += float(losses[key].detach()) * len(frames)
            recent_count += len(frames)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            final_metrics = evaluate(step)
    save_checkpoint(output / "final.pt", model, extra_metadata=dict(extra, step=cfg["steps"], validation=final_metrics))
    report = {"status": "complete", "completed_updates": cfg["steps"], "best_step": best_step,
              "selection_metric": "common.pixel_mse", "best_validation": best_metrics,
              "final_validation": final_metrics, "elapsed_seconds": time.monotonic() - started,
              "train_trajectories": len(train_data.trajectory_ids), "val_trajectories": len(val_data.trajectory_ids),
              "test_dataset_opened": False, "parameter_count": sum(p.numel() for p in model.parameters()),
              "planned_updates": cfg["steps"], "preparation_seconds": preparation_seconds,
              "training_clip_presentations": training_clip_presentations,
              "training_frame_presentations": training_frame_presentations,
              "source_bundle_sha256": protocol["source_bundle_sha256"],
              "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
    if probe is not None:
        report["selected_indices"] = probe["selected_indices"]
        report["phase2_encoder"] = cfg["phase2_encoder"]
        report["initial_probe"] = {
            "coordinate_selection_validation_r2_per_target": probe["selected_probe_validation_r2"],
            "full_encoded_validation_r2_per_target": probe["full_probe_validation_r2"]}
        if cfg["phase2_encoder"] == "frozen":
            report.update(report["initial_probe"])
        model, best_metadata = load_checkpoint(output / "best.pt", expected_phase=2, return_metadata=True)
        model.to(device)
        if model.selected_indices.cpu().tolist() != probe["selected_indices"]:
            raise ValueError("Training changed the selected coordinates")
        for field, key in (("center", "latent_center"), ("scale", "latent_scale")):
            if not torch.equal(getattr(model, field).cpu(), torch.tensor(probe[key], dtype=model.center.dtype)):
                raise ValueError("Training changed the initial state normalization")
        current_rows = {split: collect_probe_rows(model, dataset(split, full=True, labels=True),
            context=cfg["context"], device=device, workers=cfg["num_workers"], batch_size=cfg["batch_size"])
            for split in ("train", "val")}
        readout = fit_active_readout(model, current_rows["train"], current_rows["val"], probe, initial_statistics)
        readout["source"] = {"checkpoint_sha256": digest(output / "best.pt"), "checkpoint_step": best_metadata["extra_metadata"]["step"],
            **{key: protocol[key] for key in ("phase1_checkpoint_sha256", "initial_probe_sha256", "target_file_sha256",
                "split_sha256", "dataset", "seed", "context", "target_fields", "phase2_encoder")},
            "initial_latent_center": probe["latent_center"], "initial_latent_scale": probe["latent_scale"],
            "train_ids_sha256": hashlib.sha256(current_rows["train"]["ids"].tobytes()).hexdigest()}
        calibrated = validation_forecasts(model, validation_loader, context=cfg["context"],
            common_horizon=cfg["common_horizon"], anchors=cfg["anchors"], long_horizon=cfg["long_horizon"],
            device=device, probe=probe, denominator_floor=cfg["denominator_floor"], active_readout=readout)
        write_json(output / "current_readout.json", readout)
        report["best_checkpoint_current_readout"] = {"artifact": "current_readout.json", "source": readout["source"],
            "validation_encoded": readout["validation_encoded"], "initial_probe": readout["initial_probe"],
            "validation_forecasts": calibrated, "current_train_state_statistics": readout["current_train_state_statistics"],
            "coefficient_norm_per_target": readout["coefficient_norm_per_target"],
            "target_standardized_coefficient_norm_per_target": readout["target_standardized_coefficient_norm_per_target"],
            "design_condition_number": readout["design_condition_number"], "design_rank_deficient": readout["design_rank_deficient"]}
        active_validation = active_probe_rows(model, current_rows["val"])
        try:
            id_result = two_nn(active_validation, return_metadata=True)
        except ValueError as error:
            id_result = {"estimate": None, "reason": str(error)}
        report["paper_validation_metrics"] = {
            "split": "val", "checkpoint": "best.pt",
            "amse": readout["validation_encoded"]["amse"],
            "mi": gaussian_kde_mutual_information(active_validation, current_rows["val"]["targets"], seed=seed),
            "two_nn": id_result,
        }
    if cfg["phase"] == 1 and (cfg["probe_diagnostics"] or cfg["probe_rank_diagnostics"]):
        methods = ("max_positive", "greedy_forward") if cfg["probe_rank_diagnostics"] else (cfg["ranking_method"],)
        diagnostics = diagnose_phase1_run(output, device=device, workers=cfg["num_workers"],
                                          batch_size=cfg["batch_size"], ranking_methods=methods)
        report["probe_rank_diagnostics"] = diagnostics
        method = "max_positive" if cfg["ranking_method"] == "univariate" else cfg["ranking_method"]
        probe = load_probe_artifact(output / f"probe_{method}.json")
        save_probe_artifact(output / "probe.json", probe)
        report["coordinate_selection_validation_r2_per_target"] = probe["selected_probe_validation_r2"]
        report["full_encoded_validation_r2_per_target"] = probe["full_probe_validation_r2"]
    report["total_elapsed_seconds"] = time.monotonic() - total_started
    write_json(output / "summary.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", type=int, choices=(1, 2), default=1)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--split-file")
    parser.add_argument("--dataset", default="spring_mass")
    for flag, default in (("seed", 1), ("steps", 1200), ("eval-every", 300), ("batch-size", 8),
                          ("num-workers", 4), ("context", 2), ("horizon", 4), ("common-horizon", 16), ("long-horizon", 58)):
        parser.add_argument("--" + flag, type=int, default=default)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lambda-pred", type=float, default=1.0)
    parser.add_argument("--lambda-lyap", type=float, default=0.0)
    parser.add_argument("--selected-dim", type=int, default=2)
    parser.add_argument("--ranking-method", choices=("max_positive", "univariate", "greedy_forward"), default="max_positive")
    parser.add_argument("--phase1-checkpoint")
    parser.add_argument("--phase2-encoder", choices=("frozen", "finetune"), default="frozen")
    parser.add_argument("--probe-artifact")
    parser.add_argument("--model-config", help="JSON/YAML mapping of LyTimeT architecture parameters")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--target-file", default="states.npy")
    parser.add_argument("--target-fields", default="0,1")
    parser.add_argument("--probe-diagnostics", action="store_true")
    parser.add_argument("--probe-rank-diagnostics", action="store_true", help="Compare both ranking methods using one cached encoder pass per split")
    parser.add_argument("--diagnostics-only", action="store_true", help="Diagnose an existing run's best.pt without training")
    args = vars(parser.parse_args(argv))
    if args.pop("diagnostics_only"):
        methods = ("max_positive", "greedy_forward") if args["probe_rank_diagnostics"] else (args["ranking_method"],)
        report = diagnose_phase1_run(args["run_dir"], device=args["device"], workers=args["num_workers"],
                                     batch_size=args["batch_size"], ranking_methods=methods)
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    if not args["data_root"] or not args["split_file"]:
        parser.error("--data-root and --split-file are required for training")
    args["target_fields"] = [int(value) for value in args["target_fields"].split(",")]
    run_candidate(args)


if __name__ == "__main__":
    main()
