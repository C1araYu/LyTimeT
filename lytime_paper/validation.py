"""Paired nuisance diagnostics for fixed physical trajectories.

These diagnostics measure representation sensitivity; they do not establish
statistical independence or identify a unique set of physical coordinates.
"""
from pathlib import Path

import numpy as np


def paired_invariance_metrics(clean, perturbed, train_center, train_scale):
    clean, perturbed = np.asarray(clean, dtype=np.float64), np.asarray(perturbed, dtype=np.float64)
    center, scale = np.asarray(train_center, dtype=np.float64), np.asarray(train_scale, dtype=np.float64)
    if (clean.ndim != 2 or min(clean.shape) < 1 or clean.shape != perturbed.shape
            or center.shape != (clean.shape[1],) or scale.shape != center.shape):
        raise ValueError("Paired states must be matching [N,D] arrays with D training statistics")
    if not all(np.isfinite(v).all() for v in (clean, perturbed, center, scale)) or np.any(scale <= 0):
        raise ValueError("States/statistics must be finite, and training scales strictly positive")
    normalized_clean, normalized_perturbed = (clean - center) / scale, (perturbed - center) / scale
    difference = normalized_perturbed - normalized_clean
    correlations = []
    for column in range(clean.shape[1]):
        a, b = normalized_clean[:, column], normalized_perturbed[:, column]
        a, b = a - a.mean(), b - b.mean()
        denominator = np.linalg.norm(a) * np.linalg.norm(b)
        correlations.append(float(np.clip(a @ b / denominator, -1, 1)) if denominator > 0 else None)
    return {"rows": len(clean), "dimensions": clean.shape[1],
            "normalization": "training_only_mean_and_standard_deviation",
            "clean_standardized_std_per_coordinate": normalized_clean.std(axis=0).tolist(),
            "constant_clean_coordinates": np.flatnonzero(normalized_clean.std(axis=0) == 0).tolist(),
            "standardized_mse": float(np.square(difference).mean()),
            "standardized_mse_per_coordinate": np.square(difference).mean(axis=0).tolist(),
            "maximum_standardized_absolute_change": float(np.abs(difference).max()),
            "paired_trajectory_correlation_per_coordinate": correlations}


def save_trajectory_overlay(path, ids, clean, perturbed, center, scale, coordinate_indices,
                            max_coordinates=6):
    """Plot a single trajectory; full-dimensional arrays are exported separately."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ids = np.asarray(ids)
    if ids.ndim != 2 or ids.shape[1] != 2 or len(np.unique(ids[:, 0])) != 1:
        raise ValueError("An overlay must contain exactly one trajectory with [trajectory,frame] IDs")
    left, right = (np.asarray(clean) - center) / scale, (np.asarray(perturbed) - center) / scale
    count = min(left.shape[1], int(max_coordinates))
    if count < 1:
        raise ValueError("At least one coordinate is required")
    figure, axes = plt.subplots(count, 1, figsize=(8, 2.1 * count), squeeze=False, sharex=True)
    for column in range(count):
        axis = axes[column, 0]
        axis.plot(ids[:, 1], left[:, column], label="Original frames", linewidth=1.5)
        axis.plot(ids[:, 1], right[:, column], label="Perturbed frames", linewidth=1.2, linestyle="--")
        axis.set_ylabel(f"z[{coordinate_indices[column]}]\n(train std)")
        axis.grid(alpha=0.2)
    axes[0, 0].legend()
    axes[-1, 0].set_xlabel("Frame ID (last observed frame)")
    figure.suptitle(f"Paired state trajectories — trajectory {int(ids[0, 0])}")
    figure.tight_layout()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def default_nuisance_conditions():
    common = {"brightness": 0.0, "texture": 0.0, "occlusion_probability": 0.0,
              "occlusion_fraction": 0.15, "background_probability": 0.0}
    return {"brightness": dict(common, brightness=0.2),
            "texture": dict(common, texture=0.05),
            "occlusion": dict(common, occlusion_probability=1.0),
            "background": dict(common, background_probability=1.0)}


def evaluate_nuisance_invariance(model, test_dataset, output_dir, *, context_frames,
                                 device="cpu", train_center=None, train_scale=None,
                                 conditions=None, seed=0, max_trajectories=None,
                                 plot_trajectories=3, window_batch_size=32,
                                 source_metadata=None):
    """Export matched held-out state trajectories under controlled perturbations.

    ``test_dataset`` yields dicts with frames [T,C,H,W], ids [T,2], and optional
    foreground_mask [T,1,H,W]; its split must be 'test'. No targets are used.
    Selected models use their frozen training statistics by default. Unselected
    models require explicit full-dimensional train_center/train_scale; this
    function never estimates normalization from held-out samples.
    """
    import json
    import torch
    from .augmentations import ClipAugmentations

    dataset, output_dir, device = test_dataset, Path(output_dir), torch.device(device)
    if getattr(dataset, "split", None) != "test":
        raise ValueError("Paired nuisance validation requires a held-out test dataset")
    context = int(context_frames)
    if context < 1 or int(window_batch_size) < 1:
        raise ValueError("context_frames and window_batch_size must be positive")
    conditions = default_nuisance_conditions() if conditions is None else conditions
    if not isinstance(conditions, dict) or not conditions:
        raise ValueError("conditions must be a nonempty name/config mapping")
    selected = model.selected_indices.detach().cpu().numpy()
    if train_center is None and train_scale is None and bool(model.selection_enabled):
        center = model.center.detach().cpu().numpy()[selected]
        scale = model.scale.detach().cpu().numpy()[selected]
        normalization_source = "frozen_training_statistics"
    else:
        if train_center is None or train_scale is None:
            raise ValueError("Unselected models require full-dimensional training-only center and scale")
        full_center = np.asarray(train_center, dtype=np.float64)
        full_scale = np.asarray(train_scale, dtype=np.float64)
        if full_center.shape != (model.latent_dim,) or full_scale.shape != full_center.shape:
            raise ValueError("Training statistics must contain all latent dimensions")
        center, scale = full_center[selected], full_scale[selected]
        normalization_source = "explicit_training_statistics"
    if not np.isfinite(center).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Training statistics must be finite and scales positive")
    limit = max_trajectories
    if limit is not None and (not isinstance(limit, int) or limit < 1):
        raise ValueError("max_trajectories must be a positive integer or null")
    plot_count = int(plot_trajectories)
    if plot_count < 0:
        raise ValueError("plot_trajectories must be nonnegative")
    seed = int(seed)
    report = {"split": "test", "seed": seed, "context_frames": context,
              "normalization_source": normalization_source,
              "selected_coordinate_order": selected.tolist(), "conditions": {},
              "interpretation": "Paired nuisance sensitivity; does not prove disentanglement or identifiability."}
    report["source"] = source_metadata or {}
    json.dumps(report, allow_nan=False)
    transforms, generators, collected = {}, {}, {}
    for index, (name, parameters) in enumerate(conditions.items()):
        if not isinstance(name, str) or not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name):
            raise ValueError("Nuisance condition names must use letters, numbers, underscores, or hyphens")
        transform = ClipAugmentations(**parameters).to(device)
        if transform.config["background_probability"] and dataset.foreground_mask_root is None:
            report["conditions"][name] = {"status": "unavailable", "reason": "foreground_mask_dir was not supplied"}
            continue
        transforms[name] = transform.train()
        generators[name] = torch.Generator(device=device).manual_seed(seed + index)
        collected[name] = {"ids": [], "clean": [], "perturbed": [], "pixel_squared_error": 0.0,
                           "pixel_values": 0, "changed_values": 0, "seed": seed + index,
                           "augmentation": transform.config}
    model.eval()
    for trajectory_index in range(len(dataset) if limit is None else min(limit, len(dataset))):
        item = dataset[trajectory_index]
        frames = item["frames"].unsqueeze(0).to(device)
        mask = item.get("foreground_mask")
        if mask is not None:
            mask = mask.unsqueeze(0).to(device)
        ids = item["ids"][context - 1:].numpy()
        with torch.no_grad():
            raw, _ = model.encode_windows(frames, context, window_batch_size=int(window_batch_size))
            clean = raw[0].index_select(-1, model.selected_indices).cpu().numpy()
            for name, transform in transforms.items():
                changed_frames = transform(frames, foreground_mask=mask, generator=generators[name])
                raw_changed, _ = model.encode_windows(changed_frames, context,
                                                       window_batch_size=int(window_batch_size))
                changed = raw_changed[0].index_select(-1, model.selected_indices).cpu().numpy()
                if clean.shape[0] != len(ids) or changed.shape != clean.shape:
                    raise RuntimeError("Paired nuisance trajectories are not aligned to the same frame IDs")
                values = collected[name]
                values["ids"].append(ids)
                values["clean"].append(clean)
                values["perturbed"].append(changed)
                delta = changed_frames - frames
                values["pixel_squared_error"] += float(delta.square().sum())
                values["changed_values"] += int((delta != 0).sum())
                values["pixel_values"] += delta.numel()
                if trajectory_index < plot_count:
                    save_trajectory_overlay(output_dir / "nuisance_validation" / name / f"trajectory_{int(ids[0, 0])}.png",
                                            ids, clean, changed, center, scale, selected)
    for name, values in collected.items():
        ids, clean, changed = (np.concatenate(values[key]) for key in ("ids", "clean", "perturbed"))
        folder = output_dir / "nuisance_validation" / name
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "paired_states.npz", ids=ids, clean=clean, perturbed=changed,
                            train_center=center, train_scale=scale, selected_indices=selected)
        report["conditions"][name] = {"status": "evaluated", "seed": values["seed"],
                                      "augmentation": values["augmentation"],
                                      "trajectories": len(np.unique(ids[:, 0])),
                                      "trajectory_ids": np.unique(ids[:, 0]).tolist(),
                                      "input_pixel_mse": values["pixel_squared_error"] / values["pixel_values"],
                                      "changed_pixel_value_fraction": values["changed_values"] / values["pixel_values"],
                                      **paired_invariance_metrics(clean, changed, center, scale)}
    report_path = output_dir / "nuisance_validation" / "report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
