"""Split-safe supervised coordinate selection.

This implementation fits one affine, univariate least-squares probe per latent/target
pair on training data.  A coordinate's score is its largest positive validation
R² across targets.  Ties use the original coordinate index.  ``selected_dim`` is
an explicit dimensionality prior, not a dimension discovered by this routine.
All centering, scaling, and multivariate probes are fitted on training data only.
``ranked_indices`` preserves importance order; ``selected_indices`` is sorted
by coordinate index to match a model's boolean-mask selection order.
"""

import json
from pathlib import Path

import numpy as np


METHOD_VERSION = "linear_probing_v1"
SCHEMA_VERSION = 1
RANKING_METHOD = "train_univariate_ols_max_positive_validation_r2_index_ties_v1"


def _matrix(value, name):
    raw = np.asarray(value)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real-valued")
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain numbers") from error
    if array.ndim != 2 or min(array.shape) < 1:
        raise ValueError(f"{name} must be a nonempty [samples, features] matrix")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _r2(targets, predictions):
    denominator = np.sum((targets - targets.mean(axis=0)) ** 2, axis=0)
    if np.any(denominator <= 0):
        raise ValueError("R² is undefined for constant target columns")
    result = 1.0 - np.sum((targets - predictions) ** 2, axis=0) / denominator
    if not np.isfinite(result).all():
        raise ValueError("Probe scores are nonfinite; check input magnitudes")
    return result


def _trajectory_ids(ids, count, name):
    values = np.asarray(ids)
    if values.ndim == 2 and values.shape[1] >= 1:
        values = values[:, 0]
    if values.ndim != 1 or len(values) != count:
        raise ValueError(f"{name} must provide one trajectory ID per latent row")
    converted = []
    for item in values.tolist():
        if isinstance(item, bool) or not isinstance(item, (str, int)):
            raise ValueError(f"{name} trajectory IDs must be integers or strings")
        converted.append(item)
    return sorted(set(converted), key=lambda item: (type(item).__name__, item))


def fit_probe_ranking(train_latents, train_targets, val_latents, val_targets,
                      selected_dim, train_ids=None, val_ids=None):
    """Fit train-only probes and select coordinates using validation scores.

    Arrays are [samples, features]; physical targets must be frame-aligned by the
    caller.  IDs, when supplied, are per-row trajectory IDs or [trajectory, time]
    pairs.  Both splits' IDs are required together and must be disjoint.  No test
    input is accepted.  Returns a JSON-safe artifact containing numeric lists.
    Constant latent columns receive unit scale and zero univariate slope;
    constant target columns are rejected because their R² is undefined.
    """
    x = _matrix(train_latents, "train_latents")
    y = _matrix(train_targets, "train_targets")
    vx = _matrix(val_latents, "val_latents")
    vy = _matrix(val_targets, "val_targets")
    if len(x) != len(y) or len(vx) != len(vy):
        raise ValueError("Latent and target sample counts must match within each split")
    if min(len(x), len(vx)) < 2:
        raise ValueError("Training and validation each require at least two samples")
    if x.shape[1] != vx.shape[1] or y.shape[1] != vy.shape[1]:
        raise ValueError("Training and validation feature dimensions must match")
    if (isinstance(selected_dim, (bool, np.bool_))
            or not isinstance(selected_dim, (int, np.integer))
            or not 1 <= selected_dim <= x.shape[1]):
        raise ValueError("selected_dim must be an integer between 1 and latent_dim")
    if (train_ids is None) != (val_ids is None):
        raise ValueError("Provide both train_ids and val_ids, or neither")
    train_trajectories = val_trajectories = None
    if train_ids is not None:
        train_trajectories = _trajectory_ids(train_ids, len(x), "train_ids")
        val_trajectories = _trajectory_ids(val_ids, len(vx), "val_ids")
        if set(train_trajectories).intersection(val_trajectories):
            raise ValueError("Training and validation trajectory IDs overlap")

    center, target_center = x.mean(axis=0), y.mean(axis=0)
    scale, target_scale = x.std(axis=0), y.std(axis=0)
    constant_latents = scale == 0
    scale[constant_latents] = 1.0
    if np.any(target_scale <= 0):
        raise ValueError("Training target columns must have nonzero variance")
    x, vx = (x - center) / scale, (vx - center) / scale
    y, vy = (y - target_center) / target_scale, (vy - target_center) / target_scale
    if not all(np.isfinite(a).all() for a in (x, vx, y, vy)):
        raise ValueError("Normalization produced nonfinite values")

    denominator = np.sum(x ** 2, axis=0)
    univariate = np.divide(x.T @ y, denominator[:, None],
                           out=np.zeros((x.shape[1], y.shape[1])),
                           where=denominator[:, None] > 0)
    scores = np.stack([_r2(vy, vx[:, j, None] * univariate[j])
                       for j in range(x.shape[1])])
    ranking_scores = np.maximum(scores.max(axis=1), 0.0)
    order = np.lexsort((np.arange(x.shape[1]), -ranking_scores))
    selected = np.sort(order[:int(selected_dim)])
    full_coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
    selected_coefficients = np.linalg.lstsq(x[:, selected], y, rcond=None)[0]
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "method_version": METHOD_VERSION,
        "ranking_method": RANKING_METHOD,
        "latent_dim": int(x.shape[1]), "target_dim": int(y.shape[1]),
        "selected_dim": int(selected_dim), "selected_count_is_prior": True,
        "train_samples": len(x), "val_samples": len(vx),
        "train_trajectory_ids": train_trajectories,
        "val_trajectory_ids": val_trajectories,
        "split_provenance_checked": train_ids is not None,
        "latent_center": center.tolist(), "latent_scale": scale.tolist(),
        "target_center": target_center.tolist(), "target_scale": target_scale.tolist(),
        "constant_latent_indices": np.flatnonzero(constant_latents).tolist(),
        "univariate_coefficients": univariate.tolist(),
        "validation_r2_per_dimension_target": scores.tolist(),
        "ranking_scores": ranking_scores.tolist(),
        "ranked_indices": order.tolist(),
        "selected_indices": selected.tolist(),
        "full_probe_coefficients": full_coefficients.tolist(),
        "full_probe_validation_r2": _r2(vy, vx @ full_coefficients).tolist(),
        "selected_probe_coefficients": selected_coefficients.tolist(),
        "selected_probe_validation_r2": _r2(
            vy, vx[:, selected] @ selected_coefficients).tolist(),
    }
    validate_probe_artifact(artifact)
    return artifact


def validate_probe_artifact(artifact):
    """Reject incompatible versions, dimensions, nonfinite or inconsistent data."""
    if (not isinstance(artifact, dict) or artifact.get("method_version") != METHOD_VERSION
            or type(artifact.get("schema_version")) is not int
            or artifact.get("schema_version") != SCHEMA_VERSION):
        raise ValueError("Unsupported or missing probe artifact method_version")
    if artifact.get("ranking_method") != RANKING_METHOD:
        raise ValueError("Unsupported probe ranking method")
    for name in ("latent_dim", "target_dim", "selected_dim", "train_samples", "val_samples"):
        value = artifact.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"Invalid {name}")
    d, t, q = (artifact[name] for name in ("latent_dim", "target_dim", "selected_dim"))
    if q > d or min(artifact["train_samples"], artifact["val_samples"]) < 2:
        raise ValueError("Invalid selected dimension or sample counts")
    shapes = {
        "latent_center": (d,), "latent_scale": (d,),
        "target_center": (t,), "target_scale": (t,),
        "univariate_coefficients": (d, t),
        "validation_r2_per_dimension_target": (d, t), "ranking_scores": (d,),
        "full_probe_coefficients": (d, t), "full_probe_validation_r2": (t,),
        "selected_probe_coefficients": (q, t), "selected_probe_validation_r2": (t,),
    }
    arrays = {}
    for name, shape in shapes.items():
        try:
            value = np.asarray(artifact[name], dtype=np.float64)
        except (KeyError, ValueError, TypeError) as error:
            raise ValueError(f"Invalid or missing {name}") from error
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"{name} must have shape {shape} and finite values")
        arrays[name] = value
    if np.any(arrays["latent_scale"] <= 0) or np.any(arrays["target_scale"] <= 0):
        raise ValueError("All normalization scales must be positive")
    selected = artifact.get("selected_indices")
    if (not isinstance(selected, list) or len(selected) != q
            or any(isinstance(j, bool) or not isinstance(j, int) or not 0 <= j < d
                   for j in selected) or len(set(selected)) != q):
        raise ValueError("Invalid selected_indices")
    expected_scores = np.maximum(arrays["validation_r2_per_dimension_target"].max(axis=1), 0)
    expected_order = np.lexsort((np.arange(d), -expected_scores)).tolist()
    ranked = artifact.get("ranked_indices")
    if (not isinstance(ranked, list)
            or any(type(index) is not int for index in ranked)
            or ranked != expected_order
            or not np.array_equal(arrays["ranking_scores"], expected_scores)
            or selected != sorted(expected_order[:q])):
        raise ValueError("Ranking scores or selected indices disagree with the ranking rule")
    constants = artifact.get("constant_latent_indices")
    if (not isinstance(constants, list)
            or any(type(index) is not int or not 0 <= index < d for index in constants)
            or constants != sorted(set(constants))):
        raise ValueError("Invalid constant_latent_indices")
    if constants and (np.any(arrays["latent_scale"][constants] != 1)
                      or np.any(arrays["univariate_coefficients"][constants] != 0)):
        raise ValueError("Constant latents must have unit scale and zero univariate slope")
    if artifact.get("selected_count_is_prior") is not True:
        raise ValueError("Artifact must declare selected_count_is_prior")
    provenance = artifact.get("split_provenance_checked")
    if not isinstance(provenance, bool):
        raise ValueError("Missing split_provenance_checked flag")
    train, val = artifact.get("train_trajectory_ids"), artifact.get("val_trajectory_ids")
    if provenance:
        for name, ids in (("train", train), ("val", val)):
            if (not isinstance(ids, list) or not ids
                    or any(isinstance(i, bool) or not isinstance(i, (int, str)) for i in ids)
                    or len(set(ids)) != len(ids)
                    or len(ids) > artifact[f"{name}_samples"]):
                raise ValueError(f"Invalid {name} trajectory provenance")
        if set(train).intersection(val):
            raise ValueError("Artifact contains overlapping trajectory IDs")
    elif train is not None or val is not None:
        raise ValueError("Unchecked provenance must have null trajectory IDs")
    try:
        json.dumps(artifact, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("Artifact must contain only finite JSON-serializable values") from error
    return artifact


def save_probe_artifact(path, artifact):
    validate_probe_artifact(artifact)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n")


def load_probe_artifact(path):
    return validate_probe_artifact(json.loads(Path(path).read_text()))


def predict_probe(latents, artifact, selected=False):
    """Apply an already fitted probe, returning predictions in physical units."""
    validate_probe_artifact(artifact)
    x = _matrix(latents, "latents")
    if x.shape[1] != artifact["latent_dim"]:
        raise ValueError("Latent dimension does not match the probe artifact")
    x = (x - artifact["latent_center"]) / artifact["latent_scale"]
    name = "selected_probe_coefficients" if selected else "full_probe_coefficients"
    if selected:
        x = x[:, artifact["selected_indices"]]
    predictions = (x @ np.asarray(artifact[name])) * artifact["target_scale"] + artifact["target_center"]
    if not np.isfinite(predictions).all():
        raise ValueError("Probe predictions are nonfinite")
    return predictions


def evaluate_probe(latents, targets, artifact, selected=False):
    """Score held-out data without refitting or modifying the fitted artifact."""
    truth = _matrix(targets, "targets")
    prediction = predict_probe(latents, artifact, selected=selected)
    if truth.shape != prediction.shape:
        raise ValueError("Targets do not match probe predictions")
    residual = truth - prediction
    r2 = _r2(truth, prediction)
    mse = np.mean(residual ** 2, axis=0)
    amse = float(mse.sum())
    if not np.isfinite(mse).all() or not np.isfinite(amse):
        raise ValueError("Probe errors are nonfinite; check input magnitudes")
    return {"r2_per_target": r2.tolist(),
            "mse_per_target": mse.tolist(),
            "amse": amse,
            "samples": len(truth)}
