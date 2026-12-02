"""Split-safe supervised coordinate selection.

The default fits one affine, univariate least-squares probe per latent/target
pair on training data. A coordinate's score is its largest positive validation
R² across targets. The optional greedy forward ranking instead adds the coordinate
whose multivariate training probe has the highest mean validation R² over targets.
Ties use the original coordinate index (within 1e-12 for forward selection).
``selected_dim`` is an explicit prior, not a dimension discovered by this routine.
All centering, scaling, and multivariate probes are fitted on training data only.
``ranked_indices`` preserves importance order; ``selected_indices`` is sorted
by coordinate index to match a model's boolean-mask selection order.
"""

import json
import hashlib
from pathlib import Path

import numpy as np


METHOD_VERSION = "linear_probing_v1"
SCHEMA_VERSION = 1
RANKING_METHOD = "train_univariate_ols_max_positive_validation_r2_index_ties_v1"
GREEDY_RANKING_METHOD = "train_forward_ols_mean_validation_r2_index_ties_v1"
_GREEDY_TIE_ATOL = 1e-12
_GREEDY_SCORE_SEMANTICS = "selected_prefix_mean_validation_r2"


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


def _best_forward_candidate(scores):
    means = scores.mean(axis=1)
    # Candidates are in index order. Numerical ties should not change ordering
    # merely because equivalent least-squares systems round differently.
    return int(np.flatnonzero(means >= means.max() - _GREEDY_TIE_ATOL)[0])


def _greedy_forward_ranking(x, y, vx, vy):
    """Fit all candidate prefixes on train and score their validation predictions.

    Orthogonal compression preserves the least-squares problem and residual norms
    without repeatedly scanning every trajectory row for each candidate subset.
    No validation values enter the training coefficient solves.
    """
    train_q, train_r = np.linalg.qr(x, mode="reduced")
    train_y = train_q.T @ y
    del train_q
    validation_r = np.linalg.qr(np.column_stack((vx, vy)), mode="r")
    validation_x, validation_y = validation_r[:, :x.shape[1]], validation_r[:, x.shape[1]:]
    variance = np.sum((vy - vy.mean(axis=0)) ** 2, axis=0)
    order, steps = [], []
    remaining = list(range(x.shape[1]))
    ranking_scores = np.empty(x.shape[1])
    while remaining:
        scores = []
        # Match np.linalg.lstsq(..., rcond=None) on the original training design,
        # whose row count can be much larger than this orthogonal compression.
        rcond = np.finfo(x.dtype).eps * max(len(x), len(order) + 1)
        for candidate in remaining:
            columns = order + [candidate]
            coefficients = np.linalg.lstsq(train_r[:, columns], train_y, rcond=rcond)[0]
            residual = validation_y - validation_x[:, columns] @ coefficients
            scores.append(1.0 - np.sum(residual ** 2, axis=0) / variance)
        scores = np.asarray(scores)
        if not np.isfinite(scores).all():
            raise ValueError("Probe scores are nonfinite; check input magnitudes")
        best = _best_forward_candidate(scores)
        chosen = remaining[best]
        steps.append({"candidate_indices": remaining.copy(),
                      "validation_r2_per_candidate_target": scores.tolist(),
                      "selected_index": chosen})
        ranking_scores[chosen] = scores[best].mean()
        order.append(chosen)
        remaining.remove(chosen)
    return np.asarray(order), ranking_scores, steps


def fit_probe_ranking(train_latents, train_targets, val_latents, val_targets,
                      selected_dim, train_ids=None, val_ids=None,
                      ranking_method=RANKING_METHOD):
    """Fit train-only probes and select coordinates using validation scores.

    Arrays are [samples, features]; physical targets must be frame-aligned by the
    caller.  IDs, when supplied, are per-row trajectory IDs or [trajectory, time]
    pairs.  Both splits' IDs are required together and must be disjoint.  No test
    input is accepted.  Returns a JSON-safe artifact containing numeric lists.
    Constant latent columns receive unit scale and zero univariate slope;
    constant target columns are rejected because their R² is undefined.

    ``ranking_method='max_positive'`` (also ``'univariate'``) preserves the default
    univariate ranking. ``'greedy_forward'`` ranks all coordinates by recursively
    maximizing mean multivariate validation R², without clipping negative scores.
    Either method's canonical artifact name is also accepted. For greedy ranking,
    ``ranking_scores[j]`` is the selected prefix's mean validation R² when column
    j was added, not a separately sortable importance score; ``ranked_indices``
    records the forward order and ``forward_selection_steps`` audits each choice.
    """
    methods = {RANKING_METHOD: RANKING_METHOD, "max_positive": RANKING_METHOD,
               "univariate": RANKING_METHOD,
               GREEDY_RANKING_METHOD: GREEDY_RANKING_METHOD,
               "greedy_forward": GREEDY_RANKING_METHOD}
    if not isinstance(ranking_method, str) or ranking_method not in methods:
        raise ValueError("Unknown ranking_method; use max_positive or greedy_forward")
    ranking_method = methods[ranking_method]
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
    forward_steps = None
    if ranking_method == GREEDY_RANKING_METHOD:
        order, ranking_scores, forward_steps = _greedy_forward_ranking(x, y, vx, vy)
    selected = np.sort(order[:int(selected_dim)])
    full_coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
    selected_coefficients = np.linalg.lstsq(x[:, selected], y, rcond=None)[0]
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "method_version": METHOD_VERSION,
        "ranking_method": ranking_method,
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
    if forward_steps is not None:
        artifact.update(forward_selection_steps=forward_steps,
                        ranking_score_semantics=_GREEDY_SCORE_SEMANTICS,
                        ranking_tie_atol=_GREEDY_TIE_ATOL)
    validate_probe_artifact(artifact)
    return artifact


def validate_probe_artifact(artifact):
    """Reject incompatible versions, dimensions, nonfinite or inconsistent data."""
    if (not isinstance(artifact, dict) or artifact.get("method_version") != METHOD_VERSION
            or type(artifact.get("schema_version")) is not int
            or artifact.get("schema_version") != SCHEMA_VERSION):
        raise ValueError("Unsupported or missing probe artifact method_version")
    if artifact.get("ranking_method") not in (RANKING_METHOD, GREEDY_RANKING_METHOD):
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
    if artifact["ranking_method"] == RANKING_METHOD:
        expected_scores = np.maximum(arrays["validation_r2_per_dimension_target"].max(axis=1), 0)
        expected_order = np.lexsort((np.arange(d), -expected_scores)).tolist()
    else:
        expected_order, expected_scores = _validate_forward_steps(artifact, arrays, d, t, q)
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


def _validate_forward_steps(artifact, arrays, d, t, q):
    if (artifact.get("ranking_score_semantics") != _GREEDY_SCORE_SEMANTICS
            or artifact.get("ranking_tie_atol") != _GREEDY_TIE_ATOL):
        raise ValueError("Invalid forward ranking score semantics or tie tolerance")
    steps = artifact.get("forward_selection_steps")
    if not isinstance(steps, list) or len(steps) != d:
        raise ValueError("Forward selection requires one recorded step per latent coordinate")
    remaining, order, ranking_scores = list(range(d)), [], np.empty(d)
    for step_index, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError("Invalid forward selection step")
        candidates = step.get("candidate_indices")
        if (not isinstance(candidates, list)
                or any(type(index) is not int for index in candidates)
                or candidates != remaining):
            raise ValueError("Forward candidate indices must list every remaining coordinate")
        try:
            scores = np.asarray(step["validation_r2_per_candidate_target"], dtype=np.float64)
        except (KeyError, ValueError, TypeError) as error:
            raise ValueError("Invalid forward candidate validation scores") from error
        if scores.shape != (len(remaining), t) or not np.isfinite(scores).all():
            raise ValueError("Invalid forward candidate validation score shape or values")
        best = _best_forward_candidate(scores)
        chosen = remaining[best]
        if type(step.get("selected_index")) is not int or step["selected_index"] != chosen:
            raise ValueError("Forward selection must maximize mean validation R²")
        # These independent summaries use the original, uncompressed matrices.
        checks = []
        if step_index == 0:
            checks.append((scores, arrays["validation_r2_per_dimension_target"]))
        if step_index == q - 1:
            checks.append((scores[best], arrays["selected_probe_validation_r2"]))
        if step_index == d - 1:
            checks.append((scores[best], arrays["full_probe_validation_r2"]))
        if any(not np.allclose(a, b, rtol=1e-8, atol=1e-10) for a, b in checks):
            raise ValueError("Forward candidate scores disagree with fitted probe summaries")
        order.append(chosen)
        ranking_scores[chosen] = scores[best].mean()
        remaining.remove(chosen)
    return order, ranking_scores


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


ACTIVE_READOUT_METHOD = "train_affine_active_state_v1"


def active_state_statistics(states):
    """Describe state scale and energy without fitting a new normalization."""
    x = _matrix(states, "states")
    mean = x.mean(axis=0)
    covariance = (x - mean).T @ (x - mean) / len(x)
    energy = np.square(x).sum(axis=1)
    return {"samples": len(x), "mean": mean.tolist(), "std": x.std(axis=0).tolist(),
            "covariance": covariance.tolist(),
            "covariance_eigenvalues": np.maximum(np.linalg.eigvalsh(covariance), 0).tolist(),
            "mean_squared_norm": float(energy.mean()),
            "squared_norm_quantiles": {str(q): float(np.quantile(energy, q)) for q in (0, 0.1, 0.5, 0.9, 1)},
            "units": "initial_train_standardized_selected_coordinates"}


def validate_active_readout(artifact):
    """Validate a calibration artifact, independently of a model or runner."""
    if not isinstance(artifact, dict) or artifact.get("method_version") != ACTIVE_READOUT_METHOD or artifact.get("schema_version") != 1:
        raise ValueError("Unsupported active-state readout artifact")
    q, t = artifact.get("state_dim"), artifact.get("target_dim")
    if any(type(value) is not int or value < 1 for value in (q, t)):
        raise ValueError("Readout dimensions must be positive integers")
    indices = artifact.get("selected_indices")
    if (not isinstance(indices, list) or len(indices) != q
            or any(type(i) is not int or i < 0 for i in indices) or indices != sorted(set(indices))):
        raise ValueError("Readout selected indices must be sorted unique coordinates")
    for key, shape in (("coefficients", (q, t)), ("intercept", (t,)), ("target_scale", (t,))):
        try:
            value = np.asarray(artifact[key], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid readout {key}") from error
        if value.shape != shape or not np.isfinite(value).all() or (key == "target_scale" and np.any(value <= 0)):
            raise ValueError(f"Invalid readout {key}")
    train, val = artifact.get("train_trajectory_ids"), artifact.get("val_trajectory_ids")
    if (not isinstance(train, list) or not train or not isinstance(val, list) or not val
            or any(type(value) not in (str, int) for value in train + val)
            or len(set(train)) != len(train) or len(set(val)) != len(val) or set(train).intersection(val)):
        raise ValueError("Readout requires disjoint train/validation trajectory IDs")
    if artifact.get("state_normalization") != "already_active_no_refit" or not artifact.get("selection_fixed"):
        raise ValueError("Readout cannot change selected coordinates or state normalization")
    if not isinstance(artifact.get("source"), dict):
        raise ValueError("Readout source must be a metadata mapping")
    try:
        json.dumps(artifact, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("Readout artifact must contain finite JSON values") from error
    return artifact


def predict_active_readout(states, artifact):
    """Apply the training affine map directly to already-active coordinates."""
    validate_active_readout(artifact)
    x = _matrix(states, "states")
    if x.shape[1] != artifact["state_dim"]:
        raise ValueError("Active state dimension differs from readout")
    predicted = x @ np.asarray(artifact["coefficients"]) + np.asarray(artifact["intercept"])
    if not np.isfinite(predicted).all():
        raise ValueError("Readout predictions are nonfinite")
    return predicted


def evaluate_active_readout(states, targets, artifact):
    """Evaluate held-out states without refitting the affine map or statistics."""
    truth = _matrix(targets, "targets")
    prediction = predict_active_readout(states, artifact)
    if truth.shape != prediction.shape:
        raise ValueError("Targets do not match readout predictions")
    mse = np.square(truth - prediction).mean(axis=0)
    return {"r2_per_target": _r2(truth, prediction).tolist(), "mse_per_target": mse.tolist(),
            "train_standardized_mse_per_target": (mse / np.square(artifact["target_scale"])).tolist(),
            "amse": float(mse.sum()), "samples": len(truth)}


def fit_affine_map(train_states, train_targets):
    """Fit affine OLS with training-only centering for numerical conditioning.

    Centering is internal to the solve; the returned coefficients and intercept
    apply directly to the original state coordinates. It does not alter the
    model's normalization, selected coordinates, or the least-squares objective.
    """
    x = _matrix(train_states, "train_states")
    y = _matrix(train_targets, "train_targets")
    if len(x) != len(y):
        raise ValueError("Affine readout states and targets must have aligned rows")
    center, target_center = x.mean(axis=0), y.mean(axis=0)
    design = np.column_stack((x - center, np.ones(len(x))))
    fitted, _, rank, singular = np.linalg.lstsq(design, y - target_center, rcond=None)
    coefficients = fitted[:-1]
    intercept = target_center + fitted[-1] - center @ coefficients
    condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else None
    if condition is not None and not np.isfinite(condition):
        condition = None
    return {"coefficients": coefficients.tolist(), "intercept": intercept.tolist(),
            "fit_solver": "train_centered_affine_ols_v1", "fit_state_center": center.tolist(),
            "fit_target_center": target_center.tolist(),
            "design_coordinates": "train_centered_active_states_with_intercept",
            "design_rank": int(rank), "design_columns": design.shape[1],
            "design_singular_values": singular.tolist(), "design_condition_number": condition,
            "design_rank_deficient": bool(rank < design.shape[1])}


def fit_active_readout(train_states, train_targets, val_states, val_targets, *,
                       train_ids, val_ids, selected_indices, source=None,
                       initial_train_states=None, initial_train_statistics=None):
    """Fit an affine readout on current training states, with fixed selection.

    States are already standardized using the model's original training
    mean/scale. This function never renormalizes states or ranks coordinates.
    Validation labels only score the fitted map. No test input is accepted.
    """
    x, y = _matrix(train_states, "train_states"), _matrix(train_targets, "train_targets")
    vx, vy = _matrix(val_states, "val_states"), _matrix(val_targets, "val_targets")
    if len(x) != len(y) or len(vx) != len(vy) or x.shape[1] != vx.shape[1] or y.shape[1] != vy.shape[1]:
        raise ValueError("Readout state/target shapes must match within and across splits")
    if min(len(x), len(vx)) < 2:
        raise ValueError("Readout fitting requires at least two rows per split")
    train_trajectories = _trajectory_ids(train_ids, len(x), "train_ids")
    val_trajectories = _trajectory_ids(val_ids, len(vx), "val_ids")
    if set(train_trajectories).intersection(val_trajectories):
        raise ValueError("Readout train/validation trajectory IDs overlap")
    target_scale = y.std(axis=0)
    if np.any(target_scale <= 0):
        raise ValueError("Readout training targets must vary")
    fitted = fit_affine_map(x, y)
    coefficients = np.asarray(fitted["coefficients"])
    statistics = active_state_statistics(x)
    if initial_train_states is not None:
        if initial_train_statistics is not None:
            raise ValueError("Supply initial states or initial statistics, not both")
        initial_train_statistics = active_state_statistics(initial_train_states)
    if initial_train_statistics is not None:
        initial_std = np.asarray(initial_train_statistics["std"], dtype=np.float64)
        initial_eigenvalues = np.asarray(initial_train_statistics["covariance_eigenvalues"], dtype=np.float64)
        if initial_std.shape != (x.shape[1],) or initial_eigenvalues.shape != initial_std.shape:
            raise ValueError("Initial statistics differ from active state dimensionality")
        statistics["variance_over_initial_per_coordinate"] = (
            np.square(statistics["std"]) / np.maximum(np.square(initial_std), 1e-12)).tolist()
        statistics["covariance_eigenvalues_over_initial"] = (
            np.asarray(statistics["covariance_eigenvalues"]) / np.maximum(initial_eigenvalues, 1e-12)).tolist()
        statistics["variance_ratio_denominator_floor"] = 1e-12
    artifact = {"schema_version": 1, "method_version": ACTIVE_READOUT_METHOD,
        "state_dim": x.shape[1], "target_dim": y.shape[1], "selected_indices": list(selected_indices),
        "state_normalization": "already_active_no_refit", "selection_fixed": True,
        **fitted,
        "target_scale": target_scale.tolist(), "train_samples": len(x), "val_samples": len(vx),
        "train_trajectory_ids": train_trajectories, "val_trajectory_ids": val_trajectories,
        "train_ids_sha256": hashlib.sha256(json.dumps(np.asarray(train_ids).tolist()).encode()).hexdigest(),
        "val_ids_sha256": hashlib.sha256(json.dumps(np.asarray(val_ids).tolist()).encode()).hexdigest(),
        "source": source or {},
        "coefficient_norm_per_target": np.linalg.norm(coefficients, axis=0).tolist(),
        "target_standardized_coefficient_norm_per_target": np.linalg.norm(coefficients / target_scale, axis=0).tolist(),
        "initial_train_state_statistics": initial_train_statistics, "current_train_state_statistics": statistics}
    artifact["train_encoded"] = evaluate_active_readout(x, y, artifact)
    artifact["validation_encoded"] = evaluate_active_readout(vx, vy, artifact)
    return validate_active_readout(artifact)


def save_active_readout(path, artifact):
    validate_active_readout(artifact)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n")


def load_active_readout(path):
    return validate_active_readout(json.loads(Path(path).read_text()))
