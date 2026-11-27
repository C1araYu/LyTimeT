"""Strict, versioned checkpoints for the standalone paper reconstruction.

Legacy checkpoints are deliberately rejected.  No partial key or shape matching
is used.  JSON metadata describes architecture and selection; only tensors and
primitive containers are allowed in optional training state, permitting safe
``torch.load(weights_only=True)`` rather than unrestricted pickle loading.
"""

import json
import math
import os
from pathlib import Path
import tempfile

import torch

from .model import LyTimeT


CHECKPOINT_FORMAT_VERSION = 1
METHOD_VERSION = "paper_reconstruction_v1"
MODEL_NAME = "LyTimeT"


def _json_copy(value, name):
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain only finite JSON-compatible values") from error


def _safe_training_state(value, name="training_state"):
    if isinstance(value, torch.Tensor):
        if value.is_floating_point() or value.is_complex():
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"{name} contains nonfinite tensor values")
        return value.detach().cpu().clone()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} contains a nonfinite scalar")
        return value
    if isinstance(value, (list, tuple)):
        return type(value)(_safe_training_state(item, name) for item in value)
    if isinstance(value, dict):
        if any(isinstance(key, bool) or not isinstance(key, (str, int)) for key in value):
            raise ValueError(f"{name} mapping keys must be strings or integers")
        return {key: _safe_training_state(item, name) for key, item in value.items()}
    raise ValueError(f"{name} contains unsupported {type(value).__name__}; convert NumPy values to lists/scalars")


def _selection(model):
    return {"enabled": bool(model.selection_enabled),
            "indices": model.selected_indices.detach().cpu().tolist(),
            "center": model.center.detach().cpu().tolist(),
            "scale": model.scale.detach().cpu().tolist(),
            "freeze_encoder": bool(model.encoder_frozen)}


def _validate_selection(selection, config, phase, state_dict):
    if not isinstance(selection, dict):
        raise ValueError("Checkpoint is missing selection metadata")
    d = config.get("latent_dim")
    if isinstance(d, bool) or not isinstance(d, int) or d < 1:
        raise ValueError("Invalid latent_dim in checkpoint config")
    enabled, frozen = selection.get("enabled"), selection.get("freeze_encoder")
    if not isinstance(enabled, bool) or not isinstance(frozen, bool):
        raise ValueError("Selection enabled/freeze_encoder flags must be booleans")
    if phase != (2 if enabled else 1):
        raise ValueError("Checkpoint phase disagrees with selection metadata")
    indices = selection.get("indices")
    if (not isinstance(indices, list) or not indices
            or any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < d for i in indices)
            or len(set(indices)) != len(indices) or indices != sorted(indices)):
        raise ValueError("Checkpoint selection indices must be unique, sorted, and in range")
    try:
        center = torch.tensor(selection["center"], dtype=torch.float64)
        scale = torch.tensor(selection["scale"], dtype=torch.float64)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid checkpoint selection statistics") from error
    if (center.shape != (d,) or scale.shape != (d,)
            or not bool(torch.isfinite(center).all() and torch.isfinite(scale).all()
                        and (scale > 0).all())):
        raise ValueError("Selection center/scale must be finite full-dimensional vectors with positive scale")
    if not enabled and (indices != list(range(d)) or frozen
                        or bool((center != 0).any()) or bool((scale != 1).any())):
        raise ValueError("Phase-one checkpoint must use the unselected, unfrozen coordinate system")
    expected = {"selected_mask": torch.tensor([i in indices for i in range(d)]),
                "center": center, "scale": scale,
                "selection_enabled": torch.tensor(enabled),
                "encoder_frozen": torch.tensor(frozen)}
    for name, value in expected.items():
        stored = state_dict.get(name)
        if (not isinstance(stored, torch.Tensor) or stored.shape != value.shape
                or not torch.equal(stored.detach().cpu(), value.to(dtype=stored.dtype))):
            raise ValueError(f"Checkpoint selection metadata disagrees with buffer {name}")


def save_checkpoint(path, model, *, phase=None, extra_metadata=None, training_state=None):
    """Atomically save model/config/selection and optional exact-resume state.

    ``extra_metadata`` must be JSON-compatible. ``training_state`` may also
    contain tensors and tuples (e.g. optimizer and RNG state); NumPy arrays must
    first be converted to lists.  The phase defaults to ``model.phase``.
    """
    if not isinstance(model, LyTimeT):
        raise ValueError("save_checkpoint requires a LyTimeT model")
    if phase is None:
        phase = model.phase
    if type(phase) is not int or phase not in (1, 2) or phase != model.phase:
        raise ValueError("Checkpoint phase must match model.phase")
    if extra_metadata is not None and not isinstance(extra_metadata, dict):
        raise ValueError("extra_metadata must be a dictionary")
    config = _json_copy(model.config, "model config")
    state = _safe_training_state(dict(model.state_dict()), "state_dict")
    selection = _selection(model)
    _validate_selection(selection, config, phase, state)
    payload = {"checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
               "method_version": METHOD_VERSION, "model_name": MODEL_NAME,
               "phase": int(phase), "config": config, "selection": selection,
               "state_dict": state,
               "extra_metadata": _json_copy(extra_metadata or {}, "extra_metadata"),
               "training_state": _safe_training_state(training_state)}
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent,
                                         prefix=destination.name + ".", suffix=".tmp",
                                         delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(payload, stream)
        os.replace(temporary, destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def load_checkpoint(path, model=None, *, map_location="cpu", expected_phase=None,
                    return_metadata=False):
    """Load only this format, with exact architecture, keys, shapes, and dtypes.

    A model is instantiated from saved config when omitted; a supplied model's
    config must match exactly. Selection and encoder-freezing state are restored.
    ``map_location`` controls checkpoint tensor deserialization; new models start
    on CPU and callers can move them afterwards. Return ``(model, metadata)``
    when requested; metadata includes ``training_state`` and ``extra_metadata``.
    """
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if (not isinstance(payload, dict)
            or payload.get("method_version") != METHOD_VERSION
            or type(payload.get("checkpoint_format_version")) is not int
            or payload.get("checkpoint_format_version") != CHECKPOINT_FORMAT_VERSION
            or payload.get("model_name") != MODEL_NAME):
        raise ValueError("Unsupported or legacy checkpoint: expected versioned LyTimeT format")
    phase = payload.get("phase")
    if isinstance(phase, bool) or not isinstance(phase, int) or phase not in (1, 2):
        raise ValueError("Invalid checkpoint phase")
    if expected_phase is not None:
        if type(expected_phase) is not int or expected_phase not in (1, 2):
            raise ValueError("expected_phase must be 1 or 2")
        if phase != expected_phase:
            raise ValueError(f"Checkpoint phase {phase} does not match expected phase {expected_phase}")
    config = _json_copy(payload.get("config"), "checkpoint config")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint is missing model config")
    state = payload.get("state_dict")
    if not isinstance(state, dict) or not state or not all(
            isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state.items()):
        raise ValueError("Checkpoint state_dict must map names to tensors")
    if any((value.is_floating_point() or value.is_complex()) and not bool(torch.isfinite(value).all())
           for value in state.values()):
        raise ValueError("Checkpoint contains nonfinite model weights")
    selection = payload.get("selection")
    _validate_selection(selection, config, phase, state)
    extra = _json_copy(payload.get("extra_metadata", {}), "extra_metadata")
    if not isinstance(extra, dict):
        raise ValueError("extra_metadata must be a dictionary")
    training = _safe_training_state(payload.get("training_state"))
    if model is None:
        try:
            model = LyTimeT(**config)
        except (TypeError, ValueError, RuntimeError) as error:
            raise ValueError("Checkpoint config cannot construct its architecture") from error
    elif not isinstance(model, LyTimeT) or _json_copy(model.config, "model config") != config:
        raise ValueError("Checkpoint architecture/config does not match the supplied model")
    if model.config != config:
        raise ValueError("Checkpoint config is incomplete or inconsistent with its architecture")
    expected = model.state_dict()
    if set(state) != set(expected):
        missing, unexpected = sorted(set(expected) - set(state)), sorted(set(state) - set(expected))
        raise ValueError(f"Checkpoint state keys mismatch: missing={missing}, unexpected={unexpected}")
    incompatible = [name for name in expected if state[name].shape != expected[name].shape
                    or state[name].dtype != expected[name].dtype]
    if incompatible:
        raise ValueError(f"Checkpoint tensor shape/dtype mismatch: {incompatible}")
    if selection["enabled"]:
        model.configure_selection(selection["indices"], selection["center"], selection["scale"],
                                  freeze_encoder=selection["freeze_encoder"])
    model.load_state_dict(state, strict=True)
    metadata = {key: value for key, value in payload.items() if key != "state_dict"}
    metadata["extra_metadata"], metadata["training_state"] = extra, training
    return (model, metadata) if return_metadata else model
