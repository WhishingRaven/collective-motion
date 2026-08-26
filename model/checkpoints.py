"""Portable learned-interaction weight files and optional full PINN checkpoints.

The lightweight ``.npz`` format is preferred for simulation: it contains only
the learned physical law and non-learned context needed to interpret it.  A
separate ``.pt`` file keeps the trajectory-network state for training analysis
or continuation, but independent RK4 simulation never needs that large state.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
import warnings

import numpy as np
import torch

from configs.base import PatternConfig
from .interaction import PolynomialInteraction


WEIGHT_FORMAT_VERSION = 2
REQUIRED_WEIGHT_KEYS = frozenset(
    {
        "format_version",
        "coefficients",
        "powers",
        "pattern",
        "target_radius",
        "radial_width",
        "reference_speed",
        "relaxation_time",
        "noise_std",
        "training_agent_count",
        "dtype",
        "seed",
        "created_at_utc",
        "run_id",
        "metadata_json",
    }
)


class CheckpointError(ValueError):
    """Raised when selected weight file cannot safely define an interaction."""


@dataclass(frozen=True)
class LearnedInteraction:
    """Validated physical law plus fixed context recovered from a weight file.

    ``coefficients`` and ``powers`` are the only learned values.  Remaining
    fields document fixed physical parameters and training context, which lets
    ``simulation.py`` reproduce the intended model without consulting paper
    figures or module-level defaults.
    """

    coefficients: np.ndarray
    powers: np.ndarray
    pattern: str
    rotation: str | None
    target_radius: float
    radial_width: float
    reference_speed: float
    relaxation_time: float
    noise_std: float
    training_agent_count: int
    dtype: str
    seed: int
    created_at_utc: str
    run_id: str
    metadata: dict[str, Any]


def _scalar_text(value: np.ndarray | str | bytes) -> str:
    """Convert NumPy scalar/string values stored in ``.npz`` files to text."""

    if isinstance(value, np.ndarray):
        value = value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _require_finite_vector(
    value: Any,
    *,
    name: str,
    length: int,
) -> np.ndarray:
    """Validate one learned numeric vector and convert it to float64 NumPy."""

    array = np.asarray(value, dtype=np.float64)
    if array.shape != (length,):
        raise CheckpointError(
            f"weight file field '{name}' must have shape ({length},), got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise CheckpointError(f"weight file field '{name}' contains NaN or infinity")
    return array


def _required_text(mapping: Mapping[str, Any], name: str) -> str:
    """Read nonempty text field or explain how to fix malformed weights."""

    try:
        value = _scalar_text(mapping[name])
    except KeyError as error:
        raise CheckpointError(
            f"weight file is missing required field '{name}'; retrain with current train.py"
        ) from error
    if not value:
        raise CheckpointError(f"weight file field '{name}' cannot be empty")
    return value


def _validated_interaction(
    *,
    coefficients: Any,
    powers: Any,
    pattern: str,
    rotation: str | None,
    target_radius: Any,
    radial_width: Any,
    reference_speed: Any,
    relaxation_time: Any,
    noise_std: Any,
    training_agent_count: Any,
    dtype: str,
    seed: Any,
    created_at_utc: str,
    run_id: str,
    metadata: Mapping[str, Any] | None = None,
) -> LearnedInteraction:
    """Central validation shared by new and legacy loaders."""

    coefficient_array = _require_finite_vector(coefficients, name="coefficients", length=4)
    power_array = _require_finite_vector(powers, name="powers", length=3)
    if pattern not in {"ring", "clumps", "mill"}:
        raise CheckpointError(
            f"weight file has unsupported pattern '{pattern}'; expected ring, clumps, or mill"
        )
    if pattern == "mill":
        if rotation not in {"double", "single"}:
            raise CheckpointError(
                "mill weight files require rotation 'double' or 'single'"
            )
    elif rotation not in {None, ""}:
        raise CheckpointError(
            "only mill weight files may contain a rotation; retrain this non-mill run"
        )
    else:
        rotation = None
    try:
        values = {
            "target_radius": float(target_radius),
            "radial_width": float(radial_width),
            "reference_speed": float(reference_speed),
            "relaxation_time": float(relaxation_time),
            "noise_std": float(noise_std),
        }
        agent_count = int(training_agent_count)
        seed_value = int(seed)
    except (TypeError, ValueError, OverflowError) as error:
        raise CheckpointError(
            "weight file has an invalid numeric context field; retrain with current train.py"
        ) from error
    if not np.isfinite(list(values.values())).all():
        raise CheckpointError("weight file context contains NaN or infinity")
    if values["target_radius"] <= 0.0:
        raise CheckpointError("weight file target_radius must be positive")
    if values["radial_width"] < 0.0:
        raise CheckpointError("weight file radial_width cannot be negative")
    if values["reference_speed"] <= 0.0 or values["relaxation_time"] <= 0.0:
        raise CheckpointError("weight file reference_speed and relaxation_time must be positive")
    if values["noise_std"] < 0.0:
        raise CheckpointError("weight file noise_std cannot be negative")
    if agent_count < 2:
        raise CheckpointError("weight file training_agent_count must be at least two")
    if dtype not in {"float32", "float64"}:
        raise CheckpointError("weight file dtype must be 'float32' or 'float64'")

    return LearnedInteraction(
        coefficients=coefficient_array,
        powers=power_array,
        pattern=pattern,
        rotation=rotation,
        training_agent_count=agent_count,
        dtype=dtype,
        seed=seed_value,
        created_at_utc=created_at_utc,
        run_id=run_id,
        metadata=dict(metadata or {}),
        **values,
    )


def make_learned_interaction(
    interaction: PolynomialInteraction,
    config: PatternConfig,
    *,
    training_agent_count: int,
    dtype: str,
    seed: int,
    run_id: str,
    metadata: Mapping[str, Any],
) -> LearnedInteraction:
    """Detach trained PyTorch parameters and package portable checkpoint data."""

    coefficients, powers = interaction.values()
    return _validated_interaction(
        coefficients=coefficients,
        powers=powers,
        pattern=config.name,
        rotation=getattr(config, "rotation", None),
        target_radius=config.radius,
        radial_width=config.radial_width,
        reference_speed=config.reference_speed,
        relaxation_time=config.relaxation_time,
        noise_std=config.noise_std,
        training_agent_count=training_agent_count,
        dtype=dtype,
        seed=seed,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        run_id=run_id,
        metadata=metadata,
    )


def save_interaction_weights(path: Path, learned: LearnedInteraction) -> None:
    """Write portable ``.npz`` interaction weights used by simulation.

    Stored vectors use float64 NumPy arrays for platform-independent reading;
    this converts representation, not the precision learned by a float32 model.
    ``metadata_json`` stores run settings without pickled Python objects, so
    ``np.load(..., allow_pickle=False)`` remains safe.
    """

    if path.suffix.lower() != ".npz":
        raise CheckpointError("portable interaction weights must use a .npz filename")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        format_version=np.asarray(WEIGHT_FORMAT_VERSION, dtype=np.int64),
        coefficients=learned.coefficients.astype(np.float64),
        powers=learned.powers.astype(np.float64),
        pattern=np.asarray(learned.pattern),
        target_radius=np.asarray(learned.target_radius, dtype=np.float64),
        radial_width=np.asarray(learned.radial_width, dtype=np.float64),
        reference_speed=np.asarray(learned.reference_speed, dtype=np.float64),
        relaxation_time=np.asarray(learned.relaxation_time, dtype=np.float64),
        noise_std=np.asarray(learned.noise_std, dtype=np.float64),
        training_agent_count=np.asarray(learned.training_agent_count, dtype=np.int64),
        dtype=np.asarray(learned.dtype),
        seed=np.asarray(learned.seed, dtype=np.int64),
        created_at_utc=np.asarray(learned.created_at_utc),
        run_id=np.asarray(learned.run_id),
        metadata_json=np.asarray(json.dumps(learned.metadata, sort_keys=True)),
        **(
            {"rotation": np.asarray(learned.rotation)}
            if learned.rotation is not None
            else {}
        ),
    )


def _state_dict_to_cpu(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Copy model tensors off MPS/CUDA before a portable PyTorch save."""

    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def save_training_checkpoint(
    path: Path,
    *,
    trajectory_model: torch.nn.Module,
    interaction: PolynomialInteraction,
    learned: LearnedInteraction,
    history: list[float],
    final_terms: Mapping[str, float],
    converged: bool,
) -> None:
    """Save optional full ``.pt`` checkpoint for inspection or continuation.

    ``simulation.py`` can recover the interaction from this file, but the
    smaller ``.npz`` file is preferable because it avoids PyTorch pickle loading
    and contains only what independent simulation needs.
    """

    if path.suffix.lower() != ".pt":
        raise CheckpointError("full training checkpoint must use a .pt filename")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": WEIGHT_FORMAT_VERSION,
            "trajectory_model_state": _state_dict_to_cpu(trajectory_model),
            "interaction_state": _state_dict_to_cpu(interaction),
            "learned_interaction": {
                "coefficients": learned.coefficients.tolist(),
                "powers": learned.powers.tolist(),
                "pattern": learned.pattern,
                "target_radius": learned.target_radius,
                "radial_width": learned.radial_width,
                "reference_speed": learned.reference_speed,
                "relaxation_time": learned.relaxation_time,
                "noise_std": learned.noise_std,
                "training_agent_count": learned.training_agent_count,
                "dtype": learned.dtype,
                "seed": learned.seed,
                "created_at_utc": learned.created_at_utc,
                "run_id": learned.run_id,
                "metadata": learned.metadata,
                **({"rotation": learned.rotation} if learned.rotation is not None else {}),
            },
            "history": list(history),
            "final_terms": dict(final_terms),
            "converged": bool(converged),
        },
        path,
    )


def _load_npz(path: Path) -> LearnedInteraction:
    """Load and validate current portable ``.npz`` format without pickle."""

    try:
        with np.load(path, allow_pickle=False) as raw:
            missing = sorted(REQUIRED_WEIGHT_KEYS - set(raw.files))
            if missing:
                raise CheckpointError(
                    "weight file is missing required fields "
                    + ", ".join(repr(name) for name in missing)
                    + "; retrain with current train.py"
                )
            version = int(raw["format_version"].item())
            if version not in {1, WEIGHT_FORMAT_VERSION}:
                raise CheckpointError(
                    f"unsupported .npz weight format version {version}; expected 1 or {WEIGHT_FORMAT_VERSION}"
                )
            try:
                metadata = json.loads(_scalar_text(raw["metadata_json"]))
            except json.JSONDecodeError as error:
                raise CheckpointError("weight file metadata_json is not valid JSON") from error
            if not isinstance(metadata, Mapping):
                raise CheckpointError("weight file metadata_json must encode a JSON object")
            pattern = _required_text(raw, "pattern")
            # Version 1 stored the mill default ``double`` for every pattern.
            # Preserve those files but erase the meaningless non-mill value.
            rotation = (
                _required_text(raw, "rotation")
                if pattern == "mill"
                else None
            )
            return _validated_interaction(
                coefficients=raw["coefficients"],
                powers=raw["powers"],
                pattern=pattern,
                rotation=rotation,
                target_radius=raw["target_radius"].item(),
                radial_width=raw["radial_width"].item(),
                reference_speed=raw["reference_speed"].item(),
                relaxation_time=raw["relaxation_time"].item(),
                noise_std=raw["noise_std"].item(),
                training_agent_count=raw["training_agent_count"].item(),
                dtype=_required_text(raw, "dtype"),
                seed=raw["seed"].item(),
                created_at_utc=_required_text(raw, "created_at_utc"),
                run_id=_required_text(raw, "run_id"),
                metadata=metadata,
            )
    except OSError as error:
        raise CheckpointError(f"cannot read .npz weight file '{path}': {error}") from error


def _load_current_pt(path: Path) -> LearnedInteraction:
    """Load a current full PyTorch checkpoint; only use files you trust."""

    try:
        # Old current-project checkpoints may contain the harmless
        # ``TorchVersion`` string subclass in metadata. Allow-list only that
        # known PyTorch value while retaining ``weights_only=True``; arbitrary
        # user classes remain blocked. New checkpoints save this field as str.
        from torch.torch_version import TorchVersion

        with torch.serialization.safe_globals([TorchVersion]):
            payload = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, pickle.UnpicklingError) as error:
        raise CheckpointError(
            f"cannot read .pt checkpoint '{path}'; use a trusted current .pt or portable .npz file: {error}"
        ) from error
    if not isinstance(payload, Mapping):
        raise CheckpointError(".pt checkpoint must contain a dictionary payload")
    learned = payload.get("learned_interaction")
    if not isinstance(learned, Mapping):
        raise CheckpointError(
            ".pt checkpoint is missing learned_interaction; select its paired .npz file or retrain"
        )
    try:
        pattern = str(learned["pattern"])
        return _validated_interaction(
            coefficients=learned["coefficients"],
            powers=learned["powers"],
            pattern=pattern,
            rotation=str(learned["rotation"]) if pattern == "mill" else None,
            target_radius=learned["target_radius"],
            radial_width=learned["radial_width"],
            reference_speed=learned["reference_speed"],
            relaxation_time=learned["relaxation_time"],
            noise_std=learned["noise_std"],
            training_agent_count=learned["training_agent_count"],
            dtype=str(learned["dtype"]),
            seed=learned["seed"],
            created_at_utc=str(learned["created_at_utc"]),
            run_id=str(learned["run_id"]),
            metadata=learned.get("metadata", {}),
        )
    except KeyError as error:
        raise CheckpointError(
            f".pt checkpoint learned_interaction lacks '{error.args[0]}'; select paired .npz file or retrain"
        ) from error


def _load_legacy_json(path: Path) -> LearnedInteraction:
    """Load prior project JSON weights with explicit warning and validation.

    Legacy JSON lacks several non-learned fields.  Fixed values therefore use
    the original project defaults, while absent *learned* coefficients or
    powers are always a hard error.  New training always writes richer ``.npz``.
    """

    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise CheckpointError(f"cannot read legacy JSON weight file '{path}': {error}") from error
    warnings.warn(
        "Loading legacy JSON weights. Re-train to create a self-describing .npz file.",
        UserWarning,
        stacklevel=2,
    )
    try:
        return _validated_interaction(
            coefficients=payload["coefficients"],
            powers=payload["powers"],
            pattern=str(payload["pattern"]),
            rotation=(
                str(payload.get("rotation", "double"))
                if str(payload["pattern"]) == "mill"
                else None
            ),
            target_radius=payload["radius"],
            radial_width=payload.get("radial_width", 0.0),
            reference_speed=payload.get("reference_speed", 2.0),
            relaxation_time=payload.get("relaxation_time", 1.0),
            noise_std=payload.get("noise_std", 1.0),
            training_agent_count=payload.get("agent_count", 40),
            dtype=str(payload.get("dtype", "float32")),
            seed=payload.get("seed", 0),
            created_at_utc=str(payload.get("created_at_utc", "legacy-unknown")),
            run_id=str(payload.get("run_id", path.stem)),
            metadata={"legacy_source": str(path)},
        )
    except KeyError as error:
        raise CheckpointError(
            f"legacy JSON is missing learned field '{error.args[0]}'; no paper value will be substituted"
        ) from error


def load_interaction_weights(path: Path) -> LearnedInteraction:
    """Load selected learned parameters; never fall back to paper coefficients.

    Supported formats are portable ``.npz`` (recommended), current full ``.pt``
    checkpoints, and explicitly selected legacy project ``.json`` files.  An
    absent or malformed learned vector always raises :class:`CheckpointError`.
    """

    if not path.is_file():
        raise CheckpointError(
            f"weight file '{path}' does not exist; run train.py first or pass an existing --weights path"
        )
    suffix = path.suffix.lower()
    if suffix == ".npz":
        return _load_npz(path)
    if suffix == ".pt":
        return _load_current_pt(path)
    if suffix == ".json":
        return _load_legacy_json(path)
    raise CheckpointError(
        f"unsupported weight file '{path}'; use .npz (recommended), .pt, or legacy .json"
    )
