"""Stable, human-readable names for training and simulation artifacts.

Artifact stems encode the model choices that materially distinguish a run:
pattern, mill mode where applicable, agent count, target radius, and clump
width. Random seeds and timestamps stay in checkpoint metadata, keeping file
names short while preventing different physical setups from sharing a default
name.
"""

from __future__ import annotations

import math


def _number_token(value: float) -> str:
    """Format a finite model value compactly and safely for a filename.

    Integral values deliberately omit ``.0``: a default radius of ``4.0`` is
    written as ``r4``. Nonintegral values retain enough significant digits to
    distinguish normal experiment settings, for example ``r4.5``.
    """

    value = float(value)
    if not math.isfinite(value):
        raise ValueError("artifact-name values must be finite")
    if value.is_integer():
        return str(int(value))
    return format(value, ".12g").replace("+", "")


def default_artifact_stem(
    *,
    pattern: str,
    rotation: str | None,
    agent_count: int,
    radius: float,
    radial_width: float,
) -> str:
    """Return the shared default stem for weights and simulation artifacts.

    Examples:

    - ``ring_n40_r4``
    - ``mill_single_n40_r4``
    - ``clump_n40_r4_e2``

    ``rotation`` is valid only for ``mill``. A clump's ``e`` token is its
    radial interval ``epsilon``; it is omitted for rings and mills because it
    is not one of their defining geometry controls.
    """

    if agent_count < 2:
        raise ValueError("artifact-name agent_count must be at least two")
    if pattern == "mill":
        if rotation not in {"single", "double"}:
            raise ValueError("mill artifact names require single or double rotation")
        label = f"mill_{rotation}"
    elif pattern == "ring":
        if rotation is not None:
            raise ValueError("ring artifact names cannot contain a rotation")
        label = "ring"
    elif pattern == "clumps":
        if rotation is not None:
            raise ValueError("clump artifact names cannot contain a rotation")
        label = "clump"
    else:
        raise ValueError("artifact-name pattern must be ring, clumps, or mill")

    tokens = [label, f"n{agent_count}", f"r{_number_token(radius)}"]
    if pattern == "clumps":
        tokens.append(f"e{_number_token(radial_width)}")
    return "_".join(tokens)
