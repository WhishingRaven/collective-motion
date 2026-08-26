"""Pattern-target lookup used by both training and checkpoint validation."""

from .base import LossWeights, MillPatternConfig, PatternConfig
from .clumps import CONFIG as CLUMPS
from .mill import DOUBLE_CONFIG as MILL_DOUBLE
from .mill import SINGLE_CONFIG as MILL_SINGLE
from .ring import CONFIG as RING


def get_config(name: str, *, rotation: str | None = None) -> PatternConfig:
    """Return immutable targets for a supported pattern.

    ``clump`` is accepted as a human-friendly alias for the paper's
    ``clumps`` label.  This lookup contains only fixed targets and physical
    settings; it never returns learned interaction parameters.
    """
    normalized = name.lower().strip()
    if normalized == "ring":
        if rotation is not None:
            raise ValueError("--rotation only applies to mill")
        return RING
    if normalized in {"clump", "clumps"}:
        if rotation is not None:
            raise ValueError("--rotation only applies to mill")
        return CLUMPS
    if normalized == "mill":
        if rotation in {None, "double"}:
            return MILL_DOUBLE
        if rotation == "single":
            return MILL_SINGLE
        raise ValueError("mill rotation must be 'single' or 'double'")
    raise ValueError("pattern must be ring, clump(s), or mill")


__all__ = [
    "CLUMPS",
    "MILL_DOUBLE",
    "MILL_SINGLE",
    "RING",
    "LossWeights",
    "MillPatternConfig",
    "PatternConfig",
    "get_config",
]
