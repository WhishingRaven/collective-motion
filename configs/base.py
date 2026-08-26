"""Non-learned target definitions for the three supported behaviours.

This package deliberately contains *no trained interaction coefficients*.
``train.py`` creates those learned values and writes them to a selected weight
file; ``simulation.py`` reads that file explicitly.  Keeping target settings
separate from learned parameters prevents a simulation from silently using a
paper value when a training result is missing.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import sqrt
from typing import Literal


@dataclass(frozen=True)
class LossWeights:
    """Relative weights for the ground-truth terms in supplemental Table S1.

    The ODE residual always has implicit weight one.  A zero here means that a
    term is calculated for diagnostics but does not affect optimisation for
    this target behaviour.
    """

    initial_speed: float = 1.0
    center: float = 0.0
    radius: float = 0.0
    radial_spread: float = 0.0
    pair_distance: float = 0.0
    absolute_angular: float = 0.0
    signed_angular: float = 0.0


@dataclass(frozen=True)
class PatternConfig:
    """Fixed physical and target values for one collective-motion objective.

    Args:
        name: Canonical pattern label stored in checkpoints.
        radius: Target mean distance from swarm centre of mass, in model length units.
        radial_width: Width ``epsilon`` of the clump radial interval. It is zero for a ring and is not a mill loss target.
        weights: Ground-truth loss weights from Table S1.
        noise_std: Standard deviation of acceleration noise used only by the independent numerical simulator, in model acceleration units.
        reference_speed: Self-propelled speed ``v0`` in Equation 1.
        relaxation_time: Speed-relaxation time ``tau0`` in Equation 1.

    Learned polynomial coefficients and exponents are intentionally absent.
    """

    name: str
    radius: float
    radial_width: float
    weights: LossWeights
    noise_std: float = 1.0
    reference_speed: float = 2.0
    relaxation_time: float = 1.0

    @property
    def target_radial_rms(self) -> float:
        """Return Table S3 clump target ``epsilon / sqrt(12)``.

        A uniform radial distribution spanning ``radial_width`` has this RMS
        deviation from its target mean radius.  The PINN uses it only when the
        clump radial-spread weight is nonzero.
        """

        return self.radial_width / sqrt(12.0)

    @property
    def target_pair_distance(self) -> float:
        """Return Table S3's approximate mean-pair-distance target.

        The paper reports 2.9, 5.8, and 8.7 for radii 2, 4, and 6,
        respectively.  Those values scale as ``1.45 * radius``.
        """

        return 1.45 * self.radius

    def with_targets(
        self,
        *,
        radius: float | None = None,
        radial_width: float | None = None,
    ) -> "PatternConfig":
        """Return immutable config with user-requested geometric targets.

        ``dataclasses.replace`` avoids mutating a module-level config shared by
        later runs in same Python process.
        """
        selected_radius = self.radius if radius is None else radius
        selected_width = self.radial_width if radial_width is None else radial_width
        if selected_radius <= 0.0:
            raise ValueError("target radius must be positive")
        if selected_width < 0.0:
            raise ValueError("radial width cannot be negative")
        return replace(
            self,
            radius=selected_radius,
            radial_width=selected_width,
        )


@dataclass(frozen=True)
class MillPatternConfig(PatternConfig):
    """Pattern configuration with the mill-only rotation choice.

    Ring and clump configurations use :class:`PatternConfig` directly and do
    not expose a meaningless ``rotation`` attribute.  A double mill compares
    absolute angular momentum, while a single mill compares signed angular
    momentum.
    """

    rotation: Literal["double", "single"] = "double"
