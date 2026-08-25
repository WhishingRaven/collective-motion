"""Configuration objects for the collective-motion targets."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import sqrt


@dataclass(frozen=True)
class LossWeights:
    """Weights from supplemental Table S1."""

    initial_speed: float = 1.0
    center: float = 0.0
    radius: float = 0.0
    radial_spread: float = 0.0
    pair_distance: float = 0.0
    absolute_angular: float = 0.0
    signed_angular: float = 0.0


@dataclass(frozen=True)
class PatternConfig:
    """Targets and a released reference interaction for one pattern."""

    name: str
    radius: float
    radial_width: float
    rotation: str
    weights: LossWeights
    reference_coefficients: tuple[float, float, float, float]
    reference_powers: tuple[float, float, float]
    noise_std: float = 1.0
    reference_speed: float = 2.0
    relaxation_time: float = 1.0

    @property
    def target_radial_rms(self) -> float:
        """RMS radius deviation for a uniform interval of radial_width."""

        return self.radial_width / sqrt(12.0)

    @property
    def target_pair_distance(self) -> float:
        """Monte Carlo target reported in Table S3 (2.9, 5.8, 8.7)."""

        return 1.45 * self.radius

    def with_targets(
        self,
        *,
        radius: float | None = None,
        radial_width: float | None = None,
    ) -> "PatternConfig":
        return replace(
            self,
            radius=self.radius if radius is None else radius,
            radial_width=self.radial_width if radial_width is None else radial_width,
        )
