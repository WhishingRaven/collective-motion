"""Clumps target from Figure 3 and supplemental Tables S1/S3."""

from .base import LossWeights, PatternConfig


CONFIG = PatternConfig(
    name="clumps",
    radius=4.0,
    radial_width=2.0,
    rotation="double",
    weights=LossWeights(
        center=1.0,
        radius=1.0,
        radial_spread=5.0,
        absolute_angular=5.0,
    ),
    # R=4 interaction used by the authors for the constrained simulations.
    reference_coefficients=(-1.076e-1, -4.643e-5, 8.328e-1, -6.884e-1),
    reference_powers=(2.932e-1, -4.218e-2, -4.846e-4),
)
