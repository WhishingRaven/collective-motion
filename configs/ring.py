"""Ring target from Figure 3 and supplemental Tables S1/S3."""

from .base import LossWeights, PatternConfig


CONFIG = PatternConfig(
    name="ring",
    radius=4.0,
    radial_width=0.0,
    rotation="double",
    weights=LossWeights(radius=5.0, absolute_angular=5.0),
    # R=4 interaction used by the authors for the constrained simulations.
    reference_coefficients=(-6.333e-2, 9.598e-1, -7.925e-1, -1.123e-1),
    reference_powers=(-1.599e-1, 5.292e-2, 9.206e-2),
)
