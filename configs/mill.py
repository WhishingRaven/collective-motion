"""Double- and single-mill targets from supplemental Tables S1/S3."""

from .base import LossWeights, PatternConfig


DOUBLE_CONFIG = PatternConfig(
    name="mill",
    radius=4.0,
    radial_width=8.0,
    rotation="double",
    weights=LossWeights(
        center=1.0,
        radius=1.0,
        pair_distance=5.0,
        absolute_angular=5.0,
    ),
    # R=4 double-mill interaction used by the authors in Figure 6.
    reference_coefficients=(6.008e-2, 1.793e-1, -2.711e-1, 2.714e-1),
    reference_powers=(6.875e-3, 3.824e-2, 4.264e-1),
)

SINGLE_CONFIG = PatternConfig(
    name="mill",
    radius=4.0,
    radial_width=8.0,
    rotation="single",
    weights=LossWeights(
        center=1.0,
        radius=1.0,
        pair_distance=5.0,
        signed_angular=5.0,
    ),
    # R=4 single-mill interaction used by the authors in Figures 5/6.
    reference_coefficients=(-5.406e-1, 8.589e-1, 5.433e-1, 5.192e-1),
    reference_powers=(7.426e-1, 3.296e-2, -3.231e-2),
)

CONFIG = DOUBLE_CONFIG
