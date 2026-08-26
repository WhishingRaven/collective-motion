"""Fixed double- and single-mill targets from supplemental Tables S1/S3."""

from .base import LossWeights, MillPatternConfig


DOUBLE_CONFIG = MillPatternConfig(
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
)

SINGLE_CONFIG = MillPatternConfig(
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
)

CONFIG = DOUBLE_CONFIG
