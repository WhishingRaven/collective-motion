"""Fixed clump targets from Figure 3 and supplemental Tables S1/S3."""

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
)
