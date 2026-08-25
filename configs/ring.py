"""Fixed ring targets from Figure 3 and supplemental Tables S1/S3."""

from .base import LossWeights, PatternConfig


CONFIG = PatternConfig(
    name="ring",
    radius=4.0,
    radial_width=0.0,
    rotation="double",
    weights=LossWeights(radius=5.0, absolute_angular=5.0),
)
