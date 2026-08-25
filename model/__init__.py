"""Collective-motion model package."""

from .dynamics import Trajectory, collective_metrics, simulate_rk4
from .interaction import PolynomialInteraction
from .loss import LossOutput, compute_pattern_loss
from .network import TrajectoryPINN

__all__ = [
    "LossOutput",
    "PolynomialInteraction",
    "Trajectory",
    "TrajectoryPINN",
    "collective_metrics",
    "compute_pattern_loss",
    "simulate_rk4",
]
