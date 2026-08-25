"""Learnable polynomial distancing interaction from the paper."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn


class PolynomialInteraction(nn.Module):
    """f(r) = a1*r**n1 + a2*r**n2 + a3*r**n3 + a4."""

    def __init__(
        self,
        coefficients: Sequence[float] | None = None,
        powers: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        if coefficients is None:
            coefficient_tensor = torch.empty(4).uniform_(-1.0, 1.0)
        else:
            if len(coefficients) != 4:
                raise ValueError("coefficients must contain four values")
            coefficient_tensor = torch.tensor(coefficients, dtype=torch.float32)

        if powers is None:
            power_tensor = torch.empty(3).uniform_(-1.0, 1.0)
        else:
            if len(powers) != 3:
                raise ValueError("powers must contain three values")
            power_tensor = torch.tensor(powers, dtype=torch.float32)

        self.coefficients = nn.Parameter(coefficient_tensor)
        self.powers = nn.Parameter(power_tensor)

    def radial_magnitude(self, distance: torch.Tensor) -> torch.Tensor:
        safe_distance = distance.clamp_min(1.0e-6)
        terms = self.coefficients[:3] * torch.pow(
            safe_distance.unsqueeze(-1), self.powers
        )
        return terms.sum(dim=-1) + self.coefficients[3]

    def pairwise_forces(self, positions: torch.Tensor) -> torch.Tensor:
        """Return force summed over senders for [..., agent, xy] positions."""

        if positions.ndim < 2 or positions.shape[-1] != 2:
            raise ValueError("positions must have shape [..., agents, 2]")
        agent_count = positions.shape[-2]
        delta = positions.unsqueeze(-2) - positions.unsqueeze(-3)
        distance = torch.linalg.vector_norm(delta, dim=-1)
        diagonal = torch.eye(
            agent_count, dtype=torch.bool, device=positions.device
        )
        safe_distance = torch.where(diagonal, torch.ones_like(distance), distance)
        unit = delta / safe_distance.clamp_min(1.0e-6).unsqueeze(-1)
        pair_force = unit * self.radial_magnitude(safe_distance).unsqueeze(-1)
        pair_force = pair_force.masked_fill(diagonal.unsqueeze(-1), 0.0)
        return pair_force.sum(dim=-2)

    def values(self) -> tuple[list[float], list[float]]:
        return (
            self.coefficients.detach().cpu().tolist(),
            self.powers.detach().cpu().tolist(),
        )


def radial_magnitude_numpy(
    distance: np.ndarray,
    coefficients: Sequence[float],
    powers: Sequence[float],
) -> np.ndarray:
    safe_distance = np.maximum(distance, 1.0e-6)
    coefficients_array = np.asarray(coefficients, dtype=np.float64)
    powers_array = np.asarray(powers, dtype=np.float64)
    terms = coefficients_array[:3] * np.power(
        safe_distance[..., np.newaxis], powers_array
    )
    return terms.sum(axis=-1) + coefficients_array[3]


def pairwise_forces_numpy(
    positions: np.ndarray,
    coefficients: Sequence[float],
    powers: Sequence[float],
) -> np.ndarray:
    """NumPy equivalent used by the RK4 simulator."""

    positions = np.asarray(positions, dtype=np.float64)
    delta = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
    distance = np.linalg.norm(delta, axis=-1)
    diagonal = np.eye(len(positions), dtype=bool)
    safe_distance = np.where(diagonal, 1.0, np.maximum(distance, 1.0e-6))
    unit = delta / safe_distance[..., np.newaxis]
    force = unit * radial_magnitude_numpy(
        safe_distance, coefficients, powers
    )[..., np.newaxis]
    force[diagonal] = 0.0
    return force.sum(axis=1)
