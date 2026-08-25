"""Learnable polynomial distancing interaction used for ring, clumps, mills.

The paper's full model can contain both distancing ``f(r) e_r`` and alignment
``g(r) e_v`` forces.  This repository implements only the distancing part
because its supported targets are ring, clumps, and mill, for which the paper
sets ``g(r) = 0``.  Flocking and its velocity-alignment law are therefore not
implemented here.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn


class PolynomialInteraction(nn.Module):
    """Train the seven parameters of ``f(r)`` in the paper's force law.

    ``f(r) = a1 r**n1 + a2 r**n2 + a3 r**n3 + a4`` has four trainable
    coefficients and three trainable exponents.  ``nn.Parameter`` registers
    these tensors with PyTorch, so an optimiser receives their gradients when
    ``loss.backward()`` runs.

    Args:
        coefficients: Optional initial ``[a1, a2, a3, a4]`` values.  Omit for
            uniform random initialisation in ``[-1, 1]`` during training.
        powers: Optional initial ``[n1, n2, n3]`` values.  Omit for the same
            random initialisation.

    The class does not contain a paper-trained default.  Simulation creates it
    only from an explicitly selected checkpoint.
    """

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
            coefficient_tensor = torch.as_tensor(coefficients, dtype=torch.float32)

        if powers is None:
            power_tensor = torch.empty(3).uniform_(-1.0, 1.0)
        else:
            if len(powers) != 3:
                raise ValueError("powers must contain three values")
            power_tensor = torch.as_tensor(powers, dtype=torch.float32)

        self.coefficients = nn.Parameter(coefficient_tensor)
        self.powers = nn.Parameter(power_tensor)

    def radial_magnitude(self, distance: torch.Tensor) -> torch.Tensor:
        """Evaluate scalar interaction magnitude ``f(r)`` elementwise.

        Args:
            distance: Nonnegative tensor with arbitrary leading dimensions,
                normally pairwise distances with shape ``(Nt, N, N)``.

        Returns:
            Tensor with same shape as ``distance``.  Negative values attract
            agents; positive values repel because the unit vector points from
            sender ``j`` to receiver ``i``.

        ``clamp_min`` only protects numerical evaluation at zero separation,
        especially when a learned exponent is negative.  The diagonal force is
        removed separately, so this guard never creates self-interaction.
        """
        safe_distance = distance.clamp_min(1.0e-6)
        terms = self.coefficients[:3] * torch.pow(
            safe_distance.unsqueeze(-1), self.powers
        )
        return terms.sum(dim=-1) + self.coefficients[3]

    def pairwise_force_and_distance(
        self,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute all reciprocal distances once, then sum force over senders.

        Args:
            positions: Tensor shaped ``(..., N, 2)``.  Leading dimensions are
                batch/collocation dimensions; ``N`` is agent count; final two
                components are ``x`` and ``y`` positions.

        Returns:
            ``(net_force, distance)`` where ``net_force`` has shape
            ``(..., N, 2)`` and ``distance`` has shape ``(..., N, N)``.  Entry
            ``distance[..., i, j]`` is ``|r_i - r_j|``.

        Broadcasting builds ``r_i - r_j`` for every agent pair without Python
        loops.  This is much faster than iterating over the ``N*(N-1)`` pairs
        and also keeps all arithmetic in PyTorch's computational graph.
        """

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
        return pair_force.sum(dim=-2), distance

    def pairwise_forces(self, positions: torch.Tensor) -> torch.Tensor:
        """Return summed pairwise force with shape ``(..., N, 2)``.

        This convenience method is used by callers that do not also need the
        distance matrix.  The PINN loss calls :meth:`pairwise_force_and_distance`
        to avoid recomputing pairwise distances for its distance loss.
        """

        return self.pairwise_force_and_distance(positions)[0]

    def values(self) -> tuple[list[float], list[float]]:
        """Export learned values as ordinary Python numbers for checkpoints.

        ``detach()`` breaks the autograd graph, ``cpu()`` transfers a possible
        CUDA/MPS tensor to host memory, and ``tolist()`` makes JSON-friendly
        values.  Exporting is outside optimisation, so none of these operations
        can affect training gradients.
        """
        return (
            self.coefficients.detach().cpu().tolist(),
            self.powers.detach().cpu().tolist(),
        )


def radial_magnitude_numpy(
    distance: np.ndarray,
    coefficients: Sequence[float],
    powers: Sequence[float],
) -> np.ndarray:
    """NumPy evaluation of ``f(r)`` for post-training integration.

    Numerical simulation is deliberately independent from PyTorch/autograd.
    It receives learned numbers from a checkpoint and uses NumPy's vectorised
    arrays, which makes the physical law easy to reproduce without a PINN.
    """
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
    """Return force on each agent for ``positions`` with shape ``(N, 2)``.

    This is mathematically equivalent to :meth:`PolynomialInteraction.pairwise_forces`
    but uses NumPy arrays for independent RK4 integration.  Reciprocity makes
    the pairwise forces sum to zero before self-propulsion and noise are added.
    """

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
