"""Physics-informed and target-pattern losses from Equations 2/3."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from configs.base import PatternConfig

from .dynamics import self_propulsion_torch
from .interaction import PolynomialInteraction
from .network import TrajectoryPINN, trajectory_derivatives


@dataclass(frozen=True)
class LossOutput:
    total: torch.Tensor
    terms: dict[str, torch.Tensor]

    def scalar_terms(self) -> dict[str, float]:
        return {name: value.detach().cpu().item() for name, value in self.terms.items()}


def _mse_to_scalar(values: torch.Tensor, target: float) -> torch.Tensor:
    return torch.mean(torch.square(values - target))


def compute_pattern_loss(
    model: TrajectoryPINN,
    interaction: PolynomialInteraction,
    time: torch.Tensor,
    config: PatternConfig,
) -> LossOutput:
    positions = model(time)
    velocity, acceleration = trajectory_derivatives(positions, time)
    force = interaction.pairwise_forces(positions)
    propulsion = self_propulsion_torch(
        velocity, config.reference_speed, config.relaxation_time
    )

    residual = acceleration - propulsion - force
    ode_loss = torch.mean(torch.sum(torch.square(residual), dim=-1))

    frame_count, agent_count, _ = positions.shape
    collocation_count = min(11, frame_count)
    collocation = torch.linspace(
        0, frame_count - 1, collocation_count, device=positions.device
    ).round().to(torch.long).unique()

    center = positions.mean(dim=1, keepdim=True)
    centered = positions - center
    radius = torch.linalg.vector_norm(centered, dim=-1)
    speed = torch.linalg.vector_norm(velocity, dim=-1)
    cross = centered[..., 0] * velocity[..., 1] - centered[..., 1] * velocity[..., 0]
    angular_scale = max(config.radius * config.reference_speed, 1.0e-6)
    signed_angular = cross.mean(dim=1) / angular_scale
    absolute_angular = torch.abs(cross).mean(dim=1) / angular_scale

    delta = positions.unsqueeze(-2) - positions.unsqueeze(-3)
    distance = torch.linalg.vector_norm(delta, dim=-1)
    off_diagonal = ~torch.eye(
        agent_count, dtype=torch.bool, device=positions.device
    )
    pair_distance = distance[:, off_diagonal]

    radial_rms = torch.sqrt(
        torch.mean(torch.square(radius - config.radius), dim=1).clamp_min(1.0e-12)
    )

    terms = {
        "ode": ode_loss,
        "initial_speed": _mse_to_scalar(speed[0], config.reference_speed),
        "center": torch.mean(torch.square(center[collocation])),
        "radius": _mse_to_scalar(radius[collocation].mean(dim=1), config.radius),
        "radial_spread": _mse_to_scalar(
            radial_rms[collocation], config.target_radial_rms
        ),
        "pair_distance": _mse_to_scalar(
            pair_distance[collocation], config.target_pair_distance
        ),
        "absolute_angular": _mse_to_scalar(
            absolute_angular[collocation], 1.0
        ),
        "signed_angular": _mse_to_scalar(signed_angular[collocation], 1.0),
    }

    weights = config.weights
    total = terms["ode"]
    total = total + weights.initial_speed * terms["initial_speed"]
    total = total + weights.center * terms["center"]
    total = total + weights.radius * terms["radius"]
    total = total + weights.radial_spread * terms["radial_spread"]
    total = total + weights.pair_distance * terms["pair_distance"]
    total = total + weights.absolute_angular * terms["absolute_angular"]
    total = total + weights.signed_angular * terms["signed_angular"]
    terms["total"] = total
    return LossOutput(total=total, terms=terms)
