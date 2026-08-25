"""Trajectory network used by the physics-informed training."""

from __future__ import annotations

import torch
from torch import nn


class TrajectoryPINN(nn.Module):
    """Four fully connected layers; first three use tanh."""

    def __init__(
        self,
        agent_count: int,
        duration: float,
        output_scale: float,
        hidden_width: int = 32,
    ) -> None:
        super().__init__()
        if agent_count < 2:
            raise ValueError("agent_count must be at least two")
        if duration <= 0.0 or output_scale <= 0.0:
            raise ValueError("duration and output_scale must be positive")
        self.agent_count = agent_count
        self.duration = duration
        self.output_scale = output_scale
        self.layers = nn.ModuleList(
            [
                nn.Linear(1, hidden_width),
                nn.Linear(hidden_width, hidden_width),
                nn.Linear(hidden_width, hidden_width),
                nn.Linear(hidden_width, 2 * agent_count),
            ]
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        tanh_gain = nn.init.calculate_gain("tanh")
        for layer in self.layers[:-1]:
            nn.init.xavier_uniform_(layer.weight, gain=tanh_gain)
            nn.init.constant_(layer.bias, 0.1)
        nn.init.xavier_uniform_(self.layers[-1].weight, gain=1.0)
        nn.init.constant_(self.layers[-1].bias, 0.1)

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        normalized_time = 2.0 * time / self.duration - 1.0
        hidden = normalized_time
        for layer in self.layers[:-1]:
            hidden = torch.tanh(layer(hidden))
        flat_positions = self.output_scale * self.layers[-1](hidden)
        return flat_positions.reshape(-1, self.agent_count, 2)


def trajectory_derivatives(
    positions: torch.Tensor,
    time: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """First and second time derivatives, retaining parameter gradients."""

    flat_positions = positions.reshape(positions.shape[0], -1)
    velocity_columns = []
    for column in flat_positions.unbind(dim=1):
        derivative = torch.autograd.grad(
            column,
            time,
            grad_outputs=torch.ones_like(column),
            create_graph=True,
            retain_graph=True,
        )[0]
        velocity_columns.append(derivative[:, 0])
    flat_velocity = torch.stack(velocity_columns, dim=1)

    acceleration_columns = []
    for column in flat_velocity.unbind(dim=1):
        derivative = torch.autograd.grad(
            column,
            time,
            grad_outputs=torch.ones_like(column),
            create_graph=True,
            retain_graph=True,
        )[0]
        acceleration_columns.append(derivative[:, 0])
    flat_acceleration = torch.stack(acceleration_columns, dim=1)

    shape = positions.shape
    return flat_velocity.reshape(shape), flat_acceleration.reshape(shape)
