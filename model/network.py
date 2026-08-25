"""Neural trajectory parameterisation used only while training the PINN."""

from __future__ import annotations

import torch
from torch import nn


class TrajectoryPINN(nn.Module):
    """Map time to positions for every agent using paper's four-layer network.

    The network is *not* a controller used after training.  It is an auxiliary
    differentiable representation ``(x_i(t), y_i(t)) = NN(t | theta)`` that
    lets autograd provide velocity and acceleration during PINN optimisation.
    The physical result eventually saved for simulation is the separate
    :class:`model.interaction.PolynomialInteraction`.

    Args:
        agent_count: ``N`` agents represented by every output row.
        duration: Training interval ``T``.  Input time is normalised to
            ``[-1, 1]`` before the layers.
        output_scale: Position scale, normally target radius.  Scaling final
            layer prevents initial coordinates from being orders of magnitude
            away from desired geometry.
        hidden_width: Number of neurons in each hidden layer; paper uses 32.
    """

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
        """Apply Xavier weights and 0.1 biases used by released notebooks.

        Xavier initialisation keeps signal variance reasonable through the
        three ``tanh`` layers.  This matters for PINNs because time derivatives
        of saturated activations become very small and hinder optimisation.
        """
        tanh_gain = nn.init.calculate_gain("tanh")
        for layer in self.layers[:-1]:
            nn.init.xavier_uniform_(layer.weight, gain=tanh_gain)
            nn.init.constant_(layer.bias, 0.1)
        nn.init.xavier_uniform_(self.layers[-1].weight, gain=1.0)
        nn.init.constant_(self.layers[-1].bias, 0.1)

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """Predict positions with shape ``(Nt, N, 2)`` from time ``(Nt, 1)``.

        ``nn.Module.__call__`` invokes this method and records each tensor
        operation in an autograd computational graph because model parameters
        and ``time`` require gradients.  ``reshape`` only changes interpretation
        of output dimensions: each output row becomes ``N`` ``(x, y)`` pairs.
        """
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
    """Return velocity and acceleration with same ``(Nt, N, 2)`` shape.

    ``torch.autograd.grad`` differentiates one scalar output component with
    respect to every entry of the ``time`` tensor.  Agent trajectories are
    independent across time rows, so summing a component through
    ``grad_outputs=torch.ones_like(column)`` yields its derivative at each
    collocation time.  Repeating this for all ``2*N`` components preserves the
    exact per-agent derivatives needed by Equation 2.

    ``create_graph=True`` is essential: it keeps the first derivative inside a
    new computational graph so a second derivative, and then gradients of the
    loss with respect to network weights, remain possible.  ``retain_graph`` is
    required because the loop takes multiple derivatives of shared forward
    activations.  The explicit loop is intentional: benchmarked alternatives
    using batched vector-Jacobian products used more memory and were slower for
    this small scalar-input PINN on CPU.
    """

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
