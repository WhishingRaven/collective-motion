"""Equation 1 dynamics and fixed-step fourth-order integration."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np
import torch

from .interaction import pairwise_forces_numpy


def self_propulsion_torch(
    velocity: torch.Tensor,
    reference_speed: float,
    relaxation_time: float,
) -> torch.Tensor:
    speed = torch.linalg.vector_norm(velocity, dim=-1, keepdim=True).clamp_min(1.0e-6)
    return velocity * (reference_speed / speed - 1.0) / relaxation_time


def self_propulsion_numpy(
    velocity: np.ndarray,
    reference_speed: float,
    relaxation_time: float,
) -> np.ndarray:
    speed = np.maximum(np.linalg.norm(velocity, axis=-1, keepdims=True), 1.0e-6)
    return velocity * (reference_speed / speed - 1.0) / relaxation_time


@dataclass(frozen=True)
class Trajectory:
    times: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray


def initialize_agents(
    agent_count: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if agent_count < 2:
        raise ValueError("agent_count must be at least two")
    positions = rng.uniform(-1.0, 1.0, size=(agent_count, 2))
    velocities = rng.uniform(-1.0, 1.0, size=(agent_count, 2))
    return positions, velocities


def simulate_rk4(
    *,
    coefficients: Sequence[float],
    powers: Sequence[float],
    agent_count: int = 40,
    duration: float = 200.0,
    dt: float = 0.01,
    sample_every: int = 10,
    reference_speed: float = 2.0,
    relaxation_time: float = 1.0,
    noise_std: float = 1.0,
    seed: int = 101,
    initial_positions: np.ndarray | None = None,
    initial_velocities: np.ndarray | None = None,
) -> Trajectory:
    """Integrate Eq. 1; one Gaussian acceleration sample is held per RK4 step."""

    if duration <= 0.0 or dt <= 0.0:
        raise ValueError("duration and dt must be positive")
    if sample_every < 1:
        raise ValueError("sample_every must be at least one")
    step_count = int(round(duration / dt))
    if not np.isclose(step_count * dt, duration, rtol=0.0, atol=1.0e-10):
        raise ValueError("duration must be an integer multiple of dt")

    rng = np.random.default_rng(seed)
    if initial_positions is None or initial_velocities is None:
        positions, velocities = initialize_agents(agent_count, rng)
    else:
        positions = np.asarray(initial_positions, dtype=np.float64).copy()
        velocities = np.asarray(initial_velocities, dtype=np.float64).copy()
        expected_shape = (agent_count, 2)
        if positions.shape != expected_shape or velocities.shape != expected_shape:
            raise ValueError(f"initial arrays must have shape {expected_shape}")

    def acceleration(pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
        return self_propulsion_numpy(
            vel, reference_speed, relaxation_time
        ) + pairwise_forces_numpy(pos, coefficients, powers)

    sampled_times = [0.0]
    sampled_positions = [positions.copy()]
    sampled_velocities = [velocities.copy()]

    for step in range(1, step_count + 1):
        noise = rng.normal(0.0, noise_std, size=velocities.shape)

        k1_position = velocities
        k1_velocity = acceleration(positions, velocities) + noise

        p2 = positions + 0.5 * dt * k1_position
        v2 = velocities + 0.5 * dt * k1_velocity
        k2_position = v2
        k2_velocity = acceleration(p2, v2) + noise

        p3 = positions + 0.5 * dt * k2_position
        v3 = velocities + 0.5 * dt * k2_velocity
        k3_position = v3
        k3_velocity = acceleration(p3, v3) + noise

        p4 = positions + dt * k3_position
        v4 = velocities + dt * k3_velocity
        k4_position = v4
        k4_velocity = acceleration(p4, v4) + noise

        positions = positions + dt * (
            k1_position + 2.0 * k2_position + 2.0 * k3_position + k4_position
        ) / 6.0
        velocities = velocities + dt * (
            k1_velocity + 2.0 * k2_velocity + 2.0 * k3_velocity + k4_velocity
        ) / 6.0

        if not np.isfinite(positions).all() or not np.isfinite(velocities).all():
            raise FloatingPointError(f"simulation became non-finite at step {step}")

        if step % sample_every == 0 or step == step_count:
            sampled_times.append(step * dt)
            sampled_positions.append(positions.copy())
            sampled_velocities.append(velocities.copy())

    return Trajectory(
        times=np.asarray(sampled_times),
        positions=np.asarray(sampled_positions),
        velocities=np.asarray(sampled_velocities),
    )


def collective_metrics(
    trajectory: Trajectory,
    *,
    target_radius: float | None = None,
) -> dict[str, np.ndarray]:
    positions = trajectory.positions
    velocities = trajectory.velocities
    centered = positions - positions.mean(axis=1, keepdims=True)
    radius = np.linalg.norm(centered, axis=-1)
    speed = np.linalg.norm(velocities, axis=-1)
    cross = centered[..., 0] * velocities[..., 1] - centered[..., 1] * velocities[..., 0]
    angular_denominator = np.maximum((radius * speed).sum(axis=1), 1.0e-12)
    velocity_sum = velocities.sum(axis=1)
    speed_sum = np.maximum(speed.sum(axis=1), 1.0e-12)

    pair_distance = []
    upper = np.triu_indices(positions.shape[1], k=1)
    for frame in positions:
        delta = frame[:, np.newaxis, :] - frame[np.newaxis, :, :]
        pair_distance.append(np.linalg.norm(delta, axis=-1)[upper].mean())

    metrics = {
        "mean_radius": radius.mean(axis=1),
        "radial_std": radius.std(axis=1),
        "mean_pair_distance": np.asarray(pair_distance),
        "mean_speed": speed.mean(axis=1),
        "polarization": np.linalg.norm(velocity_sum, axis=1) / speed_sum,
        "signed_angular_momentum": cross.sum(axis=1) / angular_denominator,
        "absolute_angular_momentum": np.abs(cross).sum(axis=1) / angular_denominator,
    }
    if target_radius is not None:
        metrics["radial_rms_about_target"] = np.sqrt(
            np.mean(np.square(radius - target_radius), axis=1)
        )
    return metrics
