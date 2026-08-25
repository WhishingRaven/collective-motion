"""Focused checks for the interaction, dynamics, and PINN loss."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from configs import RING, get_config
from model import PolynomialInteraction, TrajectoryPINN, compute_pattern_loss, simulate_rk4
from model.interaction import pairwise_forces_numpy


class ConfigurationTests(unittest.TestCase):
    def test_alias_and_mill_modes(self) -> None:
        self.assertEqual(get_config("clump").name, "clumps")
        self.assertEqual(get_config("mill", rotation="single").rotation, "single")
        self.assertEqual(get_config("mill", rotation="double").rotation, "double")


class InteractionTests(unittest.TestCase):
    def test_reciprocal_force_conserves_total_momentum(self) -> None:
        positions = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
        force = pairwise_forces_numpy(
            positions, RING.reference_coefficients, RING.reference_powers
        )
        np.testing.assert_allclose(force.sum(axis=0), np.zeros(2), atol=1.0e-12)

    def test_torch_and_numpy_force_match(self) -> None:
        positions = np.array([[-1.0, 0.2], [1.0, 0.0], [0.1, 2.0]])
        expected = pairwise_forces_numpy(
            positions, RING.reference_coefficients, RING.reference_powers
        )
        interaction = PolynomialInteraction(
            RING.reference_coefficients, RING.reference_powers
        )
        actual = interaction.pairwise_forces(
            torch.tensor(positions, dtype=torch.float32)
        ).detach().numpy()
        np.testing.assert_allclose(actual, expected, rtol=1.0e-5, atol=1.0e-6)


class DynamicsTests(unittest.TestCase):
    def test_short_simulation_is_finite_and_reproducible(self) -> None:
        keyword = dict(
            coefficients=RING.reference_coefficients,
            powers=RING.reference_powers,
            agent_count=5,
            duration=0.05,
            dt=0.01,
            sample_every=1,
            noise_std=1.0,
            seed=3,
        )
        first = simulate_rk4(**keyword)
        second = simulate_rk4(**keyword)
        self.assertTrue(np.isfinite(first.positions).all())
        np.testing.assert_array_equal(first.positions, second.positions)


class LossTests(unittest.TestCase):
    def test_loss_is_differentiable(self) -> None:
        torch.manual_seed(2)
        time = torch.linspace(0.0, 0.2, 3).reshape(-1, 1).requires_grad_(True)
        model = TrajectoryPINN(3, duration=0.2, output_scale=RING.radius)
        interaction = PolynomialInteraction()
        output = compute_pattern_loss(model, interaction, time, RING)
        self.assertTrue(torch.isfinite(output.total))
        output.total.backward()
        self.assertIsNotNone(interaction.coefficients.grad)
        self.assertTrue(torch.isfinite(interaction.coefficients.grad).all())


if __name__ == "__main__":
    unittest.main()
