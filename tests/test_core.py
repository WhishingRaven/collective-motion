"""Regression checks for learned weights, physics, reproducibility, and CLI output.

The numeric vectors below are deliberately small synthetic test values, not
paper or released trained parameters.  This protects the rule that only a
user-selected checkpoint supplies learned interaction parameters to a run.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from configs import RING, get_config
from model import PolynomialInteraction, TrajectoryPINN, compute_pattern_loss, simulate_rk4
from model.checkpoints import (
    CheckpointError,
    load_interaction_weights,
    make_learned_interaction,
    save_interaction_weights,
    save_training_checkpoint,
)
from model.dynamics import initialize_agents
from model.interaction import pairwise_forces_numpy
from model.artifacts import default_artifact_stem
from model.visualization import (
    CLOCKWISE_COLOR,
    COUNTERCLOCKWISE_COLOR,
    interaction_curve,
    rotation_colors,
)


TEST_COEFFICIENTS = (0.0125, -0.003, 0.0004, 0.0)
TEST_POWERS = (1.0, 2.0, 3.0)
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def write_test_weights(directory: Path) -> Path:
    """Write one self-describing learned checkpoint for CLI integration tests."""

    interaction = PolynomialInteraction(TEST_COEFFICIENTS, TEST_POWERS)
    learned = make_learned_interaction(
        interaction,
        RING,
        training_agent_count=5,
        dtype="float32",
        seed=17,
        run_id="test_run",
        metadata={"purpose": "unit-test"},
    )
    path = directory / "test_run.npz"
    save_interaction_weights(path, learned)
    return path


class ConfigurationTests(unittest.TestCase):
    """Fixed pattern aliases and targets do not contain learned force values."""

    def test_alias_and_mill_modes(self) -> None:
        self.assertEqual(get_config("clump").name, "clumps")
        self.assertFalse(hasattr(RING, "rotation"))
        self.assertFalse(hasattr(get_config("clumps"), "rotation"))
        self.assertEqual(get_config("mill", rotation="single").rotation, "single")
        self.assertEqual(get_config("mill", rotation="double").rotation, "double")
        with self.assertRaisesRegex(ValueError, "only applies to mill"):
            get_config("ring", rotation="double")
        self.assertFalse(hasattr(RING, "reference_coefficients"))
        self.assertFalse(hasattr(RING, "reference_powers"))


class ArtifactNameTests(unittest.TestCase):
    """Default artifact names expose relevant physical/model controls."""

    def test_default_stems_include_pattern_mode_agents_and_geometry(self) -> None:
        self.assertEqual(
            default_artifact_stem(
                pattern="ring", rotation=None, agent_count=40, radius=4.0, radial_width=0.0
            ),
            "ring_n40_r4",
        )
        self.assertEqual(
            default_artifact_stem(
                pattern="mill", rotation="single", agent_count=40, radius=4.0, radial_width=8.0
            ),
            "mill_single_n40_r4",
        )
        self.assertEqual(
            default_artifact_stem(
                pattern="clumps", rotation=None, agent_count=40, radius=4.0, radial_width=2.0
            ),
            "clump_n40_r4_e2",
        )


class InteractionTests(unittest.TestCase):
    """Vectorized NumPy and PyTorch interaction implementations agree."""

    def test_reciprocal_force_conserves_total_momentum(self) -> None:
        positions = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
        force = pairwise_forces_numpy(positions, TEST_COEFFICIENTS, TEST_POWERS)
        np.testing.assert_allclose(force.sum(axis=0), np.zeros(2), atol=1.0e-12)

    def test_torch_and_numpy_force_match(self) -> None:
        positions = np.array([[-1.0, 0.2], [1.0, 0.0], [0.1, 2.0]])
        expected = pairwise_forces_numpy(positions, TEST_COEFFICIENTS, TEST_POWERS)
        interaction = PolynomialInteraction(TEST_COEFFICIENTS, TEST_POWERS)
        actual = interaction.pairwise_forces(
            torch.tensor(positions, dtype=torch.float32)
        ).detach().numpy()
        np.testing.assert_allclose(actual, expected, rtol=1.0e-5, atol=1.0e-6)


class DynamicsTests(unittest.TestCase):
    """Independent NumPy integration has deterministic seeded behavior."""

    def test_initialization_is_seed_reproducible(self) -> None:
        first = initialize_agents(5, np.random.default_rng(3))
        second = initialize_agents(5, np.random.default_rng(3))
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])

    def test_short_simulation_is_finite_and_reproducible(self) -> None:
        keyword = dict(
            coefficients=TEST_COEFFICIENTS,
            powers=TEST_POWERS,
            agent_count=5,
            duration=0.05,
            dt=0.01,
            sample_every=1,
            noise_std=0.2,
            seed=3,
        )
        first = simulate_rk4(**keyword)
        second = simulate_rk4(**keyword)
        self.assertTrue(np.isfinite(first.positions).all())
        np.testing.assert_array_equal(first.positions, second.positions)
        np.testing.assert_array_equal(first.velocities, second.velocities)


class VisualizationTests(unittest.TestCase):
    """Animation and summary use the same signed-rotation color convention."""

    def test_rotation_colors_distinguish_clockwise_and_counterclockwise(self) -> None:
        positions = np.array([[1.0, 0.0], [0.0, 1.0]])
        velocities = np.array([[0.0, 1.0], [1.0, 0.0]])
        colors = rotation_colors(positions, velocities)
        np.testing.assert_array_equal(
            colors,
            np.array([COUNTERCLOCKWISE_COLOR, CLOCKWISE_COLOR]),
        )

    def test_interaction_curve_samples_checkpoint_force_law(self) -> None:
        distance, force = interaction_curve(
            coefficients=np.asarray(TEST_COEFFICIENTS),
            powers=np.asarray(TEST_POWERS),
            maximum_distance=5.0,
        )
        self.assertEqual(distance.shape, (400,))
        self.assertEqual(force.shape, (400,))
        self.assertGreater(distance[0], 0.0)
        self.assertTrue(np.isfinite(force).all())


class LossTests(unittest.TestCase):
    """PINN loss remains differentiable through learned interaction tensors."""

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


class CheckpointTests(unittest.TestCase):
    """Portable checkpoint data is round-trippable and rejects missing fields."""

    def test_npz_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = write_test_weights(Path(temporary))
            loaded = load_interaction_weights(path)
        np.testing.assert_allclose(loaded.coefficients, TEST_COEFFICIENTS)
        np.testing.assert_allclose(loaded.powers, TEST_POWERS)
        self.assertEqual(loaded.pattern, "ring")
        self.assertEqual(loaded.metadata["purpose"], "unit-test")

    def test_missing_fields_never_get_paper_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "incomplete.npz"
            np.savez(path, format_version=np.asarray(1, dtype=np.int64))
            with self.assertRaisesRegex(CheckpointError, "missing required fields"):
                load_interaction_weights(path)

    def test_full_checkpoint_recovers_the_same_interaction(self) -> None:
        """The optional analysis checkpoint stays usable by strict loader."""

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            interaction = PolynomialInteraction(TEST_COEFFICIENTS, TEST_POWERS)
            learned = make_learned_interaction(
                interaction,
                RING,
                training_agent_count=5,
                dtype="float32",
                seed=17,
                run_id="full_test",
                metadata={"purpose": "unit-test", "torch_version": str(torch.__version__)},
            )
            path = directory / "full_test.pt"
            save_training_checkpoint(
                path,
                trajectory_model=TrajectoryPINN(5, duration=0.2, output_scale=RING.radius),
                interaction=interaction,
                learned=learned,
                history=[1.0],
                final_terms={"total": 1.0},
                converged=False,
            )
            loaded = load_interaction_weights(path)
        np.testing.assert_allclose(loaded.coefficients, TEST_COEFFICIENTS)
        self.assertEqual(loaded.run_id, "full_test")


class CommandLineTests(unittest.TestCase):
    """Strict simulation CLI needs weights and writes independently generated output."""

    def test_weights_argument_is_required(self) -> None:
        result = subprocess.run(
            [sys.executable, "simulation.py"],
            cwd=REPOSITORY_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("--weights", result.stderr)

    def test_simulator_source_has_no_reference_force_fallback(self) -> None:
        """Guard the scientific contract against a future hidden fallback."""

        source = (REPOSITORY_ROOT / "simulation.py").read_text()
        self.assertIn("required=True", source)
        self.assertIn("load_interaction_weights", source)
        self.assertNotIn("reference_coefficients", source)
        self.assertNotIn("reference_powers", source)

    def test_cli_writes_summary_data_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_directory = Path(temporary) / "output"
            weights = write_test_weights(Path(temporary))
            result = subprocess.run(
                [
                    sys.executable,
                    "simulation.py",
                    "--weights",
                    str(weights),
                    "--duration",
                    "0.02",
                    "--dt",
                    "0.01",
                    "--sample-every",
                    "1",
                    "--noise",
                    "0",
                    "--no-animation",
                    "--output-dir",
                    str(output_directory),
                ],
                cwd=REPOSITORY_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            pattern_directory = output_directory / "ring"
            self.assertTrue((pattern_directory / "ring_n5_r4_summary.png").is_file())
            self.assertTrue((pattern_directory / "ring_n5_r4_trajectory.npz").is_file())
            metrics_path = pattern_directory / "ring_n5_r4_metrics.json"
            self.assertTrue(metrics_path.is_file())
            self.assertEqual(json.loads(metrics_path.read_text())["checkpoint_run_id"], "test_run")


if __name__ == "__main__":
    unittest.main()
