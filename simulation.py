"""Independently simulate a trained interaction law and export plot, data, metrics, video.

Unlike ``train.py``, this command does not create a trajectory neural network.
It requires ``--weights`` and reconstructs the learned polynomial interaction
directly from that selected file. No manuscript or configuration-file learned
coefficients are used as a fallback.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from configs import get_config
from model import collective_metrics, load_interaction_weights, simulate_rk4
from model.artifacts import default_artifact_stem
from model.checkpoints import CheckpointError, LearnedInteraction


class SimulationInputError(ValueError):
    """Raised for a predictable simulation CLI or output-path problem."""


def _safe_run_name(value: str) -> str:
    """Validate filename stem so one run cannot escape requested output directory."""

    if not value.replace("-", "").replace("_", "").isalnum():
        raise SimulationInputError("--run-name may contain only letters, digits, '-' and '_'")
    return value


def _resolve_pattern(
    loaded: LearnedInteraction,
    requested_pattern: str | None,
    requested_rotation: str | None,
):
    """Build fixed config from checkpoint and reject user/checkpoint mismatch.

    Checkpoint selects physics target by default. Optional CLI pattern/rotation
    is validation only; allowing it to overwrite saved target would make output
    labels and metric targets inconsistent with learned training context.
    """

    config = get_config(loaded.pattern, rotation=loaded.rotation)
    if requested_pattern is not None:
        requested = get_config(requested_pattern, rotation=requested_rotation)
        if requested.name != config.name:
            raise SimulationInputError(
                f"--pattern {requested_pattern!r} conflicts with weight file pattern {loaded.pattern!r}"
            )
    if requested_rotation is not None and requested_rotation != loaded.rotation:
        raise SimulationInputError(
            f"--rotation {requested_rotation!r} conflicts with weight file rotation {loaded.rotation!r}"
        )
    return config.with_targets(
        radius=loaded.target_radius,
        radial_width=loaded.radial_width,
    )


def _simulation_targets(
    config,
    loaded: LearnedInteraction,
) -> dict[str, float]:
    """Return checkpoint-backed targets for interpreting final metrics.

    ``config`` supplies only which geometric loss applies.  Values that can
    affect a physical run, including the target radius and reference speed,
    come from the selected checkpoint rather than package defaults.
    """

    targets: dict[str, float] = {
        "mean_radius": loaded.target_radius,
        "mean_speed": loaded.reference_speed,
        (
            "signed_angular_momentum"
            if getattr(config, "rotation", None) == "single"
            else "absolute_angular_momentum"
        ): 1.0,
    }
    if config.name == "clumps":
        targets["radial_rms_about_target"] = config.target_radial_rms
    if config.name == "mill":
        targets["mean_pair_distance"] = config.target_pair_distance
    return targets


def _final_metrics(metrics: dict[str, np.ndarray]) -> dict[str, float]:
    """Convert final scalar values to JSON-safe Python floats."""

    return {name: float(values[-1]) for name, values in metrics.items()}


def build_parser() -> argparse.ArgumentParser:
    """Create comprehensive terminal CLI for explicit-checkpoint simulation."""

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Required learned .npz weights (preferred), current .pt, or legacy .json file.",
    )
    parser.add_argument(
        "--pattern",
        default=None,
        help="Optional validation label: ring, clump(s), or mill. Must match --weights.",
    )
    parser.add_argument(
        "--rotation",
        choices=("double", "single"),
        default=None,
        help="Optional mill validation label. Must match --weights.",
    )
    parser.add_argument(
        "--agents",
        type=int,
        default=None,
        help="N agents for new RK4 simulation; default is training-agent count saved in weights.",
    )
    parser.add_argument("--duration", type=float, default=200.0, help="Independent RK4 end time.")
    parser.add_argument("--dt", type=float, default=0.01, help="Fixed RK4 time step.")
    parser.add_argument(
        "--sample-every",
        type=int,
        default=10,
        help="Store one trajectory frame after this many RK4 steps.",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=None,
        help="Override checkpoint acceleration-noise standard deviation; 0 gives deterministic ODE.",
    )
    parser.add_argument("--seed", type=int, default=101, help="NumPy seed for initial state and noise.")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Directory for all outputs.")
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional safe custom basename. Default artifact names are stable and seed/timestamp-free.",
    )
    parser.add_argument(
        "--figure-path",
        type=Path,
        default=None,
        help="Optional static summary PNG path; overrides derived path only.",
    )
    parser.add_argument(
        "--video-path",
        type=Path,
        default=None,
        help="Optional .mp4 or .gif path. Default requests MP4 then falls back to GIF if FFmpeg is absent.",
    )
    parser.add_argument(
        "--animation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export complete terminal-safe animation; --no-animation skips only video export.",
    )
    parser.add_argument("--fps", type=int, default=20, help="Animation frames per second.")
    parser.add_argument(
        "--animation-stride",
        type=int,
        default=4,
        help="Use every N stored trajectory frames in video; does not change RK4 solution.",
    )
    parser.add_argument(
        "--trail-length",
        type=int,
        default=30,
        help="Number of displayed past animation frames per agent; 0 hides trails.",
    )
    parser.add_argument(
        "--show-velocity",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Draw velocity vectors in animation; --no-show-velocity omits them.",
    )
    parser.add_argument("--figure-width", type=float, default=7.0, help="Animation/summary base width in inches.")
    parser.add_argument("--figure-height", type=float, default=7.0, help="Animation/summary height in inches.")
    parser.add_argument("--dpi", type=int, default=144, help="PNG/video rendering resolution in dots per inch.")
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display static summary in a local GUI after saving it; terminal default is noninteractive.",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    """Validate CLI values before reading checkpoint or allocating trajectory arrays."""

    if args.agents is not None and args.agents < 2:
        raise SimulationInputError("--agents must be at least two")
    if args.duration <= 0.0 or args.dt <= 0.0:
        raise SimulationInputError("--duration and --dt must be positive")
    if args.sample_every < 1 or args.fps < 1 or args.animation_stride < 1:
        raise SimulationInputError("--sample-every, --fps, and --animation-stride must be at least 1")
    if args.trail_length < 0:
        raise SimulationInputError("--trail-length cannot be negative")
    if args.figure_width <= 0.0 or args.figure_height <= 0.0 or args.dpi < 1:
        raise SimulationInputError("figure dimensions and --dpi must be positive")
    if args.noise is not None and args.noise < 0.0:
        raise SimulationInputError("--noise cannot be negative")


def _output_paths(
    args: argparse.Namespace,
    loaded: LearnedInteraction,
    agent_count: int,
) -> dict[str, Path]:
    """Place stable artifacts in a clean pattern folder by default.

    Ring, clump, and mill outputs go below ``<output-dir>/ring``,
    ``<output-dir>/clump``, and ``<output-dir>/mill``.  Only mill artifacts
    include pattern, mill mode where applicable, ``n<agent_count>``, target
    radius, and clump width. Changing ``--agents`` therefore cannot silently
    overwrite a different-sized simulation. Seeds and timestamps remain
    checkpoint metadata, not filenames.
    """

    output_root = args.output_dir.expanduser()
    pattern_directory = output_root / ("clump" if loaded.pattern == "clumps" else loaded.pattern)
    try:
        pattern_directory.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise SimulationInputError(
            f"cannot create output directory '{pattern_directory}': {error}. Choose a writable --output-dir."
        ) from error
    run_name = _safe_run_name(
        args.run_name
        or default_artifact_stem(
            pattern=loaded.pattern,
            rotation=loaded.rotation,
            agent_count=agent_count,
            radius=loaded.target_radius,
            radial_width=loaded.radial_width,
        )
    )
    figure = args.figure_path.expanduser() if args.figure_path else pattern_directory / f"{run_name}_summary.png"
    video = args.video_path.expanduser() if args.video_path else pattern_directory / f"{run_name}.mp4"
    return {
        "figure": figure,
        "video": video,
        "trajectory": pattern_directory / f"{run_name}_trajectory.npz",
        "metrics": pattern_directory / f"{run_name}_metrics.json",
    }


def main() -> None:
    """Load selected weights, integrate Equation 1, then write all artifacts."""

    parser = build_parser()
    args = parser.parse_args()
    try:
        _validate_args(args)
        loaded = load_interaction_weights(args.weights.expanduser())
        config = _resolve_pattern(loaded, args.pattern, args.rotation)
        agent_count = args.agents if args.agents is not None else loaded.training_agent_count
        paths = _output_paths(args, loaded, agent_count)
        noise_std = loaded.noise_std if args.noise is None else args.noise
    except (CheckpointError, SimulationInputError, ValueError) as error:
        parser.error(str(error))
        return

    try:
        trajectory = simulate_rk4(
            coefficients=loaded.coefficients,
            powers=loaded.powers,
            agent_count=agent_count,
            duration=args.duration,
            dt=args.dt,
            sample_every=args.sample_every,
            reference_speed=loaded.reference_speed,
            relaxation_time=loaded.relaxation_time,
            noise_std=noise_std,
            seed=args.seed,
        )
        metrics = collective_metrics(trajectory, target_radius=config.radius)
        # Import rendering code only after parsing --show so normal terminal use
        # selects non-GUI Agg backend before pyplot is imported.
        from model.visualization import (
            AnimationSettings,
            save_animation,
            save_summary_figure,
        )

        save_summary_figure(
            trajectory=trajectory,
            metrics=metrics,
            pattern=config.name,
            target_radius=config.radius,
            coefficients=loaded.coefficients,
            powers=loaded.powers,
            output_path=paths["figure"],
            figure_width=args.figure_width,
            figure_height=args.figure_height,
            dpi=args.dpi,
            interactive=args.show,
        )
        np.savez_compressed(
            paths["trajectory"],
            times=trajectory.times,
            positions=trajectory.positions,
            velocities=trajectory.velocities,
            **metrics,
        )
        animation_result = None
        if args.animation:
            animation_result = save_animation(
                trajectory=trajectory,
                pattern=config.name,
                target_radius=config.radius,
                requested_path=paths["video"],
                settings=AnimationSettings(
                    fps=args.fps,
                    frame_stride=args.animation_stride,
                    trail_length=args.trail_length,
                    show_velocity=args.show_velocity,
                    figure_width=args.figure_width,
                    figure_height=args.figure_height,
                    dpi=args.dpi,
                ),
            )
    except (FloatingPointError, OSError, RuntimeError, ValueError) as error:
        parser.error(f"simulation failed: {error}")
        return

    summary: dict[str, Any] = {
        "weights_path": str(args.weights.expanduser()),
        "checkpoint_run_id": loaded.run_id,
        "pattern": config.name,
        "rotation": getattr(config, "rotation", None),
        "learned_coefficients": loaded.coefficients.tolist(),
        "learned_powers": loaded.powers.tolist(),
        "agent_count": agent_count,
        "duration": args.duration,
        "dt": args.dt,
        "sample_every": args.sample_every,
        "noise_std": noise_std,
        "seed": args.seed,
        "targets": _simulation_targets(config, loaded),
        "final": _final_metrics(metrics),
        "static_figure": str(paths["figure"]),
        "trajectory_data": str(paths["trajectory"]),
        "animation": str(animation_result.path) if animation_result else None,
        "animation_writer": animation_result.writer if animation_result else None,
    }
    try:
        paths["metrics"].write_text(json.dumps(summary, indent=2) + "\n")
    except OSError as error:
        parser.error(f"simulation completed but metrics file could not be saved: {error}")
        return

    print(json.dumps(summary["final"], indent=2))
    print(f"Saved summary figure: {paths['figure']}")
    print(f"Saved trajectory data: {paths['trajectory']}")
    print(f"Saved metrics: {paths['metrics']}")
    if animation_result:
        print(f"Saved animation ({animation_result.writer}): {animation_result.path}")
        if animation_result.fallback_message:
            print(f"Note: {animation_result.fallback_message}")


if __name__ == "__main__":
    main()
