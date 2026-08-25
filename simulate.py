"""Simulate and plot ring, clumps, or mill collective motion."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("tmp/matplotlib").resolve()))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from configs import PatternConfig, get_config
from model import collective_metrics, simulate_rk4


def load_parameters(
    path: Path | None,
    config: PatternConfig,
) -> tuple[list[float], list[float], str, dict[str, object]]:
    if path is None:
        return (
            list(config.reference_coefficients),
            list(config.reference_powers),
            "authors' released reference interaction",
            {},
        )
    payload = json.loads(path.read_text())
    coefficients = payload.get("coefficients")
    powers = payload.get("powers")
    if not isinstance(coefficients, list) or len(coefficients) != 4:
        raise ValueError("coefficient file needs four coefficients")
    if not isinstance(powers, list) or len(powers) != 3:
        raise ValueError("coefficient file needs three powers")
    return coefficients, powers, str(path), payload


def final_metrics(metrics: dict[str, np.ndarray]) -> dict[str, float]:
    return {name: float(values[-1]) for name, values in metrics.items()}


def plot_trajectory(
    *,
    config: PatternConfig,
    trajectory,
    metrics: dict[str, np.ndarray],
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    initial = trajectory.positions[0]
    axes[0].scatter(initial[:, 0], initial[:, 1], s=34, color="0.35")
    axes[0].quiver(
        initial[:, 0],
        initial[:, 1],
        trajectory.velocities[0, :, 0],
        trajectory.velocities[0, :, 1],
        angles="xy",
        scale_units="xy",
        scale=2.0,
        width=0.007,
        color="0.2",
    )
    axes[0].set_title("Initial state")

    final = trajectory.positions[-1]
    final_velocity = trajectory.velocities[-1]
    center = final.mean(axis=0)
    centered = final - center
    cross = centered[:, 0] * final_velocity[:, 1] - centered[:, 1] * final_velocity[:, 0]
    colors = np.where(cross >= 0.0, "#e4572e", "#2878b5")
    tail_start = max(0, len(trajectory.times) - 30)
    for agent in range(final.shape[0]):
        axes[1].plot(
            trajectory.positions[tail_start:, agent, 0],
            trajectory.positions[tail_start:, agent, 1],
            color=colors[agent],
            alpha=0.35,
            linewidth=0.8,
        )
    axes[1].scatter(final[:, 0], final[:, 1], s=38, c=colors, zorder=2)
    axes[1].quiver(
        final[:, 0],
        final[:, 1],
        final_velocity[:, 0],
        final_velocity[:, 1],
        angles="xy",
        scale_units="xy",
        scale=2.0,
        width=0.006,
        color=colors,
        zorder=3,
    )
    target_circle = plt.Circle(
        center, config.radius, fill=False, linestyle="--", color="0.25", alpha=0.5
    )
    axes[1].add_patch(target_circle)
    axes[1].set_title(f"Final {config.name} state")

    axes[2].plot(trajectory.times, metrics["mean_radius"], label="mean radius")
    axes[2].plot(
        trajectory.times,
        metrics["absolute_angular_momentum"],
        label="absolute angular momentum",
    )
    axes[2].plot(
        trajectory.times,
        metrics["signed_angular_momentum"],
        label="signed angular momentum",
    )
    axes[2].axhline(config.radius, linestyle="--", color="0.3", linewidth=1.0)
    axes[2].set_xlabel("Time")
    axes[2].set_title("Collective metrics")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.2)

    for axis in axes[:2]:
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=0.15)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
    figure.suptitle(
        f"{config.name.capitalize()} | N={final.shape[0]} | T={trajectory.times[-1]:g}"
    )
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pattern", help="ring, clump(s), or mill")
    parser.add_argument("--rotation", choices=("double", "single"), default=None)
    parser.add_argument("--coefficients", type=Path, default=None)
    parser.add_argument("--agents", type=int, default=40)
    parser.add_argument("--duration", type=float, default=200.0)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--noise", type=float, default=None)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.agents < 2:
        raise SystemExit("--agents must be at least two")
    if args.noise is not None and args.noise < 0.0:
        raise SystemExit("--noise cannot be negative")
    if args.rotation is not None and args.pattern.lower().strip() != "mill":
        raise SystemExit("--rotation only applies to mill")
    config = get_config(args.pattern, rotation=args.rotation)
    coefficients, powers, source, metadata = load_parameters(args.coefficients, config)
    if metadata:
        file_pattern = str(metadata.get("pattern", config.name))
        if get_config(file_pattern).name != config.name:
            raise SystemExit(
                f"coefficient file is for {file_pattern}, not {config.name}"
            )
        file_rotation = str(metadata.get("rotation", config.rotation))
        if args.rotation is not None and file_rotation != args.rotation:
            raise SystemExit(
                f"coefficient file uses {file_rotation} rotation, not {args.rotation}"
            )
        config = get_config(args.pattern, rotation=args.rotation or file_rotation)
        radius = float(metadata.get("radius", config.radius))
        radial_width = float(metadata.get("radial_width", config.radial_width))
        if radius <= 0.0 or radial_width < 0.0:
            raise SystemExit("coefficient file contains invalid geometric targets")
        config = config.with_targets(radius=radius, radial_width=radial_width)
    noise_std = config.noise_std if args.noise is None else args.noise
    trajectory = simulate_rk4(
        coefficients=coefficients,
        powers=powers,
        agent_count=args.agents,
        duration=args.duration,
        dt=args.dt,
        sample_every=args.sample_every,
        reference_speed=config.reference_speed,
        relaxation_time=config.relaxation_time,
        noise_std=noise_std,
        seed=args.seed,
    )
    metrics = collective_metrics(trajectory, target_radius=config.radius)

    suffix = "_single" if config.name == "mill" and config.rotation == "single" else ""
    output_path = args.output or Path("results") / f"{config.name}{suffix}_simulation.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_trajectory(
        config=config,
        trajectory=trajectory,
        metrics=metrics,
        output_path=output_path,
    )

    data_path = output_path.with_suffix(".npz")
    metrics_path = output_path.with_name(f"{output_path.stem}_metrics.json")
    np.savez_compressed(
        data_path,
        times=trajectory.times,
        positions=trajectory.positions,
        velocities=trajectory.velocities,
        **metrics,
    )
    targets = {
        "mean_radius": config.radius,
        "mean_speed": config.reference_speed,
        (
            "signed_angular_momentum"
            if config.rotation == "single"
            else "absolute_angular_momentum"
        ): 1.0,
    }
    if config.name == "clumps":
        targets["radial_rms_about_target"] = config.target_radial_rms
    if config.name == "mill":
        targets["mean_pair_distance"] = config.target_pair_distance

    summary = {
        "pattern": config.name,
        "rotation": config.rotation,
        "parameter_source": source,
        "coefficients": coefficients,
        "powers": powers,
        "agents": args.agents,
        "duration": args.duration,
        "dt": args.dt,
        "noise_std": noise_std,
        "seed": args.seed,
        "targets": targets,
        "final": final_metrics(metrics),
    }
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n")

    print(json.dumps(summary["final"], indent=2))
    print(f"Saved {output_path}")
    print(f"Saved {data_path}")
    print(f"Saved {metrics_path}")


if __name__ == "__main__":
    main()
