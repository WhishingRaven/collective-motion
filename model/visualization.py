"""Terminal-safe static plots and animation export for simulated trajectories.

Matplotlib is imported lazily so ``simulation.py`` can choose a non-GUI ``Agg``
backend by default.  Video rendering therefore works from a terminal, CI job,
or SSH session without an open application window.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING

import numpy as np

from .interaction import radial_magnitude_numpy

if TYPE_CHECKING:
    from .dynamics import Trajectory


COUNTERCLOCKWISE_COLOR = "#e4572e"
"""Orange: positive planar angular momentum, hence counter-clockwise motion."""

CLOCKWISE_COLOR = "#2878b5"
"""Blue: negative planar angular momentum, hence clockwise motion."""


class AnimationExportError(RuntimeError):
    """Raised when neither requested video writer nor a safe fallback exists."""


@dataclass(frozen=True)
class AnimationSettings:
    """User-controlled animation rendering settings.

    ``frame_stride`` subsamples already saved trajectory frames, not RK4 steps.
    A larger value creates a shorter, smaller video without changing numerical
    integration.  ``trail_length`` is measured in saved frames.
    """

    fps: int = 20
    frame_stride: int = 4
    trail_length: int = 30
    show_velocity: bool = True
    figure_width: float = 7.0
    figure_height: float = 7.0
    dpi: int = 144


@dataclass(frozen=True)
class AnimationResult:
    """Actual saved animation path and writer selected by availability checks."""

    path: Path
    writer: str
    fallback_message: str | None = None


def configure_pyplot(*, interactive: bool):
    """Import pyplot after selecting an interactive or terminal-safe backend.

    Matplotlib locks backend choice when ``pyplot`` is first imported.  Delayed
    import lets the default terminal path force ``Agg`` (file rendering only),
    while ``--show`` leaves the user's normal desktop backend available.
    """

    # Some terminal/CI sandboxes expose a read-only HOME and Matplotlib tries
    # to create ``~/.matplotlib`` on first import.  Redirect only an unset or
    # unwritable cache path to a process-safe temp location before importing
    # Matplotlib, eliminating noisy font-cache warnings without touching user
    # configuration on normal desktop runs.
    configured = os.environ.get("MPLCONFIGDIR")
    if not configured or not os.access(configured, os.W_OK):
        cache_directory = Path(tempfile.gettempdir()) / "collective-motion-mpl"
        cache_directory.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(cache_directory)

    import matplotlib

    if not interactive:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def _axis_limits(positions: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return shared square limits with padding so animation never jumps."""

    minimum = positions.min(axis=(0, 1))
    maximum = positions.max(axis=(0, 1))
    centre = (minimum + maximum) / 2.0
    half_width = max(float((maximum - minimum).max()) / 2.0, 1.0) * 1.12
    return (
        (float(centre[0] - half_width), float(centre[0] + half_width)),
        (float(centre[1] - half_width), float(centre[1] + half_width)),
    )


def rotation_colors(positions: np.ndarray, velocities: np.ndarray) -> np.ndarray:
    """Return per-agent orange/blue colors from instantaneous rotation direction.

    Args:
        positions: Current agent coordinates shaped ``(N, 2)``.
        velocities: Current agent velocities shaped ``(N, 2)``.

    Returns:
        Unicode array shaped ``(N,)``.  Orange marks nonnegative signed
        angular momentum (counter-clockwise); blue marks negative signed
        angular momentum (clockwise), using positions relative to the current
        center of mass.  Recomputing this each animation frame handles agents
        that reverse direction during a transient rather than assigning a
        fixed color from the final state.
    """

    centred = positions - positions.mean(axis=0)
    cross = centred[:, 0] * velocities[:, 1] - centred[:, 1] * velocities[:, 0]
    return np.where(cross >= 0.0, COUNTERCLOCKWISE_COLOR, CLOCKWISE_COLOR)


def interaction_curve(
    *,
    coefficients: np.ndarray,
    powers: np.ndarray,
    maximum_distance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample the checkpoint's learned radial force ``f(r)`` for plotting.

    The first sample is a small positive distance rather than zero because
    negative learned exponents can make the polynomial singular at an exact
    collision. This changes neither training nor RK4 integration; it only
    defines a readable domain for the diagnostic curve.
    """

    if maximum_distance <= 0.0 or not np.isfinite(maximum_distance):
        raise ValueError("interaction plot maximum distance must be finite and positive")
    minimum_distance = max(1.0e-3, maximum_distance * 1.0e-3)
    distance = np.linspace(minimum_distance, maximum_distance, 400)
    return distance, radial_magnitude_numpy(distance, coefficients, powers)


def save_summary_figure(
    *,
    trajectory: "Trajectory",
    metrics: dict[str, np.ndarray],
    pattern: str,
    target_radius: float,
    coefficients: np.ndarray,
    powers: np.ndarray,
    output_path: Path,
    figure_width: float,
    figure_height: float,
    dpi: int,
    interactive: bool,
) -> None:
    """Save a 2-by-2 state, metric, and learned-force summary PNG.

    Panels are initial state, final state, collective metrics, and the actual
    checkpoint-derived radial interaction ``f(r)``. The final plot colours
    clockwise and counter-clockwise agents differently. For a double mill,
    both colours can coexist while normalized *absolute* angular momentum
    approaches one.
    """

    plt = configure_pyplot(interactive=interactive)
    figure, axes = plt.subplots(
        2,
        2,
        figsize=(figure_width * 2.0, figure_height * 2.0),
        constrained_layout=True,
    )
    initial_axis, final_axis, metrics_axis, interaction_axis = axes.flat
    initial = trajectory.positions[0]
    initial_axis.scatter(initial[:, 0], initial[:, 1], s=34, color="0.35")
    initial_axis.quiver(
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
    initial_axis.set_title("Initial state")

    final = trajectory.positions[-1]
    final_velocity = trajectory.velocities[-1]
    centre = final.mean(axis=0)
    colors = rotation_colors(final, final_velocity)
    tail_start = max(0, len(trajectory.times) - 30)
    for agent in range(final.shape[0]):
        final_axis.plot(
            trajectory.positions[tail_start:, agent, 0],
            trajectory.positions[tail_start:, agent, 1],
            color=colors[agent],
            alpha=0.35,
            linewidth=0.8,
        )
    final_axis.scatter(final[:, 0], final[:, 1], s=38, c=colors, zorder=2)
    final_axis.quiver(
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
    final_axis.add_patch(
        plt.Circle(centre, target_radius, fill=False, linestyle="--", color="0.25", alpha=0.5)
    )
    final_axis.set_title(f"Final {pattern} state")

    metrics_axis.plot(trajectory.times, metrics["mean_radius"], label="mean radius")
    metrics_axis.plot(
        trajectory.times,
        metrics["absolute_angular_momentum"],
        label="absolute angular momentum",
    )
    metrics_axis.plot(
        trajectory.times,
        metrics["signed_angular_momentum"],
        label="signed angular momentum",
    )
    metrics_axis.axhline(target_radius, linestyle="--", color="0.3", linewidth=1.0)
    metrics_axis.set_xlabel("Time")
    metrics_axis.set_title("Collective metrics")
    metrics_axis.legend(fontsize=8)
    metrics_axis.grid(alpha=0.2)

    all_pair_distances = np.linalg.norm(
        trajectory.positions[:, :, np.newaxis, :]
        - trajectory.positions[:, np.newaxis, :, :],
        axis=-1,
    )
    curve_distance, curve_force = interaction_curve(
        coefficients=coefficients,
        powers=powers,
        maximum_distance=max(float(np.max(all_pair_distances)), target_radius * 2.0),
    )
    finite_curve = np.isfinite(curve_force)
    interaction_axis.plot(
        curve_distance[finite_curve], curve_force[finite_curve], color="#5b3c88", label="learned f(r)"
    )
    interaction_axis.axhline(0.0, color="0.3", linewidth=1.0)
    interaction_axis.set_xlabel("Pair distance r")
    interaction_axis.set_ylabel("Radial force f(r)")
    interaction_axis.set_title("Learned interaction law")
    interaction_axis.grid(alpha=0.2)
    interaction_axis.legend(fontsize=8)

    for axis in (initial_axis, final_axis):
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=0.15)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
    figure.suptitle(f"{pattern.capitalize()} | N={final.shape[0]} | T={trajectory.times[-1]:g}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi)
    if interactive:
        plt.show()
    plt.close(figure)


def save_animation(
    *,
    trajectory: "Trajectory",
    pattern: str,
    target_radius: float,
    requested_path: Path,
    settings: AnimationSettings,
) -> AnimationResult:
    """Render complete trajectory as MP4 when FFmpeg exists, otherwise GIF.

    Args:
        trajectory: Sampled RK4 result with positions/velocities ``(K, N, 2)``.
        pattern: Human-readable checkpoint pattern label for title.
        target_radius: Dashed reference circle radius for visual interpretation.
        requested_path: Desired ``.mp4`` or ``.gif`` output path.
        settings: FPS, frame subsampling, trails, vector display, and resolution.

    Returns:
        :class:`AnimationResult`.  If default MP4 cannot be encoded because
        FFmpeg is absent, GIF fallback is written and reported.  An explicitly
        requested unsupported suffix is rejected with installation guidance.
    """

    if settings.fps < 1:
        raise AnimationExportError("animation FPS must be at least 1")
    if settings.frame_stride < 1:
        raise AnimationExportError("animation frame stride must be at least 1")
    if settings.trail_length < 0:
        raise AnimationExportError("animation trail length cannot be negative")
    if requested_path.suffix.lower() not in {".mp4", ".gif"}:
        raise AnimationExportError(
            "animation path must end in .mp4 or .gif; use .mp4 for FFmpeg output"
        )

    plt = configure_pyplot(interactive=False)
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter, writers

    frame_indices = np.arange(0, len(trajectory.times), settings.frame_stride, dtype=int)
    if frame_indices[-1] != len(trajectory.times) - 1:
        frame_indices = np.append(frame_indices, len(trajectory.times) - 1)
    x_limits, y_limits = _axis_limits(trajectory.positions)
    figure, axis = plt.subplots(figsize=(settings.figure_width, settings.figure_height))
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlim(*x_limits)
    axis.set_ylim(*y_limits)
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.grid(alpha=0.2)
    axis.add_patch(
        plt.Circle((0.0, 0.0), target_radius, fill=False, linestyle="--", color="0.3", alpha=0.5)
    )

    initial = trajectory.positions[frame_indices[0]]
    initial_velocity = trajectory.velocities[frame_indices[0]]
    initial_colors = rotation_colors(initial, initial_velocity)
    points = axis.scatter(initial[:, 0], initial[:, 1], s=38, c=initial_colors, zorder=3)
    trails = [
        axis.plot([], [], color=initial_colors[agent], alpha=0.35, linewidth=0.8)[0]
        for agent in range(initial.shape[0])
    ]
    quiver = None
    if settings.show_velocity:
        velocity = initial_velocity
        quiver = axis.quiver(
            initial[:, 0], initial[:, 1], velocity[:, 0], velocity[:, 1],
            angles="xy", scale_units="xy", scale=2.0, width=0.006, color=initial_colors, zorder=4,
        )

    def update(animation_frame: int):
        """Update artists from one stored trajectory frame; no new integration."""

        frame = int(frame_indices[animation_frame])
        position = trajectory.positions[frame]
        velocity = trajectory.velocities[frame]
        colors = rotation_colors(position, velocity)
        points.set_offsets(position)
        points.set_color(colors)
        start = max(0, frame - settings.trail_length * settings.frame_stride)
        for agent, line in enumerate(trails):
            line.set_data(
                trajectory.positions[start : frame + 1, agent, 0],
                trajectory.positions[start : frame + 1, agent, 1],
            )
            line.set_color(colors[agent])
        if quiver is not None:
            quiver.set_offsets(position)
            quiver.set_UVC(velocity[:, 0], velocity[:, 1])
            quiver.set_color(colors)
        axis.set_title(f"{pattern.capitalize()} | t = {trajectory.times[frame]:.2f}")
        artists = [points, *trails]
        if quiver is not None:
            artists.append(quiver)
        return artists

    animation = FuncAnimation(
        figure,
        update,
        frames=len(frame_indices),
        interval=1000.0 / settings.fps,
        blit=False,
        cache_frame_data=False,
    )
    requested_path.parent.mkdir(parents=True, exist_ok=True)
    actual_path = requested_path
    fallback_message = None
    if requested_path.suffix.lower() == ".mp4" and writers.is_available("ffmpeg"):
        writer = FFMpegWriter(fps=settings.fps)
        writer_name = "ffmpeg"
    elif requested_path.suffix.lower() == ".gif" and writers.is_available("pillow"):
        writer = PillowWriter(fps=settings.fps)
        writer_name = "pillow"
    elif requested_path.suffix.lower() == ".mp4" and writers.is_available("pillow"):
        actual_path = requested_path.with_suffix(".gif")
        writer = PillowWriter(fps=settings.fps)
        writer_name = "pillow"
        fallback_message = (
            "FFmpeg is unavailable, so GIF fallback was written. Install FFmpeg and rerun "
            "with --video-path ending in .mp4 for an MP4 video."
        )
    else:
        plt.close(figure)
        raise AnimationExportError(
            "no usable animation writer found. Install FFmpeg for MP4 or Pillow for GIF output."
        )
    animation.save(actual_path, writer=writer, dpi=settings.dpi)
    plt.close(figure)
    return AnimationResult(actual_path, writer_name, fallback_message)
