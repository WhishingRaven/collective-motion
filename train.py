"""Train a PINN and save learned ring, clump, or mill interaction weights.

The trajectory neural network exists only during this optimisation process. It
predicts positions at collocation times so PyTorch autograd can calculate their
time derivatives. Optimisation learns a separate seven-parameter polynomial
interaction law. ``simulation.py --weights FILE.npz`` later uses that physical
law in an independent NumPy/RK4 integration and never needs this PINN.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from configs import PatternConfig, get_config
from model import PolynomialInteraction, TrajectoryPINN, compute_pattern_loss
from model.artifacts import default_artifact_stem
from model.checkpoints import (
    make_learned_interaction,
    save_interaction_weights,
    save_training_checkpoint,
)
from model.runtime import (
    SUPPORTED_DEVICES,
    SUPPORTED_DTYPES,
    RuntimeConfigurationError,
    dtype_from_name,
    probe_training_device,
    resolve_device,
    resolve_lbfgs_device,
    seed_everything,
    synchronize,
)


class TrainingInputError(ValueError):
    """Raised for a predictable invalid command-line training configuration."""


@dataclass(frozen=True)
class TrainingAttempt:
    """Best state from one seeded optimisation attempt, stored on CPU.

    Storing detached CPU ``state_dict`` tensors avoids holding multiple complete
    model graphs or GPU copies while retrying random initialisations. A PyTorch
    ``state_dict`` maps parameter names to tensors and is standard mechanism
    for saving and restoring module values.
    """

    model_state: dict[str, torch.Tensor]
    interaction_state: dict[str, torch.Tensor]
    history: list[float]
    terms: dict[str, float]
    converged: bool


def _copy_state_to_cpu(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Detach parameter values from autograd graph and copy them to CPU memory."""

    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
    }


def build_time_grid(
    duration: float,
    dt: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Create differentiable collocation times shaped ``(Nt, 1)``.

    ``Nt = duration / dt + 1`` includes both endpoints. ``requires_grad=True``
    asks PyTorch to track how every predicted position changes with time; that
    graph enables velocity and acceleration in ``trajectory_derivatives``.
    """

    if duration <= 0.0 or dt <= 0.0:
        raise TrainingInputError("--duration and --dt must be positive")
    step_count = int(round(duration / dt))
    if step_count < 2 or not np.isclose(
        step_count * dt, duration, rtol=0.0, atol=1.0e-10
    ):
        raise TrainingInputError(
            "--duration must be an integer multiple of --dt and define at least two steps"
        )
    time = torch.linspace(0.0, duration, step_count + 1, device=device, dtype=dtype)
    time = time.reshape(-1, 1)
    time.requires_grad_(True)
    return time


def stable_loss(history: list[float], patience: int, tolerance: float) -> bool:
    """Return true when authors' notebook early-stopping criterion is met.

    After ``patience`` values, stop when latest loss did not increase and differs
    from preceding-window mean by less than ``tolerance``. This prevents long
    optimisation after progress levels off; it does not claim physical
    convergence by itself.
    """

    if len(history) <= patience:
        return False
    recent_mean = float(np.mean(history[-patience:-1]))
    return history[-1] <= history[-2] and abs(history[-1] - recent_mean) < tolerance


def convergence_reached(config: PatternConfig, terms: dict[str, float]) -> bool:
    """Apply stopping thresholds used by authors' released notebooks."""

    angular_term = (
        "signed_angular" if getattr(config, "rotation", None) == "single" else "absolute_angular"
    )
    ode_limit = 0.4 if config.name == "mill" else 0.1
    return terms[angular_term] < 0.1 and terms["ode"] < ode_limit


def run_adam_stage(
    *,
    model: TrajectoryPINN,
    interaction: PolynomialInteraction,
    time: torch.Tensor,
    config: PatternConfig,
    epochs: int,
    learning_rate: float,
    patience: int,
    tolerance: float,
    log_every: int,
    history: list[float],
) -> None:
    """Run first-order Adam stage in place and append scalar losses to history.

    ``model.train()`` marks training mode. This architecture has no dropout or
    batch-normalisation layers, so it does not change numerical behaviour here,
    but calling it documents intended mode and keeps future edits correct.

    Each iteration follows standard PyTorch optimiser sequence:

    1. ``zero_grad`` clears gradients accumulated by earlier ``backward`` calls.
    2. Build differentiable PINN loss.
    3. ``backward`` applies chain rule through trajectory, autograd derivatives,
       and interaction law to populate ``parameter.grad`` tensors.
    4. ``step`` updates network weights and learned interaction parameters.
    """

    if epochs == 0:
        return
    model.train()
    interaction.train()
    optimizer = torch.optim.Adam(
        [*model.parameters(), *interaction.parameters()],
        lr=learning_rate,
    )
    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        # ``time`` is not an optimised parameter. Clear any leaf gradient to
        # avoid retaining it across iterations nevertheless.
        time.grad = None
        output = compute_pattern_loss(model, interaction, time, config)
        if not torch.isfinite(output.total):
            raise FloatingPointError("Adam loss became non-finite")
        output.total.backward()
        optimizer.step()
        value = output.total.detach().cpu().item()
        history.append(value)
        if log_every and (epoch == 0 or (epoch + 1) % log_every == 0):
            print(f"  Adam {epoch + 1:4d}: loss={value:.6g}")
        if stable_loss(history, patience, tolerance):
            print(f"  Adam stopped early after {epoch + 1} epochs (stable loss)")
            return


def run_lbfgs_stage(
    *,
    model: TrajectoryPINN,
    interaction: PolynomialInteraction,
    time: torch.Tensor,
    config: PatternConfig,
    epochs: int,
    max_iter: int,
    patience: int,
    tolerance: float,
    log_every: int,
    history: list[float],
) -> None:
    """Run quasi-Newton L-BFGS refinement using PyTorch-required closure.

    L-BFGS evaluates its local line search multiple times per outer ``step``.
    PyTorch therefore asks for a *closure*: callable that clears old gradients,
    recomputes current loss, calls ``backward()``, and returns differentiable
    loss. It must rebuild loss because parameters may change between calls.
    """

    if epochs == 0:
        return
    model.train()
    interaction.train()
    optimizer = torch.optim.LBFGS(
        [*model.parameters(), *interaction.parameters()],
        lr=0.1,
        max_iter=max_iter,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        time.grad = None
        output = compute_pattern_loss(model, interaction, time, config)
        if not torch.isfinite(output.total):
            raise FloatingPointError("L-BFGS loss became non-finite")
        output.total.backward()
        return output.total

    for epoch in range(epochs):
        value_tensor = optimizer.step(closure)
        value = value_tensor.detach().cpu().item()
        history.append(value)
        if log_every and (epoch == 0 or (epoch + 1) % log_every == 0):
            print(f"  L-BFGS {epoch + 1:4d}: loss={value:.6g}")
        if stable_loss(history, patience, tolerance):
            print(f"  L-BFGS stopped early after {epoch + 1} epochs (stable loss)")
            return


def train_once(
    *,
    config: PatternConfig,
    agent_count: int,
    duration: float,
    dt: float,
    adam_epochs: int,
    lbfgs_epochs: int,
    lbfgs_max_iter: int,
    learning_rate: float,
    patience: int,
    tolerance: float,
    seed: int,
    adam_device: torch.device,
    lbfgs_device: torch.device,
    dtype: torch.dtype,
    log_every: int,
) -> TrainingAttempt:
    """Train one random initialisation and return detached best-run state.

    Adam and L-BFGS may run on different devices. If selected devices differ,
    model, interaction, and time grid move **once between stages**, never inside
    optimisation loop. This supports useful MPS-Adam/CPU-L-BFGS comparison
    without repeated unified-memory transfers changing mathematical model.
    """

    seed_everything(seed)
    model = TrajectoryPINN(agent_count, duration, config.radius).to(
        device=adam_device,
        dtype=dtype,
    )
    interaction = PolynomialInteraction().to(device=adam_device, dtype=dtype)
    time = build_time_grid(duration, dt, device=adam_device, dtype=dtype)
    history: list[float] = []

    run_adam_stage(
        model=model,
        interaction=interaction,
        time=time,
        config=config,
        epochs=adam_epochs,
        learning_rate=learning_rate,
        patience=patience,
        tolerance=tolerance,
        log_every=log_every,
        history=history,
    )

    if lbfgs_epochs:
        if lbfgs_device != adam_device:
            model.to(device=lbfgs_device, dtype=dtype)
            interaction.to(device=lbfgs_device, dtype=dtype)
            time = build_time_grid(duration, dt, device=lbfgs_device, dtype=dtype)
        run_lbfgs_stage(
            model=model,
            interaction=interaction,
            time=time,
            config=config,
            epochs=lbfgs_epochs,
            max_iter=lbfgs_max_iter,
            patience=patience,
            tolerance=tolerance,
            log_every=log_every,
            history=history,
        )

    # No ``model.eval()`` call is needed before final loss: this model uses only
    # Linear and tanh layers, which behave identically in training/evaluation.
    final_output = compute_pattern_loss(model, interaction, time, config)
    final_terms = final_output.scalar_terms()
    return TrainingAttempt(
        model_state=_copy_state_to_cpu(model),
        interaction_state=_copy_state_to_cpu(interaction),
        history=history,
        terms=final_terms,
        converged=convergence_reached(config, final_terms),
    )


def _rebuild_cpu_modules(
    attempt: TrainingAttempt,
    *,
    agent_count: int,
    duration: float,
    radius: float,
    dtype: torch.dtype,
) -> tuple[TrajectoryPINN, PolynomialInteraction]:
    """Recreate modules from selected state so checkpoint saving is device-free."""

    model = TrajectoryPINN(agent_count, duration, radius).to(dtype=dtype)
    interaction = PolynomialInteraction().to(dtype=dtype)
    model.load_state_dict(attempt.model_state)
    interaction.load_state_dict(attempt.interaction_state)
    return model, interaction


def benchmark_devices(
    *,
    config: PatternConfig,
    dtype: torch.dtype,
    agent_count: int,
    repeats: int,
) -> None:
    """Time one representative Adam and L-BFGS step per usable backend.

    This is compatibility/performance probe, not scientific run. It uses same
    loss and derivative path as training but tiny time interval. Compare printed
    stage times on actual M3 Pro before choosing ``--lbfgs-device cpu`` instead
    of default ``same``.
    """

    print("Benchmark: one Adam step and one max_iter=1 L-BFGS step per device")
    for name in ("cpu", "mps", "cuda"):
        probe = probe_training_device(name, dtype)
        if not probe.supported:
            print(f"  {name}: unavailable ({probe.reason})")
            continue
        device = torch.device(name)
        adam_times: list[float] = []
        lbfgs_times: list[float] = []
        for repeat in range(repeats):
            seed_everything(10_000 + repeat)
            model = TrajectoryPINN(agent_count, 0.2, config.radius).to(
                device=device, dtype=dtype
            )
            interaction = PolynomialInteraction().to(device=device, dtype=dtype)
            time = build_time_grid(0.2, 0.1, device=device, dtype=dtype)
            adam = torch.optim.Adam(
                [*model.parameters(), *interaction.parameters()], lr=1.0e-3
            )
            synchronize(device)
            started = perf_counter()
            adam.zero_grad(set_to_none=True)
            output = compute_pattern_loss(model, interaction, time, config)
            output.total.backward()
            adam.step()
            synchronize(device)
            adam_times.append(perf_counter() - started)

            lbfgs = torch.optim.LBFGS(
                [*model.parameters(), *interaction.parameters()],
                lr=0.1,
                max_iter=1,
                line_search_fn="strong_wolfe",
            )

            def closure() -> torch.Tensor:
                lbfgs.zero_grad(set_to_none=True)
                time.grad = None
                objective = compute_pattern_loss(model, interaction, time, config).total
                objective.backward()
                return objective

            synchronize(device)
            started = perf_counter()
            lbfgs.step(closure)
            synchronize(device)
            lbfgs_times.append(perf_counter() - started)
        print(
            f"  {name}: Adam {np.mean(adam_times):.4f}s, "
            f"L-BFGS {np.mean(lbfgs_times):.4f}s (mean of {repeats})"
        )


def _run_id(pattern: str, rotation: str | None, supplied: str | None) -> str:
    """Create stable metadata ID without injecting seed or timestamp into names."""

    if supplied is not None:
        if not supplied.replace("-", "").replace("_", "").isalnum():
            raise TrainingInputError(
                "--run-name may contain only letters, digits, '-' and '_'"
            )
        return supplied
    return f"{pattern}_{rotation}" if rotation is not None else pattern


def build_parser() -> argparse.ArgumentParser:
    """Build documented training CLI; README reproduces every option."""

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("pattern", help="Target behaviour: ring, clump(s), or mill.")
    parser.add_argument(
        "--rotation",
        choices=("double", "single"),
        default=None,
        help="Mill angular target; forbidden for ring/clumps.",
    )
    parser.add_argument("--agents", type=int, default=40, help="N agents represented by PINN.")
    parser.add_argument("--radius", type=float, default=None, help="Override target mean radius R.")
    parser.add_argument(
        "--clump-width",
        type=float,
        default=None,
        help="Override clump radial interval epsilon; only applies to clumps.",
    )
    parser.add_argument("--duration", type=float, default=5.0, help="PINN training interval T.")
    parser.add_argument("--dt", type=float, default=0.05, help="Collocation time spacing.")
    parser.add_argument("--adam-epochs", type=int, default=200, help="Maximum Adam epochs per retry.")
    parser.add_argument("--lbfgs-epochs", type=int, default=1000, help="Maximum outer L-BFGS steps per retry.")
    parser.add_argument(
        "--lbfgs-max-iter",
        type=int,
        default=20,
        help="Line-search evaluations permitted within one L-BFGS outer step.",
    )
    parser.add_argument("--learning-rate", type=float, default=1.0e-3, help="Adam learning rate.")
    parser.add_argument("--retries", type=int, default=100, help="Random initialisations to try.")
    parser.add_argument("--patience", type=int, default=21, help="History window for stable-loss stopping.")
    parser.add_argument("--tolerance", type=float, default=1.0e-4, help="Stable-loss threshold.")
    parser.add_argument("--seed", type=int, default=7, help="Base Python/NumPy/PyTorch random seed.")
    parser.add_argument(
        "--device",
        choices=SUPPORTED_DEVICES,
        default="auto",
        help="Adam device. auto probes CUDA, then MPS, then CPU for required PINN operations.",
    )
    parser.add_argument(
        "--lbfgs-device",
        choices=("same", *SUPPORTED_DEVICES),
        default="same",
        help="L-BFGS device. same keeps Adam device; explicit CPU enables stage comparison.",
    )
    parser.add_argument(
        "--dtype",
        choices=SUPPORTED_DTYPES,
        default="float32",
        help="Tensor precision. float64 uses CPU/CUDA; MPS float64 is rejected.",
    )
    parser.add_argument("--log-every", type=int, default=25, help="Print every N epochs; 0 silences epoch logs.")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Directory for .npz/.pt/JSON outputs.")
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional safe custom basename; default artifact names are stable and seed/timestamp-free.",
    )
    parser.add_argument(
        "--save-full-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also save full .pt PINN checkpoint alongside required portable .npz weights.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Benchmark one real Adam/L-BFGS step per available backend, then exit.",
    )
    parser.add_argument("--benchmark-agents", type=int, default=8, help="Small N used by --benchmark.")
    parser.add_argument("--benchmark-repeats", type=int, default=2, help="Repeats per backend for --benchmark.")
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    """Validate arguments before allocating large PyTorch computational graphs."""

    if args.agents < 2 or args.retries < 1:
        raise TrainingInputError("--agents must be >= 2 and --retries must be >= 1")
    if args.adam_epochs < 0 or args.lbfgs_epochs < 0 or args.lbfgs_max_iter < 1:
        raise TrainingInputError(
            "epoch counts must be nonnegative and --lbfgs-max-iter must be >= 1"
        )
    if args.learning_rate <= 0.0 or args.patience < 2 or args.tolerance < 0.0:
        raise TrainingInputError(
            "learning rate must be positive; patience >= 2; tolerance >= 0"
        )
    if args.radius is not None and args.radius <= 0.0:
        raise TrainingInputError("--radius must be positive")
    if args.clump_width is not None and args.clump_width <= 0.0:
        raise TrainingInputError("--clump-width must be positive")
    if args.rotation is not None and args.pattern.lower().strip() != "mill":
        raise TrainingInputError("--rotation only applies to mill")
    if args.benchmark_agents < 2 or args.benchmark_repeats < 1:
        raise TrainingInputError(
            "--benchmark-agents must be >= 2 and --benchmark-repeats >= 1"
        )


def main() -> None:
    """Parse CLI, train selected model, and save explicit learned-weight files."""

    parser = build_parser()
    args = parser.parse_args()
    try:
        _validate_args(args)
        config = get_config(args.pattern, rotation=args.rotation)
        radial_width = args.clump_width if config.name == "clumps" else None
        config = config.with_targets(radius=args.radius, radial_width=radial_width)
        dtype = dtype_from_name(args.dtype)
        if args.benchmark:
            benchmark_devices(
                config=config,
                dtype=dtype,
                agent_count=args.benchmark_agents,
                repeats=args.benchmark_repeats,
            )
            return
        adam_device, adam_probe = resolve_device(args.device, dtype)
        lbfgs_device, lbfgs_probe = resolve_lbfgs_device(
            args.lbfgs_device, adam_device, dtype
        )
        rotation = getattr(config, "rotation", None)
        run_id = _run_id(config.name, rotation, args.run_name)
    except (TrainingInputError, RuntimeConfigurationError, ValueError) as error:
        parser.error(str(error))
        return

    pattern_label = (
        f"{config.name} ({rotation})"
        if rotation is not None
        else config.name
    )
    print(f"Training {pattern_label}, dtype={args.dtype}")
    print(f"  Adam device: {adam_device} ({adam_probe.reason})")
    print(f"  L-BFGS device: {lbfgs_device} ({lbfgs_probe.reason})")
    best: TrainingAttempt | None = None
    active_adam_device = adam_device
    active_lbfgs_device = lbfgs_device

    for retry in range(args.retries):
        print(f"Retry {retry + 1}/{args.retries}")
        try:
            candidate = train_once(
                config=config,
                agent_count=args.agents,
                duration=args.duration,
                dt=args.dt,
                adam_epochs=args.adam_epochs,
                lbfgs_epochs=args.lbfgs_epochs,
                lbfgs_max_iter=args.lbfgs_max_iter,
                learning_rate=args.learning_rate,
                patience=args.patience,
                tolerance=args.tolerance,
                seed=args.seed + retry,
                adam_device=active_adam_device,
                lbfgs_device=active_lbfgs_device,
                dtype=dtype,
                log_every=args.log_every,
            )
        except FloatingPointError as error:
            print(f"  Retry rejected: {error}")
            continue
        except RuntimeError as error:
            # A full-sized MPS graph can fail despite a tiny capability probe.
            # For auto mode retry same seed on CPU rather than silently using
            # fallback kernels inside individual operations.
            if args.device == "auto" and active_adam_device.type == "mps":
                print(f"  MPS failed ({str(error).splitlines()[0]}). Retrying on CPU.")
                active_adam_device = torch.device("cpu")
                active_lbfgs_device = torch.device("cpu")
                candidate = train_once(
                    config=config,
                    agent_count=args.agents,
                    duration=args.duration,
                    dt=args.dt,
                    adam_epochs=args.adam_epochs,
                    lbfgs_epochs=args.lbfgs_epochs,
                    lbfgs_max_iter=args.lbfgs_max_iter,
                    learning_rate=args.learning_rate,
                    patience=args.patience,
                    tolerance=args.tolerance,
                    seed=args.seed + retry,
                    adam_device=active_adam_device,
                    lbfgs_device=active_lbfgs_device,
                    dtype=dtype,
                    log_every=args.log_every,
                )
            else:
                parser.error(
                    f"training failed on {active_adam_device}: {str(error).splitlines()[0]}. "
                    "Try --device cpu or run --benchmark."
                )
                return

        if best is None or candidate.terms["total"] < best.terms["total"]:
            best = candidate
        if candidate.converged:
            break

    if best is None:
        parser.error(
            "all training retries became non-finite; reduce learning rate or change seed"
        )
        return

    try:
        output_root = args.output_dir.expanduser()
        pattern_directory = output_root / ("clump" if config.name == "clumps" else config.name)
        pattern_directory.mkdir(parents=True, exist_ok=True)
        model, interaction = _rebuild_cpu_modules(
            best,
            agent_count=args.agents,
            duration=args.duration,
            radius=config.radius,
            dtype=dtype,
        )
        metadata: dict[str, Any] = {
            "training": {
                "agent_count": args.agents,
                "duration": args.duration,
                "dt": args.dt,
                "adam_epochs": args.adam_epochs,
                "lbfgs_epochs": args.lbfgs_epochs,
                "lbfgs_max_iter": args.lbfgs_max_iter,
                "learning_rate": args.learning_rate,
                "retries_requested": args.retries,
                "adam_device": active_adam_device.type,
                "lbfgs_device": active_lbfgs_device.type,
                "dtype": args.dtype,
                "seed": args.seed,
            },
            "final_terms": best.terms,
            "converged": best.converged,
            # PyTorch exposes a ``TorchVersion`` string subclass. Convert it
            # explicitly so optional checkpoints stay compatible with
            # ``torch.load(weights_only=True)`` as PyTorch tightens safe-load
            # defaults in newer releases.
            "torch_version": str(torch.__version__),
        }
        learned = make_learned_interaction(
            interaction,
            config,
            training_agent_count=args.agents,
            dtype=args.dtype,
            seed=args.seed,
            run_id=run_id,
            metadata=metadata,
        )
        if args.run_name is None:
            artifact_stem = default_artifact_stem(
                pattern=config.name,
                rotation=rotation,
                agent_count=args.agents,
                radius=config.radius,
                radial_width=config.radial_width,
            )
            weights_path = pattern_directory / f"{artifact_stem}.npz"
            report_path = pattern_directory / f"{artifact_stem}_training.json"
            checkpoint_path = pattern_directory / f"{artifact_stem}.pt"
        else:
            weights_path = pattern_directory / f"{run_id}.npz"
            report_path = pattern_directory / f"{run_id}_training.json"
            checkpoint_path = pattern_directory / f"{run_id}.pt"
        save_interaction_weights(weights_path, learned)
        if args.save_full_checkpoint:
            save_training_checkpoint(
                checkpoint_path,
                trajectory_model=model,
                interaction=interaction,
                learned=learned,
                history=best.history,
                final_terms=best.terms,
                converged=best.converged,
            )
        else:
            checkpoint_path = None
        report = {
            "run_id": run_id,
            "weights_path": str(weights_path),
            "full_checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
            "converged": best.converged,
            "loss_terms": best.terms,
            "history": best.history,
            "metadata": metadata,
        }
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    except (OSError, ValueError) as error:
        parser.error(f"could not save training output: {error}")
        return

    print(f"Converged: {best.converged}")
    print(f"Saved learned interaction weights: {weights_path}")
    if checkpoint_path:
        print(f"Saved full PINN checkpoint: {checkpoint_path}")
    print(f"Saved training report: {report_path}")
    print("Use simulation.py --weights <the .npz path> for independent RK4 simulation.")


if __name__ == "__main__":
    main()
