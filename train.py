"""Train the paper's PINN for ring, clumps, or mill interactions."""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from configs import PatternConfig, get_config
from model import PolynomialInteraction, TrajectoryPINN, compute_pattern_loss


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def stable_loss(history: list[float], patience: int, tolerance: float) -> bool:
    if len(history) <= patience:
        return False
    recent_mean = float(np.mean(history[-patience:-1]))
    return history[-1] <= history[-2] and abs(history[-1] - recent_mean) < tolerance


def convergence_reached(config: PatternConfig, terms: dict[str, float]) -> bool:
    angular_term = (
        "signed_angular" if config.rotation == "single" else "absolute_angular"
    )
    ode_limit = 0.4 if config.name == "mill" else 0.1
    return terms[angular_term] < 0.1 and terms["ode"] < ode_limit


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
    device: torch.device,
    log_every: int,
) -> dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    step_count = int(round(duration / dt))
    if step_count < 2 or not np.isclose(step_count * dt, duration):
        raise ValueError("duration must be an integer multiple of dt and contain two steps")
    time = torch.linspace(0.0, duration, step_count + 1, device=device).reshape(-1, 1)
    time.requires_grad_(True)

    model = TrajectoryPINN(agent_count, duration, config.radius).to(device)
    interaction = PolynomialInteraction().to(device)
    parameters = [*model.parameters(), *interaction.parameters()]
    history: list[float] = []

    adam = torch.optim.Adam(parameters, lr=learning_rate)
    for epoch in range(adam_epochs):
        adam.zero_grad(set_to_none=True)
        time.grad = None
        output = compute_pattern_loss(model, interaction, time, config)
        if not torch.isfinite(output.total):
            raise FloatingPointError("Adam loss became non-finite")
        output.total.backward()
        adam.step()
        value = output.total.detach().cpu().item()
        history.append(value)
        if log_every and (epoch == 0 or (epoch + 1) % log_every == 0):
            print(f"  Adam {epoch + 1:4d}: loss={value:.6g}")
        if stable_loss(history, patience, tolerance):
            break

    if lbfgs_epochs:
        lbfgs = torch.optim.LBFGS(
            parameters,
            lr=0.1,
            max_iter=lbfgs_max_iter,
            line_search_fn="strong_wolfe",
        )
        last_output = None

        def closure() -> torch.Tensor:
            nonlocal last_output
            lbfgs.zero_grad(set_to_none=True)
            time.grad = None
            last_output = compute_pattern_loss(model, interaction, time, config)
            if not torch.isfinite(last_output.total):
                raise FloatingPointError("L-BFGS loss became non-finite")
            last_output.total.backward()
            return last_output.total

        for epoch in range(lbfgs_epochs):
            value_tensor = lbfgs.step(closure)
            value = value_tensor.detach().cpu().item()
            history.append(value)
            if log_every and (epoch == 0 or (epoch + 1) % log_every == 0):
                print(f"  L-BFGS {epoch + 1:4d}: loss={value:.6g}")
            if stable_loss(history, patience, tolerance):
                break

    final_output = compute_pattern_loss(model, interaction, time, config)
    final_terms = final_output.scalar_terms()
    coefficients, powers = interaction.values()
    return {
        "model_state": copy.deepcopy(model.state_dict()),
        "interaction_state": copy.deepcopy(interaction.state_dict()),
        "coefficients": coefficients,
        "powers": powers,
        "history": history,
        "terms": final_terms,
        "converged": convergence_reached(config, final_terms),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pattern", help="ring, clump(s), or mill")
    parser.add_argument("--rotation", choices=("double", "single"), default=None)
    parser.add_argument("--agents", type=int, default=40)
    parser.add_argument("--radius", type=float, default=None)
    parser.add_argument("--clump-width", type=float, default=None)
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--adam-epochs", type=int, default=200)
    parser.add_argument("--lbfgs-epochs", type=int, default=1000)
    parser.add_argument("--lbfgs-max-iter", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--retries", type=int, default=100)
    parser.add_argument("--patience", type=int, default=21)
    parser.add_argument("--tolerance", type=float, default=1.0e-4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.agents < 2 or args.retries < 1:
        raise SystemExit("--agents must be >= 2 and --retries must be >= 1")
    if args.adam_epochs < 0 or args.lbfgs_epochs < 0:
        raise SystemExit("epoch counts cannot be negative")
    if args.radius is not None and args.radius <= 0.0:
        raise SystemExit("--radius must be positive")
    if args.clump_width is not None and args.clump_width <= 0.0:
        raise SystemExit("--clump-width must be positive")
    if args.rotation is not None and args.pattern.lower().strip() != "mill":
        raise SystemExit("--rotation only applies to mill")

    config = get_config(args.pattern, rotation=args.rotation)
    radial_width = args.clump_width if config.name == "clumps" else None
    config = config.with_targets(radius=args.radius, radial_width=radial_width)
    device = choose_device(args.device)
    print(f"Training {config.name} ({config.rotation}) on {device}")

    best: dict[str, object] | None = None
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
                device=device,
                log_every=args.log_every,
            )
        except FloatingPointError as error:
            print(f"  Retry rejected: {error}")
            continue
        if best is None or candidate["terms"]["total"] < best["terms"]["total"]:
            best = candidate
        if candidate["converged"]:
            break

    if best is None:
        raise SystemExit("all training retries became non-finite")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_single" if config.name == "mill" and config.rotation == "single" else ""
    stem = f"{config.name}{suffix}"
    checkpoint_path = args.output_dir / f"{stem}_model.pt"
    coefficients_path = args.output_dir / f"{stem}_coefficients.json"
    checkpoint = {
        "model_state": best["model_state"],
        "interaction_state": best["interaction_state"],
        "config": asdict(config),
        "agent_count": args.agents,
        "duration": args.duration,
        "dt": args.dt,
        "terms": best["terms"],
        "history": best["history"],
        "converged": best["converged"],
    }
    torch.save(checkpoint, checkpoint_path)
    payload = {
        "pattern": config.name,
        "rotation": config.rotation,
        "radius": config.radius,
        "radial_width": config.radial_width,
        "coefficients": best["coefficients"],
        "powers": best["powers"],
        "loss_terms": best["terms"],
        "converged": best["converged"],
    }
    coefficients_path.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"Converged: {best['converged']}")
    print(f"Coefficients: {best['coefficients']}")
    print(f"Powers: {best['powers']}")
    print(f"Saved {checkpoint_path}")
    print(f"Saved {coefficients_path}")


if __name__ == "__main__":
    main()
