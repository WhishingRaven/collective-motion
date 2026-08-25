"""PyTorch device, dtype, reproducibility, and capability checks.

Apple MPS support varies by installed PyTorch, macOS, dtype, and operation.
The PINN needs second-order autograd plus L-BFGS, so selecting ``mps`` merely
because it exists is not sufficient.  This module probes those exact operation
classes once before a real training run and produces a clear CPU fallback for
``--device auto``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch


class RuntimeConfigurationError(ValueError):
    """Raised for a requested device/dtype combination that cannot train."""


SUPPORTED_DEVICES = ("auto", "cpu", "mps", "cuda")
SUPPORTED_DTYPES = ("float32", "float64")


@dataclass(frozen=True)
class DeviceProbe:
    """Result of testing higher-order autograd and L-BFGS on one backend."""

    device: str
    dtype: str
    supported: bool
    reason: str


def dtype_from_name(name: str) -> torch.dtype:
    """Map documented CLI dtype spelling to a PyTorch dtype object."""

    mapping = {"float32": torch.float32, "float64": torch.float64}
    try:
        return mapping[name]
    except KeyError as error:
        raise RuntimeConfigurationError(
            f"unsupported dtype '{name}'; choose one of {SUPPORTED_DTYPES}"
        ) from error


def _device_is_present(name: str) -> bool:
    """Check hardware/backend availability without allocating model tensors."""

    if name == "cpu":
        return True
    if name == "cuda":
        return torch.cuda.is_available()
    if name == "mps":
        return torch.backends.mps.is_available()
    return False


def _unavailable_reason(name: str) -> str:
    """Explain a predictable unavailable-device error in user-facing language."""

    if name == "mps":
        if not torch.backends.mps.is_built():
            return "this PyTorch build was compiled without Apple MPS support"
        return "MPS is not available to this Python process or macOS device"
    if name == "cuda":
        return "CUDA GPU is not available to this Python process"
    return "unknown device"


def probe_training_device(device_name: str, dtype: torch.dtype) -> DeviceProbe:
    """Test operations this PINN actually needs before selecting a backend.

    Probe uses a tiny nonlinear graph because a linear network would have a
    zero second derivative and fail to exercise the important case.  It tests
    first and second ``autograd.grad`` calls, ``backward()``, Adam-like tensor
    gradients, and one PyTorch L-BFGS closure.  It does not benchmark speed.
    """

    if device_name not in SUPPORTED_DEVICES[1:]:
        return DeviceProbe(device_name, str(dtype).removeprefix("torch."), False, "invalid device")
    dtype_name = str(dtype).removeprefix("torch.")
    if device_name == "mps" and dtype == torch.float64:
        return DeviceProbe(device_name, dtype_name, False, "MPS does not support float64 tensors")
    if not _device_is_present(device_name):
        return DeviceProbe(device_name, dtype_name, False, _unavailable_reason(device_name))

    device = torch.device(device_name)
    try:
        time = torch.linspace(-1.0, 1.0, 3, device=device, dtype=dtype).reshape(-1, 1)
        time.requires_grad_(True)
        scale = torch.nn.Parameter(torch.tensor([0.5], device=device, dtype=dtype))
        position = torch.tanh(scale * time) + time.pow(3)
        velocity = torch.autograd.grad(
            position, time, grad_outputs=torch.ones_like(position), create_graph=True
        )[0]
        acceleration = torch.autograd.grad(
            velocity, time, grad_outputs=torch.ones_like(velocity), create_graph=True
        )[0]
        loss = position.square().mean() + velocity.square().mean() + acceleration.square().mean()
        loss.backward()
        optimiser = torch.optim.LBFGS([scale], lr=0.1, max_iter=1)

        def closure() -> torch.Tensor:
            optimiser.zero_grad(set_to_none=True)
            objective = (scale - 1.0).square().sum()
            objective.backward()
            return objective

        optimiser.step(closure)
        if device_name == "mps":
            torch.mps.synchronize()
    except (RuntimeError, NotImplementedError) as error:
        return DeviceProbe(device_name, dtype_name, False, str(error).splitlines()[0])
    return DeviceProbe(device_name, dtype_name, True, "higher-order autograd and L-BFGS probe passed")


def resolve_device(requested: str, dtype: torch.dtype) -> tuple[torch.device, DeviceProbe]:
    """Resolve ``auto|cpu|mps|cuda`` using availability and PINN probe.

    ``auto`` tries CUDA, then MPS, then CPU.  On an Apple-silicon Mac without
    CUDA, this means MPS is selected only when float32 and required operations
    pass the probe; otherwise CPU is chosen with the recorded reason.
    """

    if requested not in SUPPORTED_DEVICES:
        raise RuntimeConfigurationError(
            f"unsupported device '{requested}'; choose one of {SUPPORTED_DEVICES}"
        )
    candidates = ("cuda", "mps", "cpu") if requested == "auto" else (requested,)
    failures: list[str] = []
    for candidate in candidates:
        probe = probe_training_device(candidate, dtype)
        if probe.supported:
            return torch.device(candidate), probe
        failures.append(f"{candidate}: {probe.reason}")
    raise RuntimeConfigurationError(
        "no requested device can run this PINN; " + "; ".join(failures)
    )


def resolve_lbfgs_device(
    requested: str,
    adam_device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.device, DeviceProbe]:
    """Resolve L-BFGS backend; ``same`` avoids one unnecessary model transfer."""

    if requested == "same":
        return resolve_device(adam_device.type, dtype)
    return resolve_device(requested, dtype)


def synchronize(device: torch.device) -> None:
    """Wait for asynchronous accelerator work before a benchmark timestamp."""

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, CPU PyTorch, and available accelerator RNGs.

    Exact CPU/NumPy repeatability is expected for this project.  MPS kernels may
    still have backend-level nondeterminism, so same seed is a best-effort
    reproducibility guarantee rather than a bitwise promise on every macOS
    release.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
