"""Device selection and CPU/GPU execution utilities."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

import torch


@dataclass(frozen=True)
class DeviceInfo:
    """Structured summary of the active PyTorch compute device."""

    device: torch.device
    device_type: str
    device_name: str
    cuda_available: bool
    cpu_threads: int
    cuda_device_count: int


def configure_cpu_execution(num_threads: int | None = None) -> int:
    """Configure PyTorch intra-op CPU threads to avoid oversubscription.

    Args:
        num_threads: Explicit thread count. If None, uses half of logical CPUs
            (minimum 1, capped at 8) for stable CPU training throughput.

    Returns:
        Configured number of intra-op threads.
    """
    logical_cpus = os.cpu_count() or 1
    if num_threads is None:
        target_threads = max(1, min(8, logical_cpus // 2 if logical_cpus > 2 else logical_cpus))
    else:
        target_threads = max(1, min(logical_cpus, int(num_threads)))

    torch.set_num_threads(target_threads)
    return target_threads


def get_device(preferred: str = "auto", cpu_threads: int | None = None) -> torch.device:
    """Select the compute device cleanly, falling back to CPU when CUDA is unavailable.

    Args:
        preferred: One of "auto", "cpu", or "cuda".
        cpu_threads: Optional CPU thread count when running on CPU.

    Returns:
        Configured torch.device instance.
    """
    choice = preferred.strip().lower()
    if choice not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Unsupported device preference '{preferred}'. Use 'auto', 'cpu', or 'cuda'.")

    cuda_ok = torch.cuda.is_available()
    if choice == "cuda" and not cuda_ok:
        # Graceful fallback rather than crashing on CPU-only workstations
        choice = "cpu"
    elif choice == "auto":
        choice = "cuda" if cuda_ok else "cpu"

    if choice == "cpu":
        configure_cpu_execution(cpu_threads)
        return torch.device("cpu")

    return torch.device("cuda")


def inspect_device(preferred: str = "auto", cpu_threads: int | None = None) -> DeviceInfo:
    """Return detailed device metadata for logging and diagnostics."""
    device = get_device(preferred=preferred, cpu_threads=cpu_threads)
    cuda_ok = torch.cuda.is_available()
    cuda_count = torch.cuda.device_count() if cuda_ok else 0

    if device.type == "cuda":
        device_name = torch.cuda.get_device_name(device)
    else:
        device_name = f"CPU ({os.cpu_count() or 1} logical cores)"

    return DeviceInfo(
        device=device,
        device_type=device.type,
        device_name=device_name,
        cuda_available=cuda_ok,
        cpu_threads=torch.get_num_threads(),
        cuda_device_count=cuda_count,
    )


def move_to_device(data: Any, device: torch.device) -> Any:
    """Recursively move tensors inside nested dicts/lists/tuples to target device."""
    if isinstance(data, torch.Tensor):
        return data.to(device)
    if isinstance(data, dict):
        return {k: move_to_device(v, device) for k, v in data.items()}
    if isinstance(data, list):
        return [move_to_device(v, device) for v in data]
    if isinstance(data, tuple):
        return tuple(move_to_device(v, device) for v in data)
    return data
