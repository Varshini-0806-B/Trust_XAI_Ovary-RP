"""Centralized logging utilities for training, evaluation, and inference."""

from __future__ import annotations

import logging
from pathlib import Path
import platform
import sys

import torch

from utils.device import DeviceInfo


def setup_logger(
    name: str = "trust_xai_ovary",
    log_dir: str | Path | None = None,
    log_file: str = "trust_xai_ovary.log",
    level: str = "INFO",
) -> logging.Logger:
    """Configure a console + optional file logger without duplicate handlers."""
    logger = logging.getLogger(name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)
    logger.propagate = False

    if logger.handlers:
        logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(numeric_level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_dir is not None:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path / log_file, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def log_environment_summary(logger: logging.Logger, device_info: DeviceInfo) -> None:
    """Log verified runtime, PyTorch, and compute device information."""
    logger.info("OS: %s (%s)", platform.platform(), platform.machine())
    logger.info("Python: %s", sys.version.split()[0])
    logger.info("PyTorch: %s", torch.__version__)
    logger.info(
        "Compute device: %s | Name: %s | CUDA available: %s | CPU threads: %d",
        device_info.device_type,
        device_info.device_name,
        device_info.cuda_available,
        device_info.cpu_threads,
    )
