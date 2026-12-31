"""Smoke tests for environment dependencies, configuration, device, and utilities."""

from __future__ import annotations

import importlib
from pathlib import Path
import tempfile

import numpy as np
import torch

from utils.device import get_device, inspect_device, move_to_device
from utils.io_utils import get_project_root, load_config, load_json, save_json
from utils.logging_utils import log_environment_summary, setup_logger
from utils.reproducibility import set_seed


REQUIRED_MODULES = [
    "torch",
    "torchvision",
    "cv2",
    "albumentations",
    "timm",
    "numpy",
    "pandas",
    "sklearn",
    "matplotlib",
    "streamlit",
    "shap",
    "pytorch_grad_cam",
    "PIL",
    "yaml",
]


def test_required_packages_importable() -> None:
    """Verify all required ML, XAI, and UI packages can be imported."""
    for module_name in REQUIRED_MODULES:
        mod = importlib.import_module(module_name)
        assert mod is not None


def test_config_loads_and_matches_structure() -> None:
    """Verify default YAML config loads with expected top-level sections."""
    cfg = load_config()
    for section in ("project", "device", "paths", "data", "model", "training", "uncertainty", "explainability"):
        assert section in cfg
    assert cfg["project"]["seed"] == 42


def test_device_selection_cpu_fallback() -> None:
    """Verify device selection returns valid device and moves tensors cleanly."""
    info = inspect_device(preferred="auto")
    device = get_device(preferred="cpu", cpu_threads=2)
    assert device.type == "cpu"
    assert info.device_type in {"cpu", "cuda"}

    sample = {"image": torch.zeros((1, 3, 8, 8)), "label": [torch.tensor(1)]}
    moved = move_to_device(sample, device)
    assert moved["image"].device == device
    assert moved["label"][0].device == device


def test_reproducibility_seed() -> None:
    """Verify set_seed produces identical random tensors and arrays."""
    set_seed(123, deterministic=True)
    a_np = np.random.rand(4)
    a_torch = torch.rand(4)

    set_seed(123, deterministic=True)
    b_np = np.random.rand(4)
    b_torch = torch.rand(4)

    assert np.allclose(a_np, b_np)
    assert torch.allclose(a_torch, b_torch)


def test_logging_and_json_io() -> None:
    """Verify logger writes to disk and JSON roundtrip works."""
    root = get_project_root()
    assert root.name == "Trust_XAI_Ovary_2"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        logger = setup_logger("test_logger", log_dir=tmp_path, log_file="test.log")
        info = inspect_device("cpu")
        log_environment_summary(logger, info)
        for handler in list(logger.handlers):
            handler.flush()
            handler.close()
            logger.removeHandler(handler)

        log_text = (tmp_path / "test.log").read_text(encoding="utf-8")
        assert "PyTorch:" in log_text

        json_path = save_json({"status": "ok"}, tmp_path / "sample.json")
        assert load_json(json_path) == {"status": "ok"}
