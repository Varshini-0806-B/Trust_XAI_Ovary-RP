"""Configuration and filesystem I/O helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    """Return the root directory of Trust_XAI_Ovary_2."""
    return Path(__file__).resolve().parent.parent


def ensure_dir(path: str | Path) -> Path:
    """Create directory if it does not exist and return it as a Path."""
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def resolve_project_path(relative_or_abs: str | Path, project_root: Path | None = None) -> Path:
    """Resolve a path relative to project root if not already absolute."""
    path = Path(relative_or_abs)
    if path.is_absolute():
        return path
    root = project_root or get_project_root()
    return (root / path).resolve()


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration file, defaulting to config/default.yaml."""
    if config_path is None:
        resolved = get_project_root() / "config" / "default.yaml"
    else:
        resolved = Path(config_path)

    if not resolved.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML config: {resolved}")
    return data


def save_json(payload: dict[str, Any] | list[Any], output_path: str | Path) -> Path:
    """Persist JSON data with UTF-8 encoding and readable indentation."""
    path = Path(output_path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return path


def load_json(input_path: str | Path) -> Any:
    """Read JSON data from disk."""
    path = Path(input_path)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
