"""Configuration management for Agent-MoE."""

from pathlib import Path
from typing import Any
import yaml


CONFIG_DIR = Path(__file__).parent


def load_config(name: str) -> dict[str, Any]:
    """Load a YAML configuration file by name.

    Args:
        name: Configuration file name (without .yaml extension)

    Returns:
        Configuration dictionary
    """
    config_path = CONFIG_DIR / f"{name}.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "r") as f:
        return yaml.safe_load(f)


__all__ = ["load_config", "CONFIG_DIR"]
