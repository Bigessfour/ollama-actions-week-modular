"""Configuration loading (Part 2)."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

DEFAULT_CONFIG: dict[str, Any] = {
    "models": {"default": "llama3.2:1b", "classifier": "llama3.2:1b"},
    "model_assignments": {},
    "prompts": {},
    "thresholds": {"max_response_time": 60, "min_response_length": 50},
    "cache": {"models_path": "~/.ollama", "key_version": "v1"},
}


def _deep_merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _validate(config: dict) -> None:
    if "models" not in config or "default" not in config["models"]:
        raise ValueError("config must include models.default")
    if "thresholds" not in config:
        raise ValueError("config must include thresholds")


def load_config(path: str = "config.yaml") -> dict[str, Any]:
    """Load configuration from YAML with defaults and env overrides."""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML required: pip install pyyaml") from exc

    config = copy.deepcopy(DEFAULT_CONFIG)
    config_path = Path(path)
    if config_path.exists():
        with config_path.open(encoding="utf-8") as handle:
            file_config = yaml.safe_load(handle) or {}
        config = _deep_merge(config, file_config)

    _validate(config)

    if os.getenv("OLLAMA_MODEL"):
        config["models"]["default"] = os.environ["OLLAMA_MODEL"]
    if os.getenv("OLLAMA_TIMEOUT"):
        config["thresholds"]["max_response_time"] = int(os.environ["OLLAMA_TIMEOUT"])

    return config