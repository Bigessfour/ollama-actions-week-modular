#!/usr/bin/env python3
"""Quick validation of config and model availability."""

from ollama_pipeline.config import load_config
from ollama_pipeline.models import is_model_available

if __name__ == "__main__":
    config = load_config()
    default_model = config["models"]["default"]
    print(f"Default model: {default_model}")
    print(f"Available: {is_model_available(default_model)}")