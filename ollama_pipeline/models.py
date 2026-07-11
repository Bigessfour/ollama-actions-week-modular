"""Model operations and routing (Parts 3–4)."""

from __future__ import annotations

import functools
import logging
import subprocess
import time
from typing import Any, Callable, TypeVar

logger = logging.getLogger(__name__)
F = TypeVar("F", bound=Callable[..., Any])


class OllamaError(Exception):
    def __init__(self, message: str, model: str | None = None, timeout: int | None = None):
        super().__init__(message)
        self.model = model
        self.timeout = timeout


def timed_operation(func: F) -> F:
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        try:
            return func(*args, **kwargs)
        finally:
            logger.info("%s completed in %.2fs", func.__name__, time.time() - start)

    return wrapper  # type: ignore[return-value]


def is_model_available(model: str) -> bool:
    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return result.returncode == 0 and model in result.stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def ensure_model(model: str) -> None:
    if is_model_available(model):
        return
    subprocess.run(["ollama", "pull", model], check=True, timeout=600)


@timed_operation
def run_model_query(model: str, prompt: str, timeout: int = 60) -> str:
    start = time.time()
    try:
        result = subprocess.run(
            ["ollama", "run", model, prompt],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        )
        duration = time.time() - start
        print(f"Model {model} responded in {duration:.1f}s")
        return result.stdout.strip()
    except subprocess.TimeoutExpired as exc:
        raise OllamaError(f"Query timed out after {timeout}s", model, timeout) from exc
    except subprocess.CalledProcessError as exc:
        raise OllamaError(f"Query failed: {exc.stderr}", model) from exc


class ModelRouter:
    def __init__(self, config: dict):
        self.config = config
        self.assignments = config.get("model_assignments", {})
        self.classifier = config.get("models", {}).get("classifier", "llama3.2:1b")
        self.prompts = config.get("prompts", {})
        self.max_time = int(config.get("thresholds", {}).get("max_response_time", 60))

    def classify_task(self, content: str) -> str:
        prompt = self.prompts.get(
            "classify",
            "Classify as: code_review, documentation, or bug_analysis",
        )
        prompt = f"{prompt}\n\nContent:\n{content[:500]}"
        result = run_model_query(self.classifier, prompt, timeout=min(30, self.max_time))
        lowered = result.lower()
        for task_type in ("code_review", "documentation", "bug_analysis"):
            if task_type in lowered:
                print(f"Classified as: {task_type}")
                return task_type
        print("Classification unclear, defaulting to documentation")
        return "documentation"

    def select_model(self, task_type: str) -> str:
        model = self.assignments.get(
            task_type,
            self.config.get("models", {}).get("default", "llama3.2:1b"),
        )
        print(f"Selected model {model} for {task_type}")
        return model

    def analyze(self, content: str) -> dict[str, Any]:
        started = time.time()
        task_type = self.classify_task(content)
        model = self.select_model(task_type)
        prompt_template = self.prompts.get(task_type, "Analyze the following content.")
        prompt = f"{prompt_template}\n\nContent:\n{content[:4000]}"
        analysis_text = run_model_query(model, prompt, timeout=self.max_time)
        elapsed = time.time() - started
        return {
            "task_type": task_type,
            "model": model,
            "analysis": analysis_text,
            "execution_time": round(elapsed, 2),
        }