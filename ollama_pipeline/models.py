"""Model operations and routing (Parts 3–4)."""

from __future__ import annotations

import functools
import json
import logging
import os
import subprocess
import time
import urllib.error
import urllib.request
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


def _ollama_base_url() -> str:
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").strip()
    if not host.startswith("http"):
        host = f"http://{host}"
    return host.rstrip("/")


def _generate_via_api(
    model: str, prompt: str, timeout: int, *, num_predict: int | None = None
) -> str:
    options: dict[str, Any] = {"temperature": 0.3}
    if num_predict is not None:
        options["num_predict"] = num_predict
    elif os.environ.get("OLLAMA_NUM_PREDICT"):
        options["num_predict"] = int(os.environ["OLLAMA_NUM_PREDICT"])
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": options,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{_ollama_base_url()}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8", errors="replace"))
    text = (body.get("response") or "").strip()
    if not text:
        raise OllamaError("Empty response from Ollama API", model)
    return text


@timed_operation
def run_model_query(
    model: str, prompt: str, timeout: int = 60, *, num_predict: int | None = None
) -> str:
    start = time.time()
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            text = _generate_via_api(
                model, prompt, timeout=timeout, num_predict=num_predict
            )
            duration = time.time() - start
            print(f"Model {model} responded in {duration:.1f}s (API, attempt {attempt})")
            return text
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OllamaError) as exc:
            last_error = exc
            print(f"Ollama API attempt {attempt} failed: {exc}")
            time.sleep(min(2 * attempt, 6))

    # Last resort: CLI (local dev only; avoid in CI when possible)
    try:
        result = subprocess.run(
            ["ollama", "run", model, prompt],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
            env={**os.environ, "OLLAMA_HOST": _ollama_base_url().replace("http://", "")},
        )
        duration = time.time() - start
        print(f"Model {model} responded in {duration:.1f}s (CLI fallback)")
        return result.stdout.strip()
    except subprocess.TimeoutExpired as exc:
        raise OllamaError(f"Query timed out after {timeout}s", model, timeout) from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or str(last_error) or "unknown error")[:500]
        raise OllamaError(f"Query failed: {detail}", model) from exc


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
        result = run_model_query(
            self.classifier,
            prompt,
            timeout=min(30, self.max_time),
            num_predict=32,
        )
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
        analysis_text = run_model_query(
            model, prompt, timeout=self.max_time, num_predict=200
        )
        elapsed = time.time() - started
        return {
            "task_type": task_type,
            "model": model,
            "analysis": analysis_text,
            "execution_time": round(elapsed, 2),
        }