"""Multi-model analysis orchestration (Part 6)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import load_config
from .models import ModelRouter
from .storage import ResultStorage


@dataclass
class AnalysisResult:
    content_preview: str
    task_classification: str
    model_used: str
    analysis_text: str
    execution_time: float
    timestamp: str
    source_path: str | None = None


def analyze_content(
    content: str,
    config: dict | None = None,
    storage: ResultStorage | None = None,
    source_path: str | None = None,
) -> AnalysisResult:
    cfg = config or load_config()
    router = ModelRouter(cfg)
    routed = router.analyze(content)
    result = AnalysisResult(
        content_preview=content[:200],
        task_classification=routed["task_type"],
        model_used=routed["model"],
        analysis_text=routed["analysis"],
        execution_time=float(routed["execution_time"]),
        timestamp=datetime.now(timezone.utc).isoformat(),
        source_path=source_path,
    )
    if storage is not None:
        result_dir = storage.create_result_directory(prefix="content")
        storage.save_analysis(result_dir, asdict(result))
        storage.write_workflow_summary(
            result_dir,
            {
                "task_type": result.task_classification,
                "model": result.model_used,
                "execution_time": result.execution_time,
                "source_path": result.source_path,
                "success": True,
            },
        )
    return result


def _relevant_files(root: Path) -> list[Path]:
    patterns = ("README.md", "*.py", "*.yml", "*.yaml")
    files: list[Path] = []
    for pattern in patterns:
        files.extend(root.glob(pattern))
        files.extend(root.glob(f"**/{pattern}"))
    unique = []
    seen = set()
    for path in sorted(files):
        if path.is_file() and path not in seen and ".git" not in path.parts:
            seen.add(path)
            unique.append(path)
    return unique[:20]


def analyze_repository(
    root: str | Path = ".",
    config: dict | None = None,
    storage: ResultStorage | None = None,
) -> list[AnalysisResult]:
    cfg = config or load_config()
    store = storage or ResultStorage()
    results: list[AnalysisResult] = []
    for file_path in _relevant_files(Path(root)):
        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        results.append(
            analyze_content(
                content,
                config=cfg,
                storage=store,
                source_path=str(file_path),
            )
        )
    return results