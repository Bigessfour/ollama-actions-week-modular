"""Git and directory operations (Part 5)."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def run_git_command(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def checkout_results_branch(branch: str = "results") -> None:
    status = run_git_command(["rev-parse", "--verify", branch])
    if status.returncode != 0:
        run_git_command(["checkout", "-b", branch])
    else:
        run_git_command(["checkout", branch])


def commit_results(result_dir: Path, metadata: dict[str, Any], message: str | None = None) -> None:
    run_git_command(["add", str(result_dir)])
    commit_msg = message or f"Add analysis results {result_dir.name}"
    meta_path = result_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    run_git_command(["add", str(meta_path)])
    run_git_command(["commit", "-m", commit_msg])


class DirectoryManager:
    def __init__(self, base_dir: str | Path = "results"):
        self.base_dir = Path(base_dir)

    def create_timestamped_directory(self, prefix: str = "run") -> Path:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = self.base_dir / f"{prefix}-{stamp}"
        path.mkdir(parents=True, exist_ok=True)
        return path


class ResultStorage:
    def __init__(self, base_dir: str | Path = "results"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.directories = DirectoryManager(self.base_dir)
        self._pending_dirs: list[Path] = []

    def create_result_directory(self, prefix: str = "analysis") -> Path:
        path = self.directories.create_timestamped_directory(prefix=prefix)
        self._pending_dirs.append(path)
        return path

    def save_analysis(self, result_dir: Path, payload: dict[str, Any]) -> Path:
        out = result_dir / "analysis.json"
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    def write_workflow_summary(self, result_dir: Path, summary: dict[str, Any]) -> Path:
        out = result_dir / "workflow_summary.json"
        summary.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return out

    def commit_all(self, metadata: dict[str, Any] | None = None) -> None:
        for directory in self._pending_dirs:
            commit_results(directory, metadata or {}, message=f"Results {directory.name}")
        self._pending_dirs.clear()