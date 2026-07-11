#!/usr/bin/env python3
"""Historical trend report from workflow_summary.json files (Part 7)."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


def parse_workflow_summaries(results_dir: str = "results") -> list[dict]:
    summaries: list[dict] = []
    for summary_file in Path(results_dir).rglob("workflow_summary.json"):
        with summary_file.open(encoding="utf-8") as handle:
            summaries.append(json.load(handle))
    return sorted(summaries, key=lambda item: item.get("timestamp", ""), reverse=True)


def calculate_trends(summaries: list[dict]) -> dict:
    if len(summaries) < 2:
        return {"status": "insufficient_data", "run_count": len(summaries)}

    recent = summaries[:10]
    success = sum(1 for item in recent if item.get("success", True))
    times = [float(item.get("execution_time", 0)) for item in recent if item.get("execution_time")]
    avg_time = sum(times) / len(times) if times else 0
    models = Counter(item.get("model", "unknown") for item in recent)
    tasks = Counter(item.get("task_type", "unknown") for item in recent)
    trend = "stable"
    if len(times) >= 2:
        trend = "improving" if times[0] <= times[-1] else "declining"

    return {
        "status": "ok",
        "run_count": len(summaries),
        "recent_runs": len(recent),
        "success_rate": round(success / len(recent), 2),
        "avg_response_time": round(avg_time, 2),
        "model_usage": dict(models),
        "task_usage": dict(tasks),
        "timing_trend": trend,
    }


def trend_emoji(trend: str) -> str:
    return {"improving": "📈", "declining": "📉", "stable": "➡️"}.get(trend, "➡️")


def generate_markdown_report(summaries: list[dict], trends: dict) -> str:
    lines = [
        "# Historical Analysis Report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Total runs analyzed: {len(summaries)}",
        "",
        "## Executive summary",
        "",
    ]
    if trends.get("status") == "insufficient_data":
        lines.append("Fewer than 2 runs available — partial report only. More workflow runs needed.")
        return "\n".join(lines)

    lines.extend(
        [
            f"- Success rate (recent): **{trends['success_rate'] * 100:.0f}%**",
            f"- Average response time: **{trends['avg_response_time']}s** {trend_emoji(trends['timing_trend'])}",
            "",
            "## Trends",
            "",
            "| Metric | Value | Trend |",
            "|--------|-------|-------|",
            f"| Success rate | {trends['success_rate'] * 100:.0f}% | ➡️ |",
            f"| Avg response time | {trends['avg_response_time']}s | {trend_emoji(trends['timing_trend'])} |",
            "",
            "## Model usage",
            "",
            "| Model | Runs |",
            "|-------|------|",
        ]
    )
    for model, count in trends.get("model_usage", {}).items():
        lines.append(f"| {model} | {count} |")
    lines.extend(["", "## Task types analyzed", ""])
    for task, count in trends.get("task_usage", {}).items():
        lines.append(f"- {task}: {count}")
    lines.extend(["", "## Recommendations", "", "- Keep classifier on a small fast model.", "- Review declining timing trends for runner or model changes.", ""])
    return "\n".join(lines)


def main() -> int:
    results_dir = sys.argv[1] if len(sys.argv) > 1 else "results"
    summaries = parse_workflow_summaries(results_dir)
    trends = calculate_trends(summaries)
    report = generate_markdown_report(summaries, trends)
    out = Path("historical_report.md")
    out.write_text(report, encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())