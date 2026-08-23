from __future__ import annotations

import json
from pathlib import Path

from .models import Report, Summary, to_dict


def save(report: Report, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(to_dict(report), indent=2) + "\n", encoding="utf-8")


def recalculate(report: Report) -> None:
    summary = Summary(total=len(report.issues))
    for issue in report.issues:
        severity_name = issue.severity.value.lower()
        category_name = issue.category.value
        if hasattr(summary, severity_name):
            setattr(summary, severity_name, getattr(summary, severity_name) + 1)
        if hasattr(summary, category_name):
            setattr(summary, category_name, getattr(summary, category_name) + 1)
    report.summary = summary


def print_report(report: Report) -> None:
    print("\nAIRemedy Security & Modernization Scan")
    print("=" * 42)
    print(f"Repository: {report.root}")
    s = report.summary
    print(f"Issues: {s.total} | Critical: {s.critical} | High: {s.high} | Medium: {s.medium} | Low: {s.low}\n")
    for issue in report.issues:
        snippet = " ".join(issue.snippet.strip().splitlines()) or "-"
        print(f"{issue.severity.value:<8} {issue.category.value:<10} {issue.title:<28} {issue.file or '-'}:{issue.line or '-'} | {snippet}")
    print(f"\nOptional tools: semgrep={report.tools.semgrep} govulncheck={report.tools.govulncheck} ruff={report.tools.ruff} git={report.tools.git}")
