from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from .models import MigrationReport, Module, to_dict


def _major(version: str) -> str:
    match = re.search(r"(\d+)", version.lstrip("v"))
    return match.group(1) if match else ""


def migrate(root: str | Path) -> MigrationReport:
    base = Path(root).resolve()
    report = MigrationReport(root=str(base), command="python dependency metadata")
    files = [base / "pyproject.toml", base / "requirements.txt", base / "requirements-dev.txt"]
    requirements: list[tuple[str, str]] = []
    for path in files:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith(("#", "-", "[")):
                continue
            match = re.match(r"([A-Za-z0-9_.-]+)\s*(?:==|>=|~=)\s*([0-9][^,; ]*)", line)
            if match:
                requirements.append(match.groups())
    for name, version in requirements:
        report.modules.append(Module(name=name, current=version, update=version, major_upgrade=False))
    if not requirements:
        report.notes.append("No pinned Python dependencies were found in pyproject.toml or requirements files.")
    report.notes.extend(["Use pip list --outdated, uv, or a dependency bot to discover available updates.", "Review major-version changes manually before automated migration.", "Run tests and static analysis after every dependency update."])
    return report


def save(report: MigrationReport, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(to_dict(report), indent=2) + "\n", encoding="utf-8")
