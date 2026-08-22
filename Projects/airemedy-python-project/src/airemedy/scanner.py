from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import Category, Issue, Report, Severity, ToolStatus
from .report import recalculate

SKIP_NAMES = {".git", ".airemedy", "node_modules", "vendor", "dist", "build", ".venv", "venv"}
SUPPORTED_EXTENSIONS = {".go", ".py", ".js", ".ts", ".tsx", ".java", ".sql"}
SEVERITY_RANK = {Severity.CRITICAL: 5, Severity.HIGH: 4, Severity.MEDIUM: 3, Severity.LOW: 2, Severity.INFO: 1}

PATTERNS = [
    (re.compile(r"(?i)(password|passwd|secret|api[_-]?key|token)\s*[:=]\s*[\"'][^\"']{6,}[\"']"), Severity.HIGH, Category.SECURITY, "hardcoded-secret", "Hardcoded credential detected", "A credential-like value appears directly in source code.", "Move the secret to environment/configuration management and rotate the exposed credential."),
    (re.compile(r"(?i)(SELECT|UPDATE|DELETE|INSERT)[^\n]*(\+|fmt\.Sprintf|%s)"), Severity.HIGH, Category.SECURITY, "sql-injection", "Possible SQL injection", "SQL is constructed with string interpolation or concatenation.", "Use parameterized queries and pass user-controlled values as parameters."),
    (re.compile(r"(?i)TODO|FIXME|deprecated"), Severity.MEDIUM, Category.LEGACY, "legacy-marker", "Legacy/debt marker", "The source contains a marker commonly used for unfinished or legacy code.", "Review the code path and replace the marker with a tracked implementation or migration task."),
    (re.compile(r"(?i)fmt\.Print(ln|f)?\("), Severity.LOW, Category.QUALITY, "debug-print", "Debug print in application code", "Direct console output may leak implementation details and makes production logging inconsistent.", "Use structured logging with appropriate levels."),
    (re.compile(r"(?i)eval\(|exec\(|os\.system\("), Severity.HIGH, Category.SECURITY, "dangerous-exec", "Potential command/code execution", "Dynamic command or code execution can become an injection vulnerability.", "Avoid dynamic execution; use allowlisted arguments and safe APIs."),
]


def command_exists(name: str) -> bool:
    return shutil.which(name) is not None


def ruff_command() -> list[str] | None:
    if command_exists("ruff"):
        return ["ruff"]
    for name in ("python", "python3", "py"):
        if not command_exists(name):
            continue
        prefix = [name, "-3", "-m", "ruff"] if name == "py" else [name, "-m", "ruff"]
        try:
            subprocess.run([*prefix, "--version"], check=True, capture_output=True)
            return prefix
        except (OSError, subprocess.SubprocessError):
            pass
    return None


def ruff_available() -> bool:
    return ruff_command() is not None


def _trim(text: str) -> str:
    text = text.strip()
    return text if len(text) <= 220 else text[:220] + "..."


def _pattern_scan(relative: str, content: str) -> list[Issue]:
    issues: list[Issue] = []
    for line_number, line in enumerate(content.splitlines(), 1):
        for pattern, severity, category, rule, title, description, fix_hint in PATTERNS:
            if pattern.search(line):
                issues.append(Issue(severity=severity, category=category, rule=rule, title=title, description=description, file=relative, line=line_number, snippet=_trim(line), fix_hint=fix_hint, source="builtin-pattern", confidence=0.78))
    return issues


def _python_syntax_scan(path: Path, relative: str) -> list[Issue]:
    try:
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
    except (SyntaxError, UnicodeDecodeError) as error:
        line = getattr(error, "lineno", 0) or 0
        message = getattr(error, "msg", "Python syntax error")
        return [Issue(severity=Severity.HIGH, category=Category.QUALITY, rule="python-syntax-error", title="Python syntax error", description=message, file=relative, line=line, snippet=str(error), fix_hint="Fix the reported Python syntax error before running the file.", source="python-compiler", confidence=1.0)]
    return []


def _run_json(command: list[str], cwd: Path | None = None) -> Any:
    try:
        result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)
        return json.loads(result.stdout or result.stderr)
    except (OSError, json.JSONDecodeError):
        return None


def _run_ruff(root: Path) -> list[Issue]:
    command = ruff_command()
    if not command:
        return []
    data = _run_json([*command, "check", "--select", "E4,E7,E9,F,N,B", "--output-format", "json", "--no-cache", str(root)])
    if not isinstance(data, list):
        return []
    issues: list[Issue] = []
    for finding in data:
        filename = Path(str(finding.get("filename", "")))
        try:
            relative = filename.relative_to(root.parent)
        except ValueError:
            relative = filename
        row = int(finding.get("location", {}).get("row", 0))
        snippet = ""
        try:
            lines = filename.read_text(encoding="utf-8").splitlines()
            if 0 < row <= len(lines):
                snippet = _trim(lines[row - 1])
        except (OSError, UnicodeDecodeError):
            pass
        code = str(finding.get("code", ""))
        issues.append(Issue(severity=Severity.MEDIUM, category=Category.QUALITY, rule=code, title=f"Ruff {code}", description=str(finding.get("message", "")), file=str(relative), line=row, snippet=snippet, fix_hint="Review and fix the Ruff finding.", source="ruff", confidence=0.95))
    return issues


def _run_semgrep(root: Path) -> list[Issue]:
    data = _run_json(["semgrep", "--json", "--config", "auto", str(root)])
    if not isinstance(data, dict):
        return []
    issues: list[Issue] = []
    for finding in data.get("results", []):
        extra = finding.get("extra", {})
        severity = Severity.HIGH if str(extra.get("severity", "")).upper() == "ERROR" else Severity.MEDIUM
        issues.append(Issue(severity=severity, category=Category.SECURITY, rule=str(finding.get("check_id", "")), title=str(finding.get("check_id", "")), description=str(extra.get("message", "")), file=str(finding.get("path", "")), line=int(finding.get("start", {}).get("line", 0)), source="semgrep", confidence=0.9))
    return issues


def _run_govulncheck(root: Path) -> list[Issue]:
    if not command_exists("govulncheck"):
        return []
    try:
        result = subprocess.run(["govulncheck", "-json", "./..."], cwd=root, capture_output=True, text=True, check=False)
    except OSError:
        return []
    issues: list[Issue] = []
    for line in result.stdout.splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "finding" in value:
            issues.append(Issue(severity=Severity.HIGH, category=Category.DEPENDENCY, rule="govulncheck", title="Go vulnerability finding", description=str(value), source="govulncheck", confidence=0.98))
    return issues


def from_sarif(path: str | Path) -> list[Issue]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("invalid SARIF") from error
    issues: list[Issue] = []
    for run in data.get("runs", []):
        for result in run.get("results", []):
            level = str(result.get("level", ""))
            location = (result.get("locations") or [{}])[0].get("physicalLocation", {})
            artifact = location.get("artifactLocation", {})
            region = location.get("region", {})
            message = result.get("message", {})
            text = message.get("text", "") if isinstance(message, dict) else str(message)
            severity = Severity.HIGH if level.lower() == "error" else Severity.MEDIUM
            issues.append(Issue(severity=severity, category=Category.SECURITY, rule=str(result.get("ruleId", "")), title=str(result.get("ruleId", "")), description=text, file=str(artifact.get("uri", "")), line=int(region.get("startLine", 0)), source="sarif", confidence=0.95))
    return issues


def _dedupe_and_sort(issues: list[Issue]) -> list[Issue]:
    unique: dict[tuple[str, int, str], Issue] = {}
    for issue in issues:
        unique.setdefault((issue.file, issue.line, issue.rule), issue)
    result = sorted(unique.values(), key=lambda issue: -SEVERITY_RANK[issue.severity])
    for index, issue in enumerate(result, 1):
        issue.id = f"ISSUE-{index:03d}"
    return result


def scan(root: str | Path, max_file_bytes: int = 200000, include_semgrep: bool = False, include_govulncheck: bool = False, include_ruff: bool = True) -> Report:
    target = Path(root).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(target)
    single_file = target.is_file()
    scan_root = target if target.is_dir() else target.parent
    tools = ToolStatus(semgrep=command_exists("semgrep"), govulncheck=command_exists("govulncheck"), ruff=ruff_available(), git=command_exists("git"))
    issues: list[Issue] = []
    files = [target] if single_file else (path for path in target.rglob("*"))
    for path in files:
        if not path.is_file() or any(part in SKIP_NAMES for part in path.parts) or path.stat().st_size > max_file_bytes:
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS and path.name != "go.mod":
            continue
        relative = path.name if single_file else str(path.relative_to(scan_root))
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        issues.extend(_pattern_scan(relative, content))
        if path.suffix.lower() == ".py":
            issues.extend(_python_syntax_scan(path, relative))
    if include_semgrep and tools.semgrep:
        issues.extend(_run_semgrep(scan_root))
    if include_govulncheck and tools.govulncheck:
        issues.extend(_run_govulncheck(scan_root))
    if include_ruff and tools.ruff:
        issues.extend(_run_ruff(target))
    report = Report(generated_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), root=str(target), issues=_dedupe_and_sort(issues), tools=tools)
    recalculate(report)
    return report
