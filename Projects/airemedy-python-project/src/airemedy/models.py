from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class Severity(StrEnum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFO = "INFO"


class Category(StrEnum):
    SECURITY = "security"
    DEPENDENCY = "dependency"
    LEGACY = "legacy"
    QUALITY = "quality"
    MIGRATION = "migration"


@dataclass
class Issue:
    id: str = ""
    severity: Severity = Severity.INFO
    category: Category = Category.QUALITY
    rule: str = ""
    title: str = ""
    description: str = ""
    file: str = ""
    line: int = 0
    snippet: str = ""
    fix_hint: str = ""
    source: str = ""
    confidence: float = 0.0

    def __post_init__(self) -> None:
        self.severity = Severity(self.severity)
        self.category = Category(self.category)


@dataclass
class Summary:
    total: int = 0
    critical: int = 0
    high: int = 0
    medium: int = 0
    low: int = 0
    security: int = 0
    dependency: int = 0
    legacy: int = 0
    quality: int = 0


@dataclass
class ToolStatus:
    semgrep: bool = False
    govulncheck: bool = False
    ruff: bool = False
    git: bool = False


@dataclass
class Report:
    schema_version: str = "1.0"
    generated_at: str = ""
    root: str = ""
    issues: list[Issue] = field(default_factory=list)
    summary: Summary = field(default_factory=Summary)
    tools: ToolStatus = field(default_factory=ToolStatus)


@dataclass
class Action:
    tool: str
    args: dict[str, str] = field(default_factory=dict)


@dataclass
class Plan:
    summary: str = ""
    risk: str = ""
    actions: list[Action] = field(default_factory=list)
    unified_diff: str = ""
    confidence: float = 0.0
    notes: str = ""


@dataclass
class Result:
    ok: bool = False
    duration_ms: int = 0
    output: str = ""
    command: str = ""


@dataclass
class ToolResult:
    tool: str
    ok: bool = False
    output: str = ""


@dataclass
class Remediation:
    issue: Issue
    plan: Plan = field(default_factory=Plan)
    tool_results: list[ToolResult] = field(default_factory=list)
    validation: Result = field(default_factory=Result)
    applied: bool = False
    generated_at: str = ""


@dataclass
class Module:
    name: str
    current: str
    update: str
    major_upgrade: bool


@dataclass
class MigrationReport:
    root: str
    modules: list[Module] = field(default_factory=list)
    command: str = ""
    notes: list[str] = field(default_factory=list)


def to_dict(value: Any) -> Any:
    if hasattr(value, "value"):
        return value.value
    if isinstance(value, list):
        return [to_dict(item) for item in value]
    if isinstance(value, dict):
        return {key: to_dict(item) for key, item in value.items()}
    if hasattr(value, "__dataclass_fields__"):
        return {key: to_dict(item) for key, item in asdict(value).items()}
    return value
