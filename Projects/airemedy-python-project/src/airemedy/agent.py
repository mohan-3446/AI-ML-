from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from . import llm, validator
from .models import Issue, Remediation, ToolResult


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "\n...[truncated]"


def execute_tool(root: str | Path, action: llm.Action) -> ToolResult:
    base = Path(root)
    if action.tool == "read_file":
        try:
            return ToolResult(action.tool, True, _truncate((base / action.args["path"]).read_text(encoding="utf-8"), 6000))
        except OSError as error:
            return ToolResult(action.tool, False, str(error))
    if action.tool == "search_code":
        return ToolResult(action.tool, True, f"search tool available in local scanner; query={action.args.get('query', '')}")
    if action.tool == "run_tests":
        result = validator.validate(base)
        return ToolResult(action.tool, result.ok, result.output)
    if action.tool == "run_build":
        result = validator.build(base)
        return ToolResult(action.tool, result.ok, result.output)
    if action.tool == "git_diff":
        return ToolResult(action.tool, True, "git diff is intentionally read-only in agent mode")
    return ToolResult(action.tool, False, "unknown or disabled tool")


def remediate(provider: llm.Provider, root: str | Path, issue: Issue, max_retries: int = 2) -> Remediation:
    base = Path(root)
    context = _truncate((base / issue.file).read_text(encoding="utf-8"), 12000)
    result = Remediation(issue=issue, generated_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"))
    for attempt in range(max(1, max_retries)):
        prompt = {"title": issue.title, "description": issue.description, "file": issue.file, "snippet": issue.snippet, "fix_hint": issue.fix_hint, "repository_context": context}
        result.plan = provider.generate_plan(prompt)
        result.tool_results.extend(execute_tool(base, action) for action in result.plan.actions)
        if not result.plan.unified_diff:
            result.validation = validator.validate(base)
            return result
        result.validation = validator.validate_patch(base, result.plan.unified_diff)
        if result.validation.ok:
            return result
        if attempt + 1 < max(1, max_retries):
            context += "\nVALIDATION FAILED:\n" + result.validation.output
    return result
