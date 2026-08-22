from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from . import __version__, agent, analyzer, config, gitops, llm, metrics, patcher, report, scanner, server
from .models import Issue, Report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="airemedy-py", description="AI code modernization and security remediation")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("version")
    sub.add_parser("doctor")
    scan_parser = sub.add_parser("scan"); scan_parser.add_argument("root", nargs="?", default="."); scan_parser.add_argument("--semgrep", action="store_true"); scan_parser.add_argument("--govulncheck", action="store_true"); scan_parser.add_argument("--ruff", action="store_true"); scan_parser.add_argument("--sarif"); scan_parser.add_argument("--out")
    fix_parser = sub.add_parser("fix"); fix_parser.add_argument("root", nargs="?", default="."); fix_parser.add_argument("--issue", default="ISSUE-001"); fix_parser.add_argument("--apply", action="store_true")
    migrate_parser = sub.add_parser("migrate"); migrate_parser.add_argument("root", nargs="?", default="."); migrate_parser.add_argument("--out")
    serve_parser = sub.add_parser("serve"); serve_parser.add_argument("root", nargs="?", default="."); serve_parser.add_argument("--addr")
    git_parser = sub.add_parser("git"); git_parser.add_argument("root", nargs="?", default=".")
    return parser


def _load_report(path: Path) -> Report:
    data = json.loads(path.read_text(encoding="utf-8"))
    issues = [Issue(**item) for item in data.get("issues", [])]
    return Report(schema_version=data.get("schema_version", "1.0"), generated_at=data.get("generated_at", ""), root=data.get("root", ""), issues=issues)


def _provider(cfg: config.Config) -> llm.Provider:
    if cfg.llm_provider == "openai": return llm.OpenAI(cfg.openai_key, cfg.api_base_url, cfg.openai_model)
    if cfg.llm_provider == "anthropic": return llm.Anthropic(cfg.anthropic_key, "https://api.anthropic.com", cfg.anthropic_model)
    if cfg.llm_provider == "gemini": return llm.Gemini(cfg.gemini_key, cfg.gemini_base_url, cfg.gemini_model)
    return llm.Mock()


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    cfg = config.load()
    if args.command == "version": print("airemedy", __version__); return 0
    if args.command == "doctor":
        print("AIRemedy doctor")
        for name in ("git", "semgrep", "govulncheck", "ruff"):
            print(f"{name:<24} {shutil.which(name) is not None}")
        print(f"Python                    {shutil.which('python') is not None}")
        print(f"LLM provider: {cfg.llm_provider}")
        return 0
    if args.command == "scan":
        result = scanner.scan(args.root, cfg.max_file_bytes, args.semgrep, args.govulncheck, True)
        if args.sarif: result.issues.extend(scanner.from_sarif(args.sarif)); result.issues = scanner._dedupe_and_sort(result.issues); report.recalculate(result)
        target = Path(args.root).expanduser().resolve()
        output = Path(args.out) if args.out else (target / ".airemedy" / "report.json" if target.is_dir() else Path(str(target) + ".airemedy-report.json"))
        report.save(result, output); report.print_report(result); print(f"\nReport: {output}"); return 0
    if args.command == "fix":
        target = Path(args.root).expanduser().resolve(); root = target if target.is_dir() else target.parent; report_path = root / ".airemedy" / "report.json" if target.is_dir() else Path(str(target) + ".airemedy-report.json")
        loaded = _load_report(report_path); issue = next((item for item in loaded.issues if item.id.lower() == args.issue.lower()), None)
        if issue is None: raise SystemExit(f"issue {args.issue} not found; run scan first")
        remediation = agent.remediate(_provider(cfg), root, issue)
        print(f"\nAI plan: {remediation.plan.summary}\nRisk: {remediation.plan.risk} | Confidence: {remediation.plan.confidence:.0%}\nNotes: {remediation.plan.notes}")
        if not remediation.plan.unified_diff: print("\nNo patch was generated. Mock mode intentionally does not modify code."); return 0
        ok, output = patcher.check(root, remediation.plan.unified_diff)
        if not ok: raise SystemExit(f"patch check failed: {output}")
        if not args.apply: print("\nDry run only. Re-run with --apply to apply the validated patch."); return 0
        if input("Apply patch? type YES: ") != "YES": print("Cancelled"); return 0
        ok, output = patcher.apply(root, remediation.plan.unified_diff)
        if not ok: raise SystemExit(output)
        metrics.Store(root / ".airemedy" / "events.jsonl").add(metrics.Event("remediation_applied", issue.id, success=True)); print("Patch applied successfully."); return 0
    if args.command == "migrate":
        result = analyzer.migrate(args.root); target = Path(args.out) if args.out else Path(args.root) / ".airemedy" / "migration.json"; analyzer.save(result, target); print(f"Dependency entries found: {len(result.modules)}\nReport: {target}"); return 0
    if args.command == "serve":
        target = Path(args.root); server.serve(args.addr or cfg.server_addr, target / ".airemedy" / "report.json"); return 0
    if args.command == "git":
        if not gitops.is_repo(args.root): raise SystemExit(f"not a git repository: {args.root}")
        status, _ = gitops.status(args.root); diff, _ = gitops.diff(args.root); print("STATUS\n", status, "\nDIFF\n", diff); return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
