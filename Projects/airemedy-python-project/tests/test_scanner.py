from pathlib import Path

from airemedy.scanner import from_sarif, scan


def test_scan_finds_python_rules(tmp_path: Path) -> None:
    source = tmp_path / "sample.py"
    source.write_text("API_KEY = 'exposed-secret-value'\n# FIXME: replace this\nprint('debug')\n", encoding="utf-8")
    result = scan(source, include_ruff=False)
    assert {issue.rule for issue in result.issues} == {"hardcoded-secret", "legacy-marker"}
    assert result.summary.high == 1
    assert result.summary.legacy == 1


def test_scan_reports_python_syntax_error(tmp_path: Path) -> None:
    source = tmp_path / "broken.py"
    source.write_text("def broken(:\n    pass\n", encoding="utf-8")
    result = scan(source, include_ruff=False)
    assert result.issues[0].rule == "python-syntax-error"
    assert result.issues[0].line == 1


def test_sarif_parser_reads_rule_level_and_message(tmp_path: Path) -> None:
    sarif = tmp_path / "result.sarif"
    sarif.write_text('{"runs":[{"results":[{"ruleId":"TEST-1","level":"error","message":{"text":"bad code"},"locations":[{"physicalLocation":{"artifactLocation":{"uri":"x.py"},"region":{"startLine":4}}}]}]}]}', encoding="utf-8")
    issue = from_sarif(sarif)[0]
    assert issue.rule == "TEST-1"
    assert issue.description == "bad code"
    assert issue.line == 4
