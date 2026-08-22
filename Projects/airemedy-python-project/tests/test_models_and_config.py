from airemedy.config import load
from airemedy.models import Issue, Report, to_dict
from airemedy.report import recalculate


def test_report_contract_uses_go_compatible_keys(monkeypatch) -> None:
    monkeypatch.delenv("AIREMEDY_MAX_FILE_BYTES", raising=False)
    result = Report(issues=[Issue(severity="HIGH", category="security")])
    recalculate(result)
    value = to_dict(result)
    assert value["schema_version"] == "1.0"
    assert value["issues"][0]["severity"] == "HIGH"
    assert value["summary"]["security"] == 1
    assert load().max_file_bytes == 200000
