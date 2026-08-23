import json

from airemedy.metrics import Event, Store


def test_metrics_are_jsonl(tmp_path) -> None:
    path = tmp_path / ".airemedy" / "events.jsonl"
    Store(path).add(Event("scan", success=True))
    value = json.loads(path.read_text(encoding="utf-8"))
    assert value["event"] == "scan"
    assert value["success"] is True
