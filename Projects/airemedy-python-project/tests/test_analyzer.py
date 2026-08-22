from pathlib import Path

from airemedy.analyzer import migrate


def test_migrate_reads_python_requirements(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text("requests==2.31.0\npytest>=8.0\n", encoding="utf-8")
    result = migrate(tmp_path)
    assert result.modules[0].name == "requests"
    assert result.modules[0].current == "2.31.0"
    assert result.command == "python dependency metadata"
