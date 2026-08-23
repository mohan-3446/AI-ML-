from airemedy.cli import main


def test_version(capsys) -> None:
    assert main(["version"]) == 0
    assert "airemedy 1.0.0" in capsys.readouterr().out
