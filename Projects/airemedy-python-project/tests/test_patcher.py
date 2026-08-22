from pathlib import Path

from airemedy.patcher import apply, check


def test_check_and_apply_patch(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    target = tmp_path / "file.txt"
    target.write_text("before\n", encoding="utf-8")
    import subprocess
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    diff = """diff --git a/file.txt b/file.txt
--- a/file.txt
+++ b/file.txt
@@ -1 +1 @@
-before
+after
"""
    assert check(tmp_path, diff)[0]
    assert apply(tmp_path, diff)[0]
    assert target.read_text(encoding="utf-8") == "after\n"
