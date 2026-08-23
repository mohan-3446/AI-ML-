from __future__ import annotations

import subprocess
from pathlib import Path


def _run(root: str | Path, diff: str, *flags: str) -> tuple[bool, str]:
    patch_path = Path(root) / ".airemedy.patch"
    patch_path.write_text(diff, encoding="utf-8")
    try:
        result = subprocess.run(["git", "apply", "--recount", *flags, str(patch_path)], cwd=root, capture_output=True, text=True, check=False)
        return result.returncode == 0, (result.stdout + result.stderr).strip()
    except OSError as error:
        return False, str(error)
    finally:
        patch_path.unlink(missing_ok=True)


def check(root: str | Path, diff: str) -> tuple[bool, str]:
    return _run(root, diff, "--check")


def apply(root: str | Path, diff: str) -> tuple[bool, str]:
    return _run(root, diff)
