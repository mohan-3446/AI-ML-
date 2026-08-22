from __future__ import annotations

import subprocess
from pathlib import Path


def run(root: str | Path, *args: str) -> tuple[str, int]:
    try:
        result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
    except OSError as error:
        return str(error), 1
    return (result.stdout + result.stderr).strip(), result.returncode


def status(root: str | Path) -> tuple[str, int]:
    return run(root, "status", "--short")


def diff(root: str | Path) -> tuple[str, int]:
    return run(root, "diff")


def is_repo(root: str | Path) -> bool:
    return run(root, "rev-parse", "--is-inside-work-tree")[1] == 0


def create_branch(root: str | Path, name: str) -> tuple[str, int]:
    return run(root, "switch", "-c", name)
