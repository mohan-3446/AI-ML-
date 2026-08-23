from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from .patcher import check
from .models import Result


def run(root: str | Path, *args: str) -> Result:
    started = time.monotonic()
    try:
        completed = subprocess.run(list(args), cwd=root, capture_output=True, text=True, check=False)
        output = (completed.stdout + completed.stderr).strip()
        ok = completed.returncode == 0
    except OSError as error:
        output, ok = str(error), False
    if len(output) > 10000:
        output = output[-10000:]
    return Result(ok=ok, duration_ms=int((time.monotonic() - started) * 1000), output=output, command=" ".join(args))


def validate(root: str | Path) -> Result:
    if Path(root, "pyproject.toml").exists() or any(Path(root).glob("test*.py")):
        return run(root, "python", "-m", "pytest", "-q")
    return run(root, "go", "test", "./...")


def build(root: str | Path) -> Result:
    if Path(root, "pyproject.toml").exists():
        return run(root, "python", "-m", "compileall", "-q", ".")
    return run(root, "go", "build", "./...")


def vet(root: str | Path) -> Result:
    if Path(root, "pyproject.toml").exists():
        return run(root, "python", "-m", "ruff", "check", ".")
    return run(root, "go", "vet", "./...")


def _copy_tree(source: Path, destination: Path) -> None:
    for item in source.iterdir():
        if item.name == ".git":
            continue
        target = destination / item.name
        if item.is_dir():
            shutil.copytree(item, target, ignore=shutil.ignore_patterns(".git"))
        else:
            shutil.copy2(item, target)


def validate_patch(root: str | Path, diff: str) -> Result:
    with tempfile.TemporaryDirectory(prefix="airemedy-patch-") as temporary:
        destination = Path(temporary)
        try:
            _copy_tree(Path(root), destination)
        except OSError as error:
            return Result(output=str(error))
        ok, output = check(destination, diff)
        if not ok:
            return Result(ok=False, output=output, command="git apply --recount --check")
        return validate(destination)


def summary(result: Result) -> str:
    return f"{result.command}: {'PASS' if result.ok else 'FAIL'} ({result.duration_ms}ms)"
