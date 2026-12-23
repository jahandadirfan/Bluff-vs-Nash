"""What every saved result records about how it was made: commit, dirty flag, package versions."""

import hashlib
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

PACKAGES = ("bluffnash", "numpy", "open_spiel", "pydantic")
REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_DIR = Path(__file__).resolve().parent
ENGINE_SOURCES = ("engine", "spiel/minibluff.py", "solvers/tree.py")
GENERATED_DIRS = ("reports/",)  # outputs the pipeline writes; they can't change a result


def house_fingerprint() -> str:
    """Hash of the house-rules engine. Store it with anything trained or measured on house games
    (blueprints, playtests), so a rules change can't silently reuse stale results."""
    digest = hashlib.sha256()
    house = PACKAGE_DIR / "engine" / "house"
    for file in sorted(house.rglob("*.py")):
        digest.update(file.relative_to(PACKAGE_DIR).as_posix().encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()[:16]


def engine_fingerprint() -> str:
    """Hash of the source that decides a game tree's contents (rules, action codec, tree builder).
    Cached trees store it, so a rules change can't silently reuse a stale tree."""
    digest = hashlib.sha256()
    for entry in ENGINE_SOURCES:
        path = PACKAGE_DIR / entry
        for file in sorted(path.rglob("*.py")) if path.is_dir() else [path]:
            if file.is_relative_to(PACKAGE_DIR / "engine" / "house"):
                continue  # the house rules don't affect research game trees (D27)
            digest.update(file.relative_to(PACKAGE_DIR).as_posix().encode())
            digest.update(file.read_bytes())
    return digest.hexdigest()[:16]


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def _version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def is_dirty(porcelain: str) -> bool:
    """Whether `git status --porcelain` output shows a change that could alter a result.

    Generated reports don't count: a pipeline rewrites `reports/` step by step, and the later
    steps would otherwise record their clean commit as dirty. A rename counts if either side
    is outside `reports/`.
    """
    for line in porcelain.splitlines():
        parts = line.split(maxsplit=1)  # status code, then the path(s)
        paths = parts[1].split(" -> ") if len(parts) == 2 else []
        if any(not path.strip('"').startswith(GENERATED_DIRS) for path in paths if path):
            return True
    return False


def provenance() -> dict[str, Any]:
    status = _git("status", "--porcelain")
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else is_dirty(status),
        "python": platform.python_version(),
        "packages": {p: _version(p) for p in PACKAGES},
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
