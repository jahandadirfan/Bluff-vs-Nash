"""Read ``KEY=VALUE`` lines from a gitignored ``.env`` file into the environment.

Variables already set in the environment win, so a key exported in the shell overrides the file.
Values are never printed or logged. Kept tiny on purpose: one file, no dependency.
"""

import os
from pathlib import Path


def load_env_file(path: Path = Path(".env")) -> list[str]:
    """Set variables from ``path`` that are not already set. Returns the names set (no values)."""
    if not path.is_file():
        return []
    loaded: list[str] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.removeprefix("export ").split("=", 1)
        name, value = name.strip(), value.strip().strip("'\"")
        if name and name not in os.environ:
            os.environ[name] = value
            loaded.append(name)
    return loaded
