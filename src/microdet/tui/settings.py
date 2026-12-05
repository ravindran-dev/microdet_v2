"""Persisted form values: paths and numbers only, never media or results."""

import json
import os
import sys
from pathlib import Path

from ..forms import BY_KEY


def settings_path() -> Path:
    if override := os.environ.get("MICRODET_CONFIG"):
        return Path(override)
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData/Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library/Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "microdet" / "tui.json"


def load() -> dict:
    try:
        data = json.loads(settings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if k in BY_KEY and isinstance(v, dict)}


def save(values: dict) -> None:
    path = settings_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass  # a read-only home must not break the app


def reset() -> None:
    settings_path().unlink(missing_ok=True)
