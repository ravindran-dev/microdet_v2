"""Versioned model registry with verified, atomic, resumable downloads.

No MicroDet weights have been published yet, so built-in entries carry no URL.
Extra entries can be supplied in the JSON file named by ``MICRODET_REGISTRY``.
"""

import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

from .errors import ConfigError, MissingInputError, ValidationFailure
from .models import MODEL_CONFIGS


def cache_dir() -> Path:
    if override := os.environ.get("MICRODET_CACHE"):
        return Path(override)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library/Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "microdet"


def entries() -> dict:
    out = {
        name: {
            "id": name,
            "architecture": name,
            "published": False,
            "url": None,
            "sha256": None,
            "input_shape": [3, *cfg.input_size],
            "weight_version": None,
        }
        for name, cfg in MODEL_CONFIGS.items()
    }
    if extra := os.environ.get("MICRODET_REGISTRY"):
        try:
            for item in json.loads(Path(extra).read_text(encoding="utf-8"))["models"]:
                if not {"id", "url", "sha256"} <= set(item) or Path(item["id"]).name != item["id"]:
                    raise ValueError("entries need a plain 'id', 'url' and 'sha256'")
                out[item["id"]] = {**item, "published": True}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ConfigError(f"Invalid registry {extra}: {exc}") from exc
    for entry in out.values():
        entry["installed"] = cached_path(entry["id"]).is_file()
    return out


def cached_path(model_id) -> Path:
    return cache_dir() / "models" / f"{model_id}.pt"


def get(model_id) -> dict:
    found = entries().get(model_id.removesuffix(".pt"))
    if not found:
        raise MissingInputError(f"Unknown model {model_id!r}. Run `microdet models list`.")
    return found


def _digest(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify(model_id) -> Path:
    entry = get(model_id)
    path = cached_path(entry["id"])
    if not path.is_file():
        raise MissingInputError(f"{entry['id']} is not installed")
    if not entry["sha256"] or _digest(path) != entry["sha256"]:
        raise ValidationFailure(f"Checksum verification failed for {path}")
    return path


def download(model_id, offline=False, progress=None) -> Path:
    entry = get(model_id)
    target = cached_path(entry["id"])
    if target.is_file():
        return verify(entry["id"])
    if not entry["published"]:
        raise MissingInputError(
            f"No weights are published for {entry['id']}. Train them: "
            f"microdet train model={entry['id']} data=dataset.yaml  (or pass a local .pt file)"
        )
    if offline:
        raise MissingInputError(f"{entry['id']} is not cached and offline mode is on")
    if not entry["url"].startswith(("https://", "http://127.0.0.1", "http://localhost")):
        raise ValidationFailure("Model URLs must use HTTPS")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    have = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(entry["url"], headers={"Range": f"bytes={have}-"} if have else {})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            resumed = have and response.status == 206
            done = have if resumed else 0
            with open(partial, "ab" if resumed else "wb") as f:
                while chunk := response.read(1 << 16):
                    f.write(chunk)
                    done += len(chunk)
                    if progress:
                        progress(done)
    except urllib.error.HTTPError as exc:
        if not (exc.code == 416 and have):  # 416: the partial file is already complete
            raise ValidationFailure(f"Download failed: HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise ValidationFailure(f"Download interrupted: {exc}. Run the command again to resume.") from exc
    if _digest(partial) != entry["sha256"]:
        partial.unlink()
        raise ValidationFailure(f"Checksum mismatch for {entry['id']}; the download was discarded")
    os.replace(partial, target)
    return target


def remove(model_id) -> bool:
    path = cached_path(get(model_id)["id"])
    existed = path.is_file()
    path.unlink(missing_ok=True)
    return existed
