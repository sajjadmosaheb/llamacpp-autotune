"""Persistent user settings (remembered model folders and standalone runtime paths)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from .util import cache_dir

CONFIG_VERSION = 1


def config_path() -> Path:
    return cache_dir() / "config.json"


def load_user_config() -> Dict[str, Any]:
    path = config_path()
    if not path.is_file():
        return {"version": CONFIG_VERSION, "model_dirs": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {"version": CONFIG_VERSION, "model_dirs": []}
    except (OSError, ValueError):
        return {"version": CONFIG_VERSION, "model_dirs": []}
    dirs = data.get("model_dirs")
    if not isinstance(dirs, list):
        data["model_dirs"] = []
    else:
        data["model_dirs"] = [str(item) for item in dirs if isinstance(item, str) and item.strip()]
    data.setdefault("version", CONFIG_VERSION)
    return data


def save_user_config(data: Dict[str, Any]) -> None:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    payload = dict(data)
    payload["version"] = CONFIG_VERSION
    try:
        tmp.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        tmp.replace(path)
    except OSError:
        pass


def saved_model_dirs() -> List[Path]:
    data = load_user_config()
    result: List[Path] = []
    seen = set()
    for raw in data.get("model_dirs", []):
        path = Path(raw).expanduser()
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        key = str(resolved).lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(resolved)
    return result


def remember_model_dir(directory: Path) -> bool:
    """Persist a model folder so future runs find it automatically.

    Returns True if the folder was newly added, False if already saved or invalid.
    """
    path = Path(directory).expanduser()
    if path.is_file():
        path = path.parent
    if not path.is_dir():
        return False
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path

    data = load_user_config()
    existing = data.get("model_dirs", [])
    target_key = str(resolved).lower()
    for item in existing:
        try:
            item_key = str(Path(item).expanduser().resolve()).lower()
        except OSError:
            item_key = str(item).lower()
        if item_key == target_key:
            return False
    existing.append(str(resolved))
    data["model_dirs"] = existing
    save_user_config(data)
    return True
