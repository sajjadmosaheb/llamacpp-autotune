"""Optional OpenCode V2 configuration integration (JSONC-safe)."""

from __future__ import annotations

import json
import os
import re
import shutil
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .gguf import parse_efforts, parse_reasoning_toggle
from .util import AutotuneError, timestamp

PROVIDER_PACKAGE = "@opencode/ai/providers/openai-compatible"
_HF_REPO_RE = re.compile(r"huggingface\.co/([^/\s]+/[^/\s?#]+)", re.IGNORECASE)


def strip_jsonc(text: str) -> str:
    """Remove // and /* */ comments and trailing commas, respecting strings."""
    text = text.lstrip("\ufeff")
    out: List[str] = []
    index = 0
    length = len(text)
    in_string = False
    escape = False
    while index < length:
        char = text[index]
        if in_string:
            out.append(char)
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            out.append(char)
            index += 1
            continue
        if char == "/" and index + 1 < length:
            nxt = text[index + 1]
            if nxt == "/":
                index += 2
                while index < length and text[index] not in "\r\n":
                    index += 1
                continue
            if nxt == "*":
                index += 2
                while index + 1 < length and not (text[index] == "*" and text[index + 1] == "/"):
                    index += 1
                index += 2
                continue
        out.append(char)
        index += 1

    cleaned = "".join(out)
    result: List[str] = []
    index = 0
    in_string = False
    escape = False
    while index < len(cleaned):
        char = cleaned[index]
        if in_string:
            result.append(char)
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            result.append(char)
            index += 1
            continue
        if char == ",":
            lookahead = index + 1
            while lookahead < len(cleaned) and cleaned[lookahead] in " \t\r\n":
                lookahead += 1
            if lookahead < len(cleaned) and cleaned[lookahead] in "}]":
                index += 1
                continue
        result.append(char)
        index += 1
    return "".join(result)


def load_config(path: Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return {}
    try:
        data = json.loads(strip_jsonc(text))
    except json.JSONDecodeError as exc:
        raise AutotuneError(f"cannot parse {path}: {exc}") from None
    if not isinstance(data, dict):
        raise AutotuneError(f"{path} does not contain a JSON object")
    return data


def find_config(scope: str = "global", cwd: Optional[Path] = None) -> Path:
    if scope == "project":
        root = Path(cwd or Path.cwd())
        for name in ("opencode.jsonc", "opencode.json", ".opencode.jsonc"):
            candidate = root / name
            if candidate.is_file():
                return candidate
        return root / "opencode.jsonc"

    base = os.environ.get("XDG_CONFIG_HOME")
    root = Path(base) if base else Path.home() / ".config"
    folder = root / "opencode"
    for name in ("opencode.jsonc", "opencode.json"):
        candidate = folder / name
        if candidate.is_file():
            return candidate
    return folder / "opencode.jsonc"


def fetch_online_reasoning(repo_url: str, timeout: float = 3.0) -> Tuple[List[str], bool]:
    """Optional Hugging Face fallback when a GGUF lacks an embedded chat_template."""
    if not repo_url:
        return [], False
    match = _HF_REPO_RE.search(repo_url)
    if not match:
        return [], False
    repo_id = match.group(1).rstrip("/")
    headers = {"User-Agent": "llamacpp-autotune"}

    def _get(url: str) -> Optional[str]:
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if getattr(resp, "status", 200) != 200:
                    return None
                return resp.read(512 * 1024).decode("utf-8", errors="replace")
        except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError, ValueError):
            return None

    template = _get(f"https://huggingface.co/{repo_id}/raw/main/chat_template.jinja")
    if not template:
        raw_cfg = _get(f"https://huggingface.co/{repo_id}/raw/main/tokenizer_config.json")
        if raw_cfg:
            try:
                cfg = json.loads(raw_cfg)
                if isinstance(cfg, dict):
                    tpl = cfg.get("chat_template")
                    if isinstance(tpl, str):
                        template = tpl
                    elif isinstance(tpl, list):
                        template = "\n".join(
                            str(item.get("template") or "") for item in tpl if isinstance(item, dict)
                        )
            except ValueError:
                pass
    if not template:
        return [], False
    return parse_efforts(template), parse_reasoning_toggle(template)


def merge_model(
    config: Dict[str, Any],
    provider_id: str,
    port: int,
    model_id: str,
    display_name: str,
    ctx: int,
    output: int,
    efforts: Sequence[str] = (),
    reasoning_toggle: bool = False,
) -> Tuple[Dict[str, Any], Optional[str]]:
    if "provider" in config and "providers" not in config:
        raise AutotuneError(
            "this looks like an OpenCode V1 config (singular 'provider'). "
            "Migrate it to V2 ('providers') or add the model manually."
        )
    config.setdefault("$schema", "https://opencode.ai/config.json")
    providers = config.setdefault("providers", {})
    if not isinstance(providers, dict):
        raise AutotuneError("'providers' must be a JSON object")
    provider = providers.setdefault(provider_id, {})
    if not isinstance(provider, dict):
        raise AutotuneError(f"providers.{provider_id} must be a JSON object")
    provider.setdefault("name", "Local llama.cpp")
    provider.setdefault("package", PROVIDER_PACKAGE)
    settings = provider.setdefault("settings", {})
    if not isinstance(settings, dict):
        raise AutotuneError(f"providers.{provider_id}.settings must be a JSON object")
    settings.setdefault("apiKey", "local")

    expected = f"http://127.0.0.1:{port}/v1"
    note = None
    current = settings.get("baseURL")
    if not current:
        settings["baseURL"] = expected
    elif str(current).rstrip("/") != expected.rstrip("/"):
        note = (
            f"providers.{provider_id}.settings.baseURL is already {current}; "
            f"the new launcher uses port {port}."
        )

    models = provider.setdefault("models", {})
    if not isinstance(models, dict):
        raise AutotuneError(f"providers.{provider_id}.models must be a JSON object")
    entry = dict(models.get(model_id) or {})
    entry["name"] = display_name
    limit = entry.setdefault("limit", {})
    if not isinstance(limit, dict):
        limit = {}
        entry["limit"] = limit
    limit["context"] = int(ctx)
    limit["output"] = int(max(1024, output))
    capabilities = entry.setdefault("capabilities", {})
    if not isinstance(capabilities, dict):
        capabilities = {}
        entry["capabilities"] = capabilities
    capabilities["tools"] = True

    efforts = list(efforts)
    levels = [level for level in efforts if level not in ("off", "none")]
    has_off = any(level in ("off", "none") for level in efforts)
    if levels:
        reasoning: Dict[str, Any] = {"supported": True, "effort": levels}
        if has_off or reasoning_toggle:
            reasoning["toggle"] = True
        capabilities["reasoning"] = reasoning
    elif reasoning_toggle or has_off:
        capabilities["reasoning"] = {"supported": True, "toggle": True}
    else:
        capabilities.pop("reasoning", None)
    models[model_id] = entry
    return config, note


def save_config(path: Path, config: Dict[str, Any]) -> Optional[Path]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    backup = None
    if path.is_file():
        backup = path.with_name(path.name + f".bak-{timestamp()}")
        try:
            shutil.copy2(path, backup)
        except OSError:
            backup = None
    text = json.dumps(config, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    json.loads(path.read_text(encoding="utf-8"))
    return backup


def add_model(
    scope: str,
    port: int,
    model_id: str,
    display_name: str,
    ctx: int,
    output: int,
    efforts: Sequence[str] = (),
    reasoning_toggle: bool = False,
    provider_id: str = "local",
    cwd: Optional[Path] = None,
) -> Tuple[Path, Optional[Path], Optional[str], str]:
    path = find_config(scope, cwd=cwd)
    config = load_config(path)
    config, note = merge_model(
        config=config,
        provider_id=provider_id,
        port=port,
        model_id=model_id,
        display_name=display_name,
        ctx=ctx,
        output=output,
        efforts=efforts,
        reasoning_toggle=reasoning_toggle,
    )
    backup = save_config(path, config)
    return path, backup, note, f"{provider_id}/{model_id}"
