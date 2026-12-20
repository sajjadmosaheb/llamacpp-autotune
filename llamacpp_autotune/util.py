"""Small cross-platform helpers used across the project."""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

IS_WINDOWS = os.name == "nt"
IS_LINUX = sys.platform.startswith("linux")
IS_MACOS = sys.platform == "darwin"

CREATE_NO_WINDOW = 0x08000000 if IS_WINDOWS else 0
GIB = 1024 ** 3
MIB = 1024 ** 2


class AutotuneError(Exception):
    """Expected, user-facing error."""


class HttpError(AutotuneError):
    def __init__(self, status: int, body: str):
        self.status = status
        self.body = body
        super().__init__(f"HTTP {status}: {body[:400]}")


def run(
    cmd: Sequence[str],
    timeout: float = 15,
    env: Optional[Dict[str, str]] = None,
    cwd: Optional[Path] = None,
) -> Optional[subprocess.CompletedProcess]:
    """Run a command and return the result, or None on timeout/OS error."""
    try:
        return subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
            cwd=str(cwd) if cwd else None,
            creationflags=CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def run_text(cmd: Sequence[str], timeout: float = 15) -> str:
    p = run(cmd, timeout=timeout)
    if not p or p.returncode != 0:
        return ""
    return (p.stdout or "") + (p.stderr or "")


def which_all(name: str) -> List[Path]:
    found: List[Path] = []
    raw = os.environ.get("PATH", "")
    for part in raw.split(os.pathsep):
        if not part:
            continue
        candidate = Path(part) / name
        if candidate.is_file():
            found.append(candidate)
    if IS_WINDOWS:
        for ext in (".exe", ".cmd", ".bat"):
            if not name.lower().endswith(ext):
                for part in raw.split(os.pathsep):
                    if not part:
                        continue
                    candidate = Path(part) / (name + ext)
                    if candidate.is_file():
                        found.append(candidate)
    deduped: List[Path] = []
    seen = set()
    for p in found:
        key = str(p.resolve()).lower()
        if key not in seen:
            seen.add(key)
            deduped.append(p)
    return deduped


def cache_dir() -> Path:
    if IS_WINDOWS:
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "llamacpp-autotune"
    if IS_MACOS:
        return Path.home() / "Library" / "Caches" / "llamacpp-autotune"
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "llamacpp-autotune"


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def human_bytes(n: Optional[float]) -> str:
    if n is None:
        return "?"
    n = float(n)
    if n >= GIB:
        return f"{n / GIB:.1f} GiB"
    if n >= MIB:
        return f"{n / MIB:.0f} MiB"
    return f"{n:.0f} B"


def human_params(n: Optional[int]) -> str:
    if not n:
        return "?"
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.1f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.0f}M"
    return str(n)


def human_duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "?"
    seconds = max(0, int(round(seconds)))
    if seconds < 60:
        return f"{seconds}s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {sec:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


def slugify(text: str, fallback: str = "model") -> str:
    normalized = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", normalized).strip("-").lower()
    return slug or fallback


def strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def truncate(text: str, width: int) -> str:
    if len(text) <= width:
        return text
    if width <= 1:
        return text[:width]
    return text[: width - 1] + "…"


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
            return False
        except OSError:
            return True


def find_free_port(preferred: int, avoid: Iterable[int] = (8080,)) -> int:
    """Find a free localhost port. Port 8080 is never used for benchmarks."""
    avoid_set = set(avoid)
    start = preferred
    if start in avoid_set:
        start = 8091
    for port in range(max(1, start), min(65535, start + 200) + 1):
        if port in avoid_set:
            continue
        if not port_in_use(port):
            return port
    raise AutotuneError(f"Could not find a free port near {preferred}")


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 30,
    method: Optional[str] = None,
) -> Dict[str, Any]:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method or ("POST" if data else "GET"))
    try:
        with _OPENER.open(req, timeout=timeout) as response:
            body = response.read().decode("utf-8", "replace")
            return json.loads(body) if body.strip() else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        raise HttpError(exc.code, body) from None
    except urllib.error.URLError as exc:
        raise AutotuneError(f"Cannot reach {url}: {exc.reason}") from None
    except json.JSONDecodeError as exc:
        raise AutotuneError(f"Invalid JSON from {url}: {exc}") from None


@dataclass
class ProcessInfo:
    pid: int
    name: str
    cmdline: str = ""


def find_processes(names: Sequence[str]) -> List[ProcessInfo]:
    targets = {n.lower().removesuffix(".exe") for n in names}
    result: List[ProcessInfo] = []
    if IS_WINDOWS:
        p = run(["tasklist", "/FO", "CSV", "/NH"], timeout=10)
        if not p or p.returncode != 0:
            return result
        for row in csv.reader((p.stdout or "").splitlines()):
            if len(row) < 2:
                continue
            name = row[0].strip()
            if name.lower().removesuffix(".exe") not in targets:
                continue
            try:
                pid = int(row[1])
            except ValueError:
                continue
            result.append(ProcessInfo(pid=pid, name=name))
        return result

    p = run(["ps", "-eo", "pid=,comm=,args="], timeout=10)
    if not p or p.returncode != 0:
        return result
    for line in (p.stdout or "").splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        comm = parts[1]
        args = parts[2] if len(parts) > 2 else ""
        base = Path(comm).name.lower().removesuffix(".exe")
        if base in targets or any(t in args.lower() for t in targets):
            result.append(ProcessInfo(pid=pid, name=comm, cmdline=args))
    return result


def gpu_compute_apps() -> List[Dict[str, Any]]:
    p = run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        timeout=10,
    )
    if not p or p.returncode != 0:
        return []
    apps: List[Dict[str, Any]] = []
    for line in (p.stdout or "").splitlines():
        parts = [x.strip() for x in line.split(",", 2)]
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        apps.append({"pid": pid, "name": parts[1], "memory": parts[2] if len(parts) > 2 else "?"})
    return apps


def env_with_libs(vendor_dirs: Sequence[Path], base: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = dict(base or os.environ)
    dirs = [str(Path(d)) for d in vendor_dirs if Path(d).is_dir()]
    if not dirs:
        return env
    if IS_WINDOWS:
        key = "PATH"
    elif IS_MACOS:
        key = "DYLD_LIBRARY_PATH"
    else:
        key = "LD_LIBRARY_PATH"
    env[key] = os.pathsep.join(dirs + ([env[key]] if env.get(key) else []))
    return env


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def file_signature(path: Path) -> Tuple[int, int]:
    st = path.stat()
    return int(st.st_mtime_ns), int(st.st_size)


def now_monotonic() -> float:
    return time.monotonic()


def should_pause_on_exit() -> bool:
    """Return True when a frozen Windows .exe was launched via Explorer double-click."""
    if not IS_WINDOWS or not getattr(sys, "frozen", False):
        return False
    if os.environ.get("AUTOTUNE_NO_PAUSE"):
        return False
    if not getattr(sys.stdin, "isatty", lambda: False)():
        return False
    try:
        import ctypes

        pids = (ctypes.c_uint32 * 4)()
        count = ctypes.windll.kernel32.GetConsoleProcessList(pids, 4)
        return count <= 1
    except Exception:
        return False
