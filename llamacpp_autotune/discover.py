"""Find llama.cpp runtimes, LM Studio vendor DLLs and model folders."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .args import ServerFlags
from .sysinfo import SystemInfo
from .util import (
    CREATE_NO_WINDOW,
    IS_MACOS,
    IS_WINDOWS,
    AutotuneError,
    env_with_libs,
    run,
    which_all,
)

VERSION_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)")


def _version_tuple(text: str) -> Tuple[int, int, int]:
    match = VERSION_RE.search(text or "")
    if not match:
        return (0, 0, 0)
    return tuple(int(x) for x in match.groups())  # type: ignore[return-value]


@dataclass
class Backend:
    server: Path
    name: str
    kind: str
    version: Tuple[int, int, int] = (0, 0, 0)
    source: str = ""
    vendor_dirs: List[Path] = field(default_factory=list)
    manifest: Optional[Dict] = None
    works: Optional[bool] = None
    error: str = ""
    flags: Optional[ServerFlags] = None

    def score(self, system: SystemInfo) -> Tuple[int, Tuple[int, int, int], int]:
        base = {
            "cuda13": 130,
            "cuda12": 120,
            "cuda": 110,
            "vulkan": 70,
            "system": 60,
            "cpu": 20,
        }.get(self.kind, 50)
        if system.gpus and self.kind.startswith("cuda"):
            base += 20
        if system.gpus and self.kind == "vulkan":
            base += 10
        if not system.gpus and self.kind in ("cpu", "system"):
            base += 20
        return (base, self.version, 1 if "avx2" in self.name.lower() else 0)

    def env(self) -> Dict[str, str]:
        return env_with_libs(self.vendor_dirs)

    def probe(self, timeout: float = 25) -> None:
        env = self.env()
        try:
            proc = subprocess.run(
                [str(self.server), "--help"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=env,
                creationflags=CREATE_NO_WINDOW,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            self.works = False
            self.error = str(exc)
            return
        text = proc.stdout or ""
        looks_like_help = "--port" in text and ("--model" in text or "-m," in text)
        self.works = proc.returncode == 0 or looks_like_help
        if self.works:
            self.flags = ServerFlags.parse(text)
            self.error = ""
        else:
            self.error = _describe_exit(proc.returncode, text)

    @property
    def kind_label(self) -> str:
        return {
            "cuda13": "CUDA 13",
            "cuda12": "CUDA 12",
            "cuda": "CUDA",
            "vulkan": "Vulkan",
            "cpu": "CPU",
            "system": "system",
        }.get(self.kind, self.kind)

    @property
    def status(self) -> str:
        if self.works is True:
            return "ready"
        if self.works is False:
            return "broken"
        return "not checked"


def _describe_exit(code: int, text: str) -> str:
    lower = (text or "").lower()
    if IS_WINDOWS and code in (-1073741515, 3221225781):
        return "missing DLL (0xC0000135) — open LM Studio once so its runtime is complete"
    if IS_WINDOWS and code in (-1073741701, -1073741511, 3221225789):
        return "DLL mismatch or missing entry point — try another backend"
    if not IS_WINDOWS and code == 127:
        return "missing shared library (LD_LIBRARY_PATH?)"
    for line in reversed((text or "").splitlines()):
        if line.strip():
            return f"exit {code}: {line.strip()[:160]}"
    if "dll" in lower or "shared object" in lower:
        return f"exit {code}: runtime library problem"
    return f"exit {code}"


def _find_manifest(start: Path) -> Optional[Path]:
    current = start
    for _ in range(4):
        candidate = current / "backend-manifest.json"
        if candidate.is_file():
            return candidate
        if current.parent == current:
            break
        current = current.parent
    return None


def _load_manifest(path: Path) -> Optional[Dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _kind_from_name(name: str) -> str:
    lower = name.lower()
    if "cuda13" in lower or "cuda-13" in lower:
        return "cuda13"
    if "cuda12" in lower or "cuda-12" in lower:
        return "cuda12"
    if "cuda" in lower:
        return "cuda"
    if "vulkan" in lower:
        return "vulkan"
    return "cpu"


def _backend_from_exe(exe: Path, source: str) -> Backend:
    manifest_path = _find_manifest(exe.parent)
    manifest = _load_manifest(manifest_path) if manifest_path else None
    backend_dir = manifest_path.parent if manifest_path else exe.parent
    name = str((manifest or {}).get("name") or backend_dir.name)
    version = _version_tuple(str((manifest or {}).get("version") or backend_dir.name))
    kind = _kind_from_name(name)
    vendor_dirs: List[Path] = []
    if manifest:
        packages = manifest.get("vendor_lib_package_names") or []
        if isinstance(packages, str):
            packages = [packages]
        vendor_root = backend_dir.parent / "vendor"
        for package in packages:
            candidate = vendor_root / str(package)
            if candidate.is_dir():
                vendor_dirs.append(candidate)
    if not vendor_dirs:
        fallback = exe.parent / "vendor"
        if fallback.is_dir():
            vendor_dirs.append(fallback)
    return Backend(
        server=exe,
        name=name,
        kind=kind,
        version=version,
        source=source,
        vendor_dirs=vendor_dirs,
        manifest=manifest,
    )


def _lmstudio_backends() -> List[Backend]:
    roots = [
        Path.home() / ".lmstudio" / "extensions" / "backends",
        Path.home() / ".cache" / "lm-studio" / "extensions" / "backends",
    ]
    found: List[Backend] = []
    for root in roots:
        if not root.is_dir():
            continue
        pattern = "llama-server.exe" if IS_WINDOWS else "llama-server"
        try:
            executables = list(root.rglob(pattern))
        except OSError:
            continue
        for exe in executables:
            if exe.is_file():
                found.append(_backend_from_exe(exe, "LM Studio"))
    return found


def _standalone_backends() -> List[Backend]:
    candidates: List[Tuple[Path, str]] = []
    env_path = os.environ.get("LLAMA_SERVER")
    if env_path:
        candidates.append((Path(env_path).expanduser(), "LLAMA_SERVER"))
    for path in which_all("llama-server"):
        candidates.append((path, "PATH"))
    common: List[Path] = []
    if IS_WINDOWS:
        common = [
            Path(r"C:\llama.cpp\build\bin\Release\llama-server.exe"),
            Path(r"C:\llama.cpp\build\bin\llama-server.exe"),
            Path(r"C:\Program Files\llama.cpp\llama-server.exe"),
        ]
    elif IS_MACOS:
        common = [
            Path("/opt/homebrew/bin/llama-server"),
            Path("/usr/local/bin/llama-server"),
            Path.home() / "llama.cpp" / "build" / "bin" / "llama-server",
        ]
    else:
        common = [
            Path("/usr/local/bin/llama-server"),
            Path("/usr/bin/llama-server"),
            Path.home() / "llama.cpp" / "build" / "bin" / "llama-server",
        ]
    for path in common:
        candidates.append((path, "common path"))

    found: List[Backend] = []
    for path, source in candidates:
        if not path.is_file():
            continue
        backend = _backend_from_exe(path, source)
        if backend.kind == "cpu" and source != "LLAMA_SERVER":
            backend.kind = "system"
        found.append(backend)
    return found


def find_backends(system: SystemInfo) -> List[Backend]:
    all_backends = _lmstudio_backends() + _standalone_backends()
    deduped: Dict[str, Backend] = {}
    for backend in all_backends:
        try:
            key = str(backend.server.resolve()).lower()
        except OSError:
            key = str(backend.server).lower()
        if key not in deduped:
            deduped[key] = backend
    result = list(deduped.values())
    result.sort(key=lambda b: b.score(system), reverse=True)
    return result


def probe_backends(
    backends: Sequence[Backend],
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> None:
    total = len(backends)
    for index, backend in enumerate(backends, start=1):
        if progress:
            progress(index, total, backend.name)
        backend.probe()


def _lmstudio_settings() -> Dict:
    path = Path.home() / ".lmstudio" / "settings.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def find_model_dirs(extra: Sequence[Path] = ()) -> Tuple[List[Path], List[str]]:
    notes: List[str] = []
    candidates: List[Path] = []

    env_dirs = os.environ.get("GGUF_DIRS", "")
    for part in env_dirs.split(os.pathsep):
        if part.strip():
            candidates.append(Path(part).expanduser())

    home = Path.home()
    candidates += [
        home / ".lmstudio" / "models",
        home / ".cache" / "lm-studio" / "models",
        home / "models",
        home / "gguf",
        home / "Models",
        Path.cwd() / "models",
    ]

    settings = _lmstudio_settings()
    for key in ("downloadsFolder", "modelsFolder", "modelsDir", "modelsDirs"):
        value = settings.get(key)
        if isinstance(value, str) and value.strip():
            candidates.append(Path(value).expanduser())
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, str) and item.strip():
                    candidates.append(Path(item).expanduser())

    for path in extra:
        candidates.append(Path(path).expanduser())

    result: List[Path] = []
    seen = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        key = str(resolved).lower()
        if key in seen:
            continue
        seen.add(key)
        if resolved.is_dir():
            result.append(resolved)
        elif candidate in [Path(x) for x in extra]:
            notes.append(f"model directory does not exist: {candidate}")
    return result, notes


def find_cuda_notes(backends: Sequence[Backend], system: SystemInfo) -> List[str]:
    notes: List[str] = []
    if system.cuda_driver:
        notes.append(f"driver reports CUDA {system.cuda_driver}")
    if system.cuda_toolkit:
        notes.append(f"nvcc toolkit {system.cuda_toolkit}")
    versions = set()
    for backend in backends:
        for vendor in backend.vendor_dirs:
            try:
                for item in vendor.iterdir():
                    lower = item.name.lower()
                    if lower.startswith("cudart64_") or lower.startswith("libcudart.so"):
                        versions.add(item.name)
            except OSError:
                continue
    if versions:
        notes.append("runtime: " + ", ".join(sorted(versions)))
    return notes


@dataclass
class Discovery:
    backends: List[Backend] = field(default_factory=list)
    model_dirs: List[Path] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def working_backends(self) -> List[Backend]:
        return [b for b in self.backends if b.works is not False]

    @property
    def best_backend(self) -> Optional[Backend]:
        working = self.working_backends
        return working[0] if working else None


def _collapse_backends(backends: Sequence[Backend], system: SystemInfo) -> List[Backend]:
    """Keep one row per runtime family, preferring a working newest build."""
    groups: Dict[Tuple[str, str], Backend] = {}
    for backend in backends:
        key = (backend.name.lower(), backend.kind)
        current = groups.get(key)
        if current is None:
            groups[key] = backend
            continue
        current_ready = current.works is True
        backend_ready = backend.works is True
        if backend_ready and not current_ready:
            groups[key] = backend
        elif backend_ready == current_ready and backend.version > current.version:
            groups[key] = backend
    result = list(groups.values())
    result.sort(key=lambda b: b.score(system), reverse=True)
    return result


def _probe_and_select(
    backends: Sequence[Backend],
    system: SystemInfo,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> List[Backend]:
    """Probe each runtime family newest-first and keep its first working build."""
    groups: Dict[Tuple[str, str], List[Backend]] = {}
    for backend in backends:
        groups.setdefault((backend.name.lower(), backend.kind), []).append(backend)
    families: List[List[Backend]] = []
    for members in groups.values():
        members.sort(key=lambda b: b.version, reverse=True)
        families.append(members)
    families.sort(key=lambda members: (members[0].score(system), members[0].version), reverse=True)

    selected: List[Backend] = []
    total = len(families)
    for index, members in enumerate(families, start=1):
        if progress:
            progress(index, total, members[0].name)
        choice = members[0]
        for candidate in members:
            candidate.probe()
            if candidate.works:
                choice = candidate
                break
        selected.append(choice)
    selected.sort(key=lambda b: b.score(system), reverse=True)
    return selected


def discover(
    system: SystemInfo,
    extra_model_dirs: Sequence[Path] = (),
    do_probe: bool = True,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> Discovery:
    backends = find_backends(system)
    if do_probe:
        backends = _probe_and_select(backends, system, progress)
    else:
        backends = _collapse_backends(backends, system)
    model_dirs, dir_notes = find_model_dirs(extra_model_dirs)
    notes = find_cuda_notes(backends, system) + dir_notes
    return Discovery(backends=backends, model_dirs=model_dirs, notes=notes)
