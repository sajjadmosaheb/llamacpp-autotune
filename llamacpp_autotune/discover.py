"""Find llama.cpp runtimes, LM Studio vendor DLLs and model folders."""

from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .args import ServerFlags
from .config import saved_model_dirs
from .runtime import parse_build_version, runtimes_dir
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

_LMSTUDIO_DIR_KEYS = {
    "downloadsfolder",
    "modelsfolder",
    "modelsdir",
    "modelsdirs",
    "modeldirectory",
    "modelsdirectory",
    "localmodelsdir",
    "localmodelsdirectory",
}

_MODEL_HINT_NAMES = {
    "ai",
    "models",
    "model",
    "llm",
    "llms",
    "gguf",
    "lmstudio",
    "lm-studio",
    "lm studio",
    "llama",
    "llama.cpp",
    "llamacpp",
    "weights",
    "checkpoints",
    "huggingface",
    "ml",
}

_SKIP_SCAN_DIRS = {
    "windows",
    "program files",
    "program files (x86)",
    "programdata",
    "$recycle.bin",
    "system volume information",
    "appdata",
    "recovery",
    "perflogs",
    "msocache",
    "intel",
    "amd",
    "nvidia",
    "steamlibrary",
    "node_modules",
    ".git",
    "__pycache__",
    "venv",
    ".venv",
    "proc",
    "sys",
    "dev",
    "run",
    "tmp",
    "var",
    "usr",
    "lib",
    "lib64",
    "boot",
    "etc",
    "sbin",
    "bin",
    "library",
    "applications",
    "system",
}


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
            "metal": 120,
            "cuda": 110,
            "vulkan": 70,
            "system": 60,
            "cpu": 20,
        }.get(self.kind, 50)
        if system.gpus and self.kind.startswith("cuda"):
            base += 20
        if system.gpus and self.kind == "vulkan":
            base += 10
        if not system.gpus and self.kind in ("cpu", "system", "metal"):
            base += 20
        # Prefer Unsloth builds within the same runtime tier (fused MoE/CUDA kernels
        # and Windows mmap working-set release patches).
        if "unsloth" in self.source.lower():
            base += 5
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
            "metal": "Metal",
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
        return "missing DLL (0xC0000135) — open LM Studio once or use --download-runtime"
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
    if "cuda13" in lower or "cuda-13" in lower or "cuda_13" in lower:
        return "cuda13"
    if "cuda12" in lower or "cuda-12" in lower or "cuda_12" in lower:
        return "cuda12"
    if "cuda" in lower:
        return "cuda"
    if "metal" in lower or "macos" in lower:
        return "metal"
    if "vulkan" in lower:
        return "vulkan"
    return "cpu"


def _has_shared_libs(directory: Path) -> bool:
    try:
        for item in directory.iterdir():
            if not item.is_file():
                continue
            low = item.name.lower()
            if low.endswith(".dll") or ".so" in low or low.endswith(".dylib"):
                return True
    except OSError:
        return False
    return False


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
    if not vendor_dirs and _has_shared_libs(exe.parent):
        vendor_dirs.append(exe.parent)
    return Backend(
        server=exe,
        name=name,
        kind=kind,
        version=version,
        source=source,
        vendor_dirs=vendor_dirs,
        manifest=manifest,
    )


def _lmstudio_homes() -> List[Path]:
    """Return candidate LM Studio home directories, honoring .lmstudio-home-pointer."""
    home = Path.home()
    candidates: List[Path] = []
    pointer = home / ".lmstudio-home-pointer"
    if pointer.is_file():
        try:
            raw = pointer.read_text(encoding="utf-8", errors="replace").strip().strip('"').strip("'")
            if raw:
                candidates.append(Path(raw).expanduser())
        except OSError:
            pass
    candidates.append(home / ".lmstudio")
    candidates.append(home / ".cache" / "lm-studio")

    result: List[Path] = []
    seen = set()
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        key = str(resolved).lower()
        if key not in seen:
            seen.add(key)
            result.append(resolved)
    return result


def _lmstudio_backends() -> List[Backend]:
    roots = [home / "extensions" / "backends" for home in _lmstudio_homes()]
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


def _infer_kind_from_libs(directory: Path) -> Optional[str]:
    """Infer runtime kind from shared libraries located beside llama-server."""
    try:
        names = [item.name.lower() for item in directory.iterdir() if item.is_file()]
    except OSError:
        return None
    if any(n.startswith(("cudart64_13", "libcudart.so.13")) for n in names):
        return "cuda13"
    if any(n.startswith(("cudart64_12", "libcudart.so.12")) for n in names):
        return "cuda12"
    if any("ggml-cuda" in n or "cudart" in n for n in names):
        return "cuda"
    if any("ggml-metal" in n for n in names):
        return "metal"
    if any("ggml-vulkan" in n for n in names):
        return "vulkan"
    return None


def _unsloth_backends(roots: Optional[Sequence[Path]] = None) -> List[Backend]:
    """Discover llama-server binaries installed by Unsloth Desktop / Studio."""
    if roots is not None:
        search_roots = list(roots)
    else:
        home = Path.home()
        search_roots = [
            home / ".unsloth" / "llama.cpp",
            home / ".unsloth" / "studio",
        ]
        if IS_WINDOWS:
            local = os.environ.get("LOCALAPPDATA")
            if local:
                search_roots.append(Path(local) / "Unsloth")
                search_roots.append(Path(local) / "Programs" / "Unsloth")
        studio_home = os.environ.get("UNSLOTH_STUDIO_HOME")
        if studio_home:
            search_roots.append(Path(studio_home).expanduser())

    pattern = "llama-server.exe" if IS_WINDOWS else "llama-server"
    found: List[Backend] = []
    seen = set()
    for root in search_roots:
        if not root.is_dir():
            continue
        try:
            executables = list(root.rglob(pattern))
        except OSError:
            continue
        for exe in executables:
            if not exe.is_file():
                continue
            try:
                key = str(exe.resolve()).lower()
            except OSError:
                key = str(exe).lower()
            if key in seen:
                continue
            seen.add(key)
            backend = _backend_from_exe(exe, "Unsloth")
            lib_kind = _infer_kind_from_libs(exe.parent)
            if lib_kind:
                backend.kind = lib_kind
            else:
                path_kind = _kind_from_name(str(exe.parent))
                if path_kind != "cpu":
                    backend.kind = path_kind
            if backend.name.lower() in ("release", "bin", "llama.cpp", "build"):
                backend.name = f"unsloth-llama.cpp-{backend.kind}"
            elif "unsloth" not in backend.name.lower():
                backend.name = f"unsloth-{backend.name}"
            if backend.version == (0, 0, 0):
                backend.version = parse_build_version(str(exe))
            found.append(backend)
    return found


def _downloaded_backends(root: Optional[Path] = None) -> List[Backend]:
    """Discover standalone llama.cpp runtimes downloaded by llamacpp-autotune."""
    base = root if root is not None else runtimes_dir()
    if not base.is_dir():
        return []
    pattern = "llama-server.exe" if IS_WINDOWS else "llama-server"
    found: List[Backend] = []
    try:
        entries = sorted(base.iterdir())
    except OSError:
        return []
    for entry in entries:
        if not entry.is_dir():
            continue
        meta_path = entry / "runtime-meta.json"
        meta: Dict[str, Any] = {}
        if meta_path.is_file():
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta = loaded
            except (OSError, ValueError):
                meta = {}
        exe: Optional[Path] = None
        rel_server = meta.get("server")
        if isinstance(rel_server, str) and rel_server.strip():
            candidate = entry / rel_server
            if candidate.is_file():
                exe = candidate
        if exe is None:
            try:
                matches = [p for p in entry.rglob(pattern) if p.is_file()]
            except OSError:
                matches = []
            if matches:
                exe = matches[0]
        if exe is None:
            continue
        tag = str(meta.get("tag") or entry.name)
        name = str(meta.get("name") or entry.name)
        kind = str(meta.get("kind") or _kind_from_name(name))
        meta_source = str(meta.get("source") or "").strip().lower()
        source = "standalone (unsloth)" if meta_source == "unsloth" else "standalone"
        version = parse_build_version(tag)
        vendor_dirs = [exe.parent] if _has_shared_libs(exe.parent) else []
        found.append(
            Backend(
                server=exe,
                name=name,
                kind=kind,
                version=version,
                source=source,
                vendor_dirs=vendor_dirs,
            )
        )
    return found


def _standalone_backends() -> List[Backend]:
    candidates: List[Tuple[Path, str]] = []
    env_path = os.environ.get("LLAMA_SERVER")
    if env_path:
        candidates.append((Path(env_path).expanduser(), "LLAMA_SERVER"))
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        exe_name = "llama-server.exe" if IS_WINDOWS else "llama-server"
        candidates.append((exe_dir / exe_name, "bundled"))
        candidates.append((exe_dir / "llama.cpp" / exe_name, "bundled"))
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
        if backend.kind == "cpu" and source not in ("LLAMA_SERVER", "bundled"):
            backend.kind = "system"
        found.append(backend)
    return found


def find_backends(system: SystemInfo) -> List[Backend]:
    all_backends = _unsloth_backends() + _lmstudio_backends() + _downloaded_backends() + _standalone_backends()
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


def _lmstudio_settings_paths() -> List[Path]:
    paths: List[Path] = []
    for home in _lmstudio_homes():
        paths.append(home / "settings.json")
        paths.append(home / ".internal" / "app-settings.json")
    if IS_WINDOWS:
        for env_key in ("APPDATA", "LOCALAPPDATA"):
            base = os.environ.get(env_key)
            if base:
                paths.append(Path(base) / "LM Studio" / "settings.json")
    elif IS_MACOS:
        paths.append(Path.home() / "Library" / "Application Support" / "LM Studio" / "settings.json")
    else:
        xdg = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
        paths.append(Path(xdg) / "LM Studio" / "settings.json")

    deduped: List[Path] = []
    seen = set()
    for p in paths:
        key = str(p).lower()
        if key not in seen:
            seen.add(key)
            deduped.append(p)
    return deduped


def _extract_dir_values(obj: Any, depth: int = 0) -> List[Path]:
    """Recursively collect directory paths stored under known model-folder keys."""
    if depth > 4:
        return []
    found: List[Path] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            low = str(key).lower().replace("_", "").replace("-", "")
            if low in _LMSTUDIO_DIR_KEYS:
                if isinstance(value, str) and value.strip():
                    found.append(Path(value.strip()).expanduser())
                elif isinstance(value, list):
                    for item in value:
                        if isinstance(item, str) and item.strip():
                            found.append(Path(item.strip()).expanduser())
            elif isinstance(value, (dict, list)):
                found.extend(_extract_dir_values(value, depth + 1))
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                found.extend(_extract_dir_values(item, depth + 1))
    return found


def _lmstudio_settings_model_dirs() -> List[Path]:
    found: List[Path] = []
    for path in _lmstudio_settings_paths():
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            continue
        found.extend(_extract_dir_values(data))
    return found


def _lmstudio_settings() -> Dict:
    """Return the first readable LM Studio settings.json dictionary."""
    for path in _lmstudio_settings_paths():
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            continue
    return {}


def _common_tool_model_dirs() -> List[Path]:
    home = Path.home()
    dirs = [
        home / "models",
        home / "Models",
        home / "gguf",
        home / "GGUF",
        home / "AI" / "Models",
        home / "ai" / "models",
        home / ".cache" / "llama.cpp",
        home / "jan" / "models",
        Path.cwd() / "models",
    ]
    if IS_WINDOWS:
        local = os.environ.get("LOCALAPPDATA")
        if local:
            dirs.append(Path(local) / "nomic.ai" / "GPT4All")
    elif IS_MACOS:
        dirs.append(home / "Library" / "Application Support" / "nomic.ai" / "GPT4All")
    else:
        xdg_data = os.environ.get("XDG_DATA_HOME") or str(home / ".local" / "share")
        dirs.append(Path(xdg_data) / "nomic.ai" / "GPT4All")
    if getattr(sys, "frozen", False):
        dirs.append(Path(sys.executable).resolve().parent / "models")
    return dirs


def find_model_dirs(extra: Sequence[Path] = ()) -> Tuple[List[Path], List[str]]:
    notes: List[str] = []
    candidates: List[Path] = []
    extra_paths = [Path(path).expanduser() for path in extra]

    candidates.extend(extra_paths)

    env_dirs = os.environ.get("GGUF_DIRS", "")
    for part in env_dirs.split(os.pathsep):
        if part.strip():
            candidates.append(Path(part).expanduser())

    candidates.extend(saved_model_dirs())
    candidates.extend(_lmstudio_settings_model_dirs())

    for lm_home in _lmstudio_homes():
        candidates.append(lm_home / "models")

    candidates.extend(_common_tool_model_dirs())

    extra_keys = set()
    for p in extra_paths:
        try:
            extra_keys.add(str(p.resolve()).lower())
        except OSError:
            extra_keys.add(str(p).lower())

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
        elif key in extra_keys:
            notes.append(f"model directory does not exist: {candidate}")
    return result, notes


def _fixed_drives() -> List[Path]:
    """Return local fixed drive roots (Windows) or standard user roots (POSIX)."""
    if IS_WINDOWS:
        drives: List[Path] = []
        try:
            kernel32 = ctypes.windll.kernel32
            bitmask = kernel32.GetLogicalDrives()
            for idx in range(26):
                if not (bitmask & (1 << idx)):
                    continue
                letter = chr(ord("A") + idx)
                root = f"{letter}:\\"
                # 3 == DRIVE_FIXED; avoid stalling on optical or disconnected network drives.
                if kernel32.GetDriveTypeW(root) == 3:
                    path = Path(root)
                    if path.is_dir():
                        drives.append(path)
        except Exception:
            for letter in "CDEFGHIJKLMNOPQRSTUVWXYZ":
                path = Path(f"{letter}:\\")
                if path.is_dir():
                    drives.append(path)
        return drives

    roots: List[Path] = [Path.home()]
    for base in (Path("/mnt"), Path("/media"), Path("/Volumes")):
        if base.is_dir():
            try:
                for child in sorted(base.iterdir()):
                    if child.is_dir() and not child.name.startswith("."):
                        roots.append(child)
            except OSError:
                pass
    return roots


def _dir_has_gguf(root: Path, max_depth: int = 5) -> bool:
    """Return True as soon as a single .gguf file is found inside root."""
    stack: List[Tuple[Path, int]] = [(root, 0)]
    while stack:
        current, depth = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    name = entry.name
                    if name.startswith("."):
                        continue
                    try:
                        if entry.is_file(follow_symlinks=False):
                            if name.lower().endswith(".gguf"):
                                return True
                        elif entry.is_dir(follow_symlinks=False) and depth < max_depth:
                            if name.lower() not in _SKIP_SCAN_DIRS:
                                stack.append((Path(entry.path), depth + 1))
                    except OSError:
                        continue
        except OSError:
            continue
    return False


def _is_model_hint_dir(name: str) -> bool:
    low = name.lower().strip()
    if low in _MODEL_HINT_NAMES:
        return True
    return any(tok in low for tok in ("gguf", "lmstudio", "lm-studio", "llama", "models"))


def quick_scan_model_dirs(
    roots: Optional[Sequence[Path]] = None,
    max_depth: int = 3,
) -> List[Path]:
    """Fast, shallow scan across local drives for common AI/model folders containing GGUFs."""
    search_roots = list(roots) if roots is not None else _fixed_drives()
    found: List[Path] = []
    seen = set()

    def add_dir(path: Path) -> None:
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        key = str(resolved).lower()
        if key not in seen:
            seen.add(key)
            found.append(resolved)

    for root in search_roots:
        if not root.is_dir():
            continue
        queue: List[Tuple[Path, int, bool]] = [(root, 0, False)]
        while queue:
            current, depth, inside_hint = queue.pop(0)
            try:
                entries = list(os.scandir(current))
            except OSError:
                continue

            has_direct_gguf = False
            subdirs: List[Path] = []
            for entry in entries:
                name = entry.name
                if name.startswith("."):
                    continue
                low = name.lower()
                try:
                    if entry.is_file(follow_symlinks=False):
                        if low.endswith(".gguf"):
                            has_direct_gguf = True
                    elif entry.is_dir(follow_symlinks=False):
                        if low not in _SKIP_SCAN_DIRS:
                            subdirs.append(Path(entry.path))
                except OSError:
                    continue

            if has_direct_gguf and depth > 0:
                add_dir(current)
                continue

            if depth >= max_depth:
                continue

            for sub in subdirs:
                hint = _is_model_hint_dir(sub.name)
                if hint:
                    # Check if this named AI/Models folder holds GGUFs (possibly in nested subdirs).
                    # If it is a broad container like "AI", prefer a more specific "AI/Models" child if present.
                    if sub.name.lower() in ("ai", "llm", "llms", "ml", "lmstudio", "lm-studio", "lm studio") and depth + 1 < max_depth:
                        queue.append((sub, depth + 1, True))
                    elif _dir_has_gguf(sub, max_depth=5):
                        add_dir(sub)
                elif depth == 0 or inside_hint:
                    # Descend one level from drive root or inside an AI container (e.g. E:\AI\CustomModels).
                    if inside_hint and _dir_has_gguf(sub, max_depth=4):
                        add_dir(sub)
                    elif depth < 2:
                        queue.append((sub, depth + 1, inside_hint))

    return found


def deep_scan_gguf_dirs(
    roots: Optional[Sequence[Path]] = None,
    max_depth: int = 6,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> List[Path]:
    """Broader user-initiated scan across local drives for directories containing .gguf files."""
    search_roots = list(roots) if roots is not None else _fixed_drives()
    found: List[Path] = []
    seen = set()
    visited = 0

    try:
        for root in search_roots:
            if not root.is_dir():
                continue
            stack: List[Tuple[Path, int]] = [(root, 0)]
            while stack:
                current, depth = stack.pop()
                visited += 1
                if progress and (visited == 1 or visited % 50 == 0):
                    progress(visited, visited, str(current))
                try:
                    entries = list(os.scandir(current))
                except OSError:
                    continue
                has_gguf = False
                subdirs: List[Path] = []
                for entry in entries:
                    name = entry.name
                    if name.startswith("."):
                        continue
                    low = name.lower()
                    try:
                        if entry.is_file(follow_symlinks=False):
                            if low.endswith(".gguf"):
                                has_gguf = True
                        elif entry.is_dir(follow_symlinks=False) and depth < max_depth:
                            if low not in _SKIP_SCAN_DIRS:
                                subdirs.append(Path(entry.path))
                    except OSError:
                        continue
                if has_gguf:
                    try:
                        resolved = current.resolve()
                    except OSError:
                        resolved = current
                    key = str(resolved).lower()
                    if key not in seen:
                        seen.add(key)
                        found.append(resolved)
                for sub in reversed(subdirs):
                    stack.append((sub, depth + 1))
    except KeyboardInterrupt:
        pass
    return found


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
