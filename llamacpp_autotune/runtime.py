"""Download and manage standalone llama.cpp runtimes (official and Unsloth, stdlib only)."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import tarfile
import tempfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import __version__
from .sysinfo import SystemInfo
from .util import AutotuneError, IS_MACOS, IS_WINDOWS, cache_dir, write_json

DEFAULT_RELEASE_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
UNSLOTH_RELEASE_API = "https://api.github.com/repos/unslothai/llama.cpp/releases/latest"

CUDA_VER_RE = re.compile(r"cuda[-_]?(\d+(?:\.\d+)?)", re.IGNORECASE)
BUILD_NUM_RE = re.compile(r"b(\d+)", re.IGNORECASE)
ARCHIVE_EXTS = (".zip", ".tar.gz", ".tgz")


@dataclass
class ReleaseAsset:
    name: str
    url: str
    size: int = 0


@dataclass
class ReleasePlan:
    tag: str
    kind: str
    main_asset: ReleaseAsset
    runtime_asset: Optional[ReleaseAsset] = None
    cuda_version: str = ""
    source: str = "official"

    @property
    def total_bytes(self) -> int:
        return self.main_asset.size + (self.runtime_asset.size if self.runtime_asset else 0)

    @property
    def assets(self) -> List[ReleaseAsset]:
        items = [self.main_asset]
        if self.runtime_asset:
            items.append(self.runtime_asset)
        return items


def runtimes_dir() -> Path:
    return cache_dir() / "runtimes"


def _parse_ver(text: str) -> Tuple[int, int]:
    parts = re.findall(r"\d+", text or "")
    if not parts:
        return (0, 0)
    major = int(parts[0])
    minor = int(parts[1]) if len(parts) > 1 else 0
    return (major, minor)


def _normalize_os(system: SystemInfo) -> str:
    name = (system.os_name or "").lower()
    if "darwin" in name or "mac" in name:
        return "macos"
    if name.startswith("win") or "windows" in name:
        return "win"
    return "ubuntu"


def _normalize_arch(system: SystemInfo) -> str:
    arch = (system.arch or "").lower()
    if any(tok in arch for tok in ("arm64", "aarch64")):
        return "arm64"
    return "x64"


def _is_archive(name: str) -> bool:
    low = name.lower()
    if any(bad in low for bad in ("sha256", ".sig", ".asc", "xcframework", "debug", "symbols")):
        return False
    return low.endswith(ARCHIVE_EXTS)


def _extract_assets(release: Dict[str, Any]) -> List[ReleaseAsset]:
    raw_assets = release.get("assets") or []
    result: List[ReleaseAsset] = []
    for item in raw_assets:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "")
        url = str(item.get("browser_download_url") or "")
        size = int(item.get("size") or 0)
        if name and url and _is_archive(name):
            result.append(ReleaseAsset(name=name, url=url, size=size))
    return result


def _matches_platform(name: str, os_tag: str, arch_tag: str) -> bool:
    low = name.lower()
    os_markers = {
        "win": ("-bin-win-", "-windows-"),
        "ubuntu": ("-bin-ubuntu-", "-linux-"),
        "macos": ("-bin-macos-", "-macos-"),
    }.get(os_tag, (f"-bin-{os_tag}-",))
    if not any(marker in low for marker in os_markers):
        return False
    if arch_tag == "arm64":
        return "arm64" in low or "aarch64" in low
    return "x64" in low or "x86_64" in low or ("arm64" not in low and "aarch64" not in low and "arm" not in low)


def _cuda_kind(ver: Tuple[int, int]) -> str:
    if ver[0] >= 13:
        return "cuda13"
    if ver[0] >= 12:
        return "cuda12"
    return "cuda"


def _pick_cuda_asset(
    main_assets: Sequence[ReleaseAsset],
    cudart_assets: Sequence[ReleaseAsset],
    os_tag: str,
    arch_tag: str,
    driver_cuda: str,
) -> Optional[Tuple[ReleaseAsset, Optional[ReleaseAsset], str, str]]:
    candidates: List[Tuple[Tuple[int, int], int, str, ReleaseAsset]] = []
    for asset in main_assets:
        low = asset.name.lower()
        if not _matches_platform(asset.name, os_tag, arch_tag):
            continue
        match = CUDA_VER_RE.search(asset.name)
        if not match:
            continue
        ver_str = match.group(1)
        # Prefer self-contained "portable" archives (e.g. Unsloth CUDA builds),
        # then "newer" / standard builds, avoiding "legacy" when a better build exists.
        flavor_score = 0
        if "portable" in low:
            flavor_score = 30
        elif "newer" in low:
            flavor_score = 20
        elif "older" in low:
            flavor_score = 10
        elif "legacy" in low:
            flavor_score = -10
        candidates.append((_parse_ver(ver_str), flavor_score, ver_str, asset))
    if not candidates:
        return None

    driver_ver = _parse_ver(driver_cuda)
    if driver_ver > (0, 0):
        compatible = [item for item in candidates if item[0] <= driver_ver]
        if compatible:
            compatible.sort(key=lambda item: (item[0], item[1]), reverse=True)
            chosen_ver, _flavor, ver_str, main_asset = compatible[0]
        else:
            # Driver is older than every published CUDA build; do not pick an incompatible newer CUDA.
            return None
    else:
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        chosen_ver, _flavor, ver_str, main_asset = candidates[0]

    # Self-contained portable archives already bundle the CUDA runtime libraries.
    if "portable" in main_asset.name.lower():
        return main_asset, None, _cuda_kind(chosen_ver), ver_str

    # Look for a matching cudart archive for the same OS, arch and CUDA version.
    runtime_asset: Optional[ReleaseAsset] = None
    for asset in cudart_assets:
        if not _matches_platform(asset.name, os_tag, arch_tag):
            continue
        match = CUDA_VER_RE.search(asset.name)
        if match and _parse_ver(match.group(1)) == chosen_ver:
            runtime_asset = asset
            break
    if runtime_asset is None:
        # Fallback: match same major CUDA version if exact minor tag differs.
        for asset in cudart_assets:
            if not _matches_platform(asset.name, os_tag, arch_tag):
                continue
            match = CUDA_VER_RE.search(asset.name)
            if match and _parse_ver(match.group(1))[0] == chosen_ver[0]:
                runtime_asset = asset
                break

    return main_asset, runtime_asset, _cuda_kind(chosen_ver), ver_str


def _pick_vulkan_asset(
    main_assets: Sequence[ReleaseAsset],
    os_tag: str,
    arch_tag: str,
) -> Optional[ReleaseAsset]:
    for asset in main_assets:
        if _matches_platform(asset.name, os_tag, arch_tag) and "vulkan" in asset.name.lower():
            return asset
    return None


def _pick_cpu_asset(
    main_assets: Sequence[ReleaseAsset],
    os_tag: str,
    arch_tag: str,
) -> Optional[ReleaseAsset]:
    excluded = ("cuda", "vulkan", "rocm", "hip", "sycl", "kompute", "opencl", "rpc", "musa", "cann")
    candidates: List[Tuple[int, ReleaseAsset]] = []
    for asset in main_assets:
        low = asset.name.lower()
        if not _matches_platform(asset.name, os_tag, arch_tag):
            continue
        if any(tok in low for tok in excluded):
            continue
        score = 50
        if "cpu" in low:
            score += 20
        if "avx2" in low:
            score += 15
        elif "avx512" in low:
            score += 5
        elif "noavx" in low:
            score -= 10
        if low.endswith(".zip") and os_tag == "win":
            score += 5
        if low.endswith((".tar.gz", ".tgz")) and os_tag != "win":
            score += 5
        candidates.append((score, asset))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def select_release_assets(
    release: Dict[str, Any],
    system: SystemInfo,
    prefer: Optional[str] = None,
    source: str = "official",
) -> ReleasePlan:
    """Pick the best llama.cpp release archive(s) for this machine (official or Unsloth)."""
    tag = str(release.get("tag_name") or "latest").strip() or "latest"
    assets = _extract_assets(release)
    main_assets = [a for a in assets if a.name.lower().startswith(("llama-", "app-"))]
    cudart_assets = [a for a in assets if a.name.lower().startswith("cudart-")]

    os_tag = _normalize_os(system)
    arch_tag = _normalize_arch(system)
    pref = (prefer or "auto").lower().strip()

    if os_tag == "macos":
        asset = _pick_cpu_asset(main_assets, os_tag, arch_tag)
        if not asset:
            raise AutotuneError(f"No {source} llama.cpp macOS ({arch_tag}) binary found in release {tag}.")
        return ReleasePlan(tag=tag, kind="metal", main_asset=asset, source=source)

    if pref in ("auto", "cuda") and system.gpus:
        picked = _pick_cuda_asset(main_assets, cudart_assets, os_tag, arch_tag, system.cuda_driver)
        if picked:
            main_asset, runtime_asset, kind, cuda_ver = picked
            return ReleasePlan(
                tag=tag,
                kind=kind,
                main_asset=main_asset,
                runtime_asset=runtime_asset,
                cuda_version=cuda_ver,
                source=source,
            )
        if pref == "cuda":
            raise AutotuneError(
                f"No compatible CUDA binary found in {source} llama.cpp release {tag} "
                f"(driver CUDA: {system.cuda_driver or 'unknown'}). Try --runtime-kind vulkan or cpu."
            )

    if pref in ("auto", "vulkan"):
        vulkan = _pick_vulkan_asset(main_assets, os_tag, arch_tag)
        if vulkan:
            return ReleasePlan(tag=tag, kind="vulkan", main_asset=vulkan, source=source)
        if pref == "vulkan":
            raise AutotuneError(f"No Vulkan binary found in {source} llama.cpp release {tag} for {os_tag}-{arch_tag}.")

    cpu = _pick_cpu_asset(main_assets, os_tag, arch_tag)
    if cpu:
        return ReleasePlan(tag=tag, kind="cpu", main_asset=cpu, source=source)

    raise AutotuneError(f"No compatible {source} llama.cpp binary found in release {tag} for {os_tag}-{arch_tag}.")


def _pick_release_with_binaries(data: Any) -> Dict[str, Any]:
    if isinstance(data, dict):
        return data
    if isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                continue
            if item.get("draft"):
                continue
            if _extract_assets(item):
                return item
        for item in data:
            if isinstance(item, dict) and _extract_assets(item):
                return item
        raise AutotuneError("No llama.cpp release with prebuilt binary archives was found.")
    raise AutotuneError("Unexpected response from GitHub releases API.")


def fetch_latest_release(
    api_url: Optional[str] = None,
    source: str = "official",
    timeout: float = 30,
) -> Dict[str, Any]:
    default_url = UNSLOTH_RELEASE_API if source == "unsloth" else DEFAULT_RELEASE_API
    url = api_url or os.environ.get("AUTOTUNE_LLAMA_RELEASE_URL") or default_url
    headers = {
        "User-Agent": f"llamacpp-autotune/{__version__}",
        "Accept": "application/vnd.github+json",
    }
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
            data = json.loads(body)
            return _pick_release_with_binaries(data)
    except urllib.error.HTTPError as exc:
        raise AutotuneError(f"Failed to query llama.cpp releases (HTTP {exc.code}): {exc.reason}") from None
    except urllib.error.URLError as exc:
        raise AutotuneError(f"Cannot reach GitHub to fetch llama.cpp releases: {exc.reason}") from None
    except ValueError as exc:
        raise AutotuneError(f"Invalid JSON from GitHub releases API: {exc}") from None


def _download_file(
    url: str,
    dest: Path,
    expected_size: int = 0,
    progress: Optional[Callable[[int, int, str], None]] = None,
    label: str = "",
    timeout: float = 120,
) -> Path:
    headers = {"User-Agent": f"llamacpp-autotune/{__version__}"}
    req = urllib.request.Request(url, headers=headers)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    downloaded = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
            header_len = resp.headers.get("Content-Length")
            total = int(header_len) if header_len and header_len.isdigit() else expected_size
            total_units = max(1, total)
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if progress:
                    progress(min(downloaded, total_units), total_units, label or dest.name)
            if progress:
                progress(total_units, total_units, label or dest.name)
        tmp.replace(dest)
        return dest
    except urllib.error.HTTPError as exc:
        raise AutotuneError(f"Download failed (HTTP {exc.code}) for {url}") from None
    except urllib.error.URLError as exc:
        raise AutotuneError(f"Download failed for {url}: {exc.reason}") from None
    except OSError as exc:
        raise AutotuneError(f"Failed writing downloaded file {dest}: {exc}") from None
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _safe_extract_zip(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with zipfile.ZipFile(archive, "r") as zf:
        for info in zf.infolist():
            target = (dest / info.filename).resolve()
            if not str(target).startswith(str(dest_resolved) + os.sep) and target != dest_resolved:
                raise AutotuneError(f"Refusing to extract unsafe archive member: {info.filename}")
        zf.extractall(dest)


def _safe_extract_tar(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with tarfile.open(archive, "r:*") as tf:
        members = tf.getmembers()
        for member in members:
            target = (dest / member.name).resolve()
            if not str(target).startswith(str(dest_resolved) + os.sep) and target != dest_resolved:
                raise AutotuneError(f"Refusing to extract unsafe archive member: {member.name}")
            if member.issym() or member.islnk():
                link_base = target.parent if member.issym() else dest
                link_target = (link_base / member.linkname).resolve()
                if not str(link_target).startswith(str(dest_resolved) + os.sep) and link_target != dest_resolved:
                    raise AutotuneError(f"Refusing to extract unsafe archive link: {member.name}")
        if hasattr(tarfile, "tar_filter"):
            tf.extractall(dest, members=members, filter="tar")
        else:
            tf.extractall(dest, members=members)


def extract_archive(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    low = archive.name.lower()
    try:
        if low.endswith(".zip"):
            _safe_extract_zip(archive, dest)
        elif low.endswith((".tar.gz", ".tgz", ".tar")):
            _safe_extract_tar(archive, dest)
        else:
            raise AutotuneError(f"Unsupported archive format: {archive.name}")
    except (zipfile.BadZipFile, tarfile.TarError, OSError) as exc:
        raise AutotuneError(f"Failed to extract {archive.name}: {exc}") from None


def _find_server_binary(root: Path) -> Optional[Path]:
    target = "llama-server.exe" if IS_WINDOWS else "llama-server"
    for path in root.rglob(target):
        if path.is_file():
            return path
    return None


def _copy_runtime_libs(src_dir: Path, dst_dir: Path) -> None:
    """Copy extracted runtime shared libraries (DLL / .so / .dylib) beside llama-server."""
    lib_exts = (".dll", ".so", ".dylib")
    for item in src_dir.rglob("*"):
        if not item.is_file():
            continue
        low = item.name.lower()
        if any(ext in low for ext in lib_exts):
            target = dst_dir / item.name
            if not target.exists():
                shutil.copy2(item, target)


def parse_build_version(tag: str) -> Tuple[int, int, int]:
    match = BUILD_NUM_RE.search(tag or "")
    if match:
        return (0, int(match.group(1)), 0)
    parts = re.findall(r"\d+", tag or "")
    if len(parts) >= 3:
        return (int(parts[0]), int(parts[1]), int(parts[2]))
    if len(parts) == 2:
        return (int(parts[0]), int(parts[1]), 0)
    if len(parts) == 1:
        return (0, int(parts[0]), 0)
    return (0, 0, 0)


def download_runtime(
    system: SystemInfo,
    prefer: Optional[str] = None,
    source: str = "official",
    dest_root: Optional[Path] = None,
    release: Optional[Dict[str, Any]] = None,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[Path, ReleasePlan]:
    """Download and install a standalone llama.cpp runtime (official or Unsloth).

    Returns (llama_server_path, release_plan).
    """
    clean_source = "unsloth" if str(source).lower() == "unsloth" else "official"
    rel = release if release is not None else fetch_latest_release(source=clean_source)
    plan = select_release_assets(rel, system, prefer=prefer, source=clean_source)

    root = Path(dest_root) if dest_root is not None else runtimes_dir()
    root.mkdir(parents=True, exist_ok=True)
    safe_tag = re.sub(r"[^A-Za-z0-9._-]+", "-", plan.tag).strip("-") or "latest"
    prefix = "unsloth-llama.cpp" if clean_source == "unsloth" else "llama.cpp"
    install_dir = root / f"{prefix}-{safe_tag}-{plan.kind}"

    with tempfile.TemporaryDirectory(prefix="autotune-dl-", dir=str(root)) as tmp_str:
        tmp_dir = Path(tmp_str)
        main_archive = tmp_dir / plan.main_asset.name
        _download_file(
            plan.main_asset.url,
            main_archive,
            expected_size=plan.main_asset.size,
            progress=progress,
            label=plan.main_asset.name,
        )
        extract_dir = tmp_dir / "extracted"
        extract_archive(main_archive, extract_dir)

        server = _find_server_binary(extract_dir)
        if not server:
            raise AutotuneError(f"Archive {plan.main_asset.name} did not contain llama-server.")

        if plan.runtime_asset is not None:
            rt_archive = tmp_dir / plan.runtime_asset.name
            _download_file(
                plan.runtime_asset.url,
                rt_archive,
                expected_size=plan.runtime_asset.size,
                progress=progress,
                label=plan.runtime_asset.name,
            )
            rt_extract = tmp_dir / "cudart"
            extract_archive(rt_archive, rt_extract)
            _copy_runtime_libs(rt_extract, server.parent)

        if not IS_WINDOWS:
            try:
                server.chmod(server.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            except OSError:
                pass

        if install_dir.exists():
            shutil.rmtree(install_dir, ignore_errors=True)
        shutil.move(str(extract_dir), str(install_dir))

    installed_server = _find_server_binary(install_dir)
    if not installed_server:
        raise AutotuneError(f"Installed runtime in {install_dir} is missing llama-server.")

    write_json(
        install_dir / "runtime-meta.json",
        {
            "source": clean_source,
            "tag": plan.tag,
            "kind": plan.kind,
            "cuda_version": plan.cuda_version,
            "name": f"{prefix}-{plan.tag}-{plan.kind}",
            "server": str(installed_server.relative_to(install_dir)),
            "assets": [asset.name for asset in plan.assets],
        },
    )
    return installed_server, plan
