#!/usr/bin/env python3
"""Build a standalone executable or portable directory bundle using PyInstaller.

Usage:
    # Single-file executable (Linux/macOS default)
    python packaging/build_exe.py --mode onefile

    # Portable directory bundle packed into a .zip (recommended on Windows:
    # faster startup, far fewer AV false positives, ready for SignPath signing)
    python packaging/build_exe.py --mode onedir --zip --name llamacpp-autotune-windows-x64

Requires PyInstaller (build-time only; the application itself has zero runtime
dependencies):
    pip install pyinstaller
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llamacpp_autotune import __version__


def default_artifact_name() -> str:
    sys_name = platform.system().lower()
    arch = platform.machine().lower()
    if "darwin" in sys_name or "mac" in sys_name:
        os_tag = "macos"
    elif sys_name.startswith("win") or "windows" in sys_name:
        os_tag = "windows"
    else:
        os_tag = "linux"

    if any(tok in arch for tok in ("arm64", "aarch64")):
        arch_tag = "arm64"
    else:
        arch_tag = "x64"
    return f"llamacpp-autotune-{os_tag}-{arch_tag}"


def parse_version_quad(version: str) -> Tuple[int, int, int, int]:
    parts = [int(x) for x in re.findall(r"\d+", version or "")[:4]]
    while len(parts) < 4:
        parts.append(0)
    return (parts[0], parts[1], parts[2], parts[3])


def render_windows_version_info(
    version: str = __version__,
    original_filename: str = "llamacpp-autotune.exe",
) -> str:
    """Render a PyInstaller VSVersionInfo resource file for Windows PE metadata."""
    quad = parse_version_quad(version)
    ver_str = ".".join(str(x) for x in quad)
    return (
        "# UTF-8\n"
        "VSVersionInfo(\n"
        "  ffi=FixedFileInfo(\n"
        f"    filevers={quad!r},\n"
        f"    prodvers={quad!r},\n"
        "    mask=0x3F,\n"
        "    flags=0x0,\n"
        "    OS=0x40004,\n"
        "    fileType=0x1,\n"
        "    subtype=0x0,\n"
        "    date=(0, 0),\n"
        "  ),\n"
        "  kids=[\n"
        "    StringFileInfo([\n"
        "      StringTable(\n"
        "        '040904B0',\n"
        "        [\n"
        "          StringStruct('CompanyName', 'Sajjad Mosaheb (Open Source)'),\n"
        "          StringStruct('FileDescription', 'Hardware-aware llama.cpp auto-tuner and server launcher generator'),\n"
        f"          StringStruct('FileVersion', '{ver_str}'),\n"
        "          StringStruct('InternalName', 'llamacpp-autotune'),\n"
        "          StringStruct('LegalCopyright', 'Copyright (c) Sajjad Mosaheb. MIT License.'),\n"
        f"          StringStruct('OriginalFilename', '{original_filename}'),\n"
        "          StringStruct('ProductName', 'llamacpp-autotune'),\n"
        f"          StringStruct('ProductVersion', '{ver_str}'),\n"
        "        ],\n"
        "      )\n"
        "    ]),\n"
        "    VarFileInfo([VarStruct('Translation', [1033, 1200])]),\n"
        "  ],\n"
        ")\n"
    )


def build_command(
    name: str,
    dist_dir: Path,
    work_dir: Path,
    mode: str = "onefile",
    include_tk: bool = True,
    version_file: Optional[Path] = None,
) -> List[str]:
    mode_flag = "--onedir" if mode == "onedir" else "--onefile"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        mode_flag,
        "--console",
        "--clean",
        "--noconfirm",
        "--name",
        name,
        "--distpath",
        str(dist_dir),
        "--workpath",
        str(work_dir / "work"),
        "--specpath",
        str(work_dir),
        "--exclude-module",
        "unittest",
        "--exclude-module",
        "pydoc",
        "--exclude-module",
        "doctest",
        "--exclude-module",
        "test",
    ]
    if version_file is not None:
        cmd += ["--version-file", str(version_file)]
    if include_tk:
        cmd += ["--hidden-import", "tkinter", "--hidden-import", "tkinter.filedialog"]
    else:
        cmd += ["--exclude-module", "tkinter"]
    cmd.append(str(ROOT / "autotune.py"))
    return cmd


def pack_directory_zip(source_dir: Path, zip_path: Path, root_folder_name: str = "llamacpp-autotune") -> Path:
    """Create a deterministic portable .zip archive containing source_dir under root_folder_name."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in source_dir.rglob("*") if p.is_file())
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for file_path in files:
            rel = file_path.relative_to(source_dir)
            arcname = f"{root_folder_name}/{rel.as_posix()}"
            zf.write(file_path, arcname=arcname)
    return zip_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build standalone llamacpp-autotune binary or portable zip.")
    parser.add_argument("--name", default=default_artifact_name(), help="output artifact base name")
    parser.add_argument(
        "--mode",
        choices=("onefile", "onedir"),
        default=None,
        help="PyInstaller bundle mode (defaults to onedir when --zip is set, else onefile)",
    )
    parser.add_argument(
        "--zip",
        action="store_true",
        help="package the --onedir output into dist/<name>.zip (recommended on Windows)",
    )
    parser.add_argument("--dist", default=str(ROOT / "dist"), help="output dist directory")
    parser.add_argument("--work", default=str(ROOT / "build" / "pyinstaller"), help="temporary build directory")
    parser.add_argument("--no-tk", action="store_true", help="exclude tkinter folder picker for a smaller binary")
    parser.add_argument("--skip-smoke-test", action="store_true", help="do not run --version/--help smoke test")
    args = parser.parse_args()

    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        print("[ERROR] PyInstaller is not installed. Run: pip install pyinstaller", file=sys.stderr)
        return 1

    mode = args.mode or ("onedir" if args.zip else "onefile")
    if args.zip and mode != "onedir":
        print("[ERROR] --zip requires --mode onedir", file=sys.stderr)
        return 1

    dist_dir = Path(args.dist).resolve()
    work_dir = Path(args.work).resolve()
    dist_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    include_tk = not args.no_tk
    if include_tk:
        try:
            import tkinter  # noqa: F401
        except Exception:
            include_tk = False

    # In --onedir --zip mode, name the executable cleanly as llamacpp-autotune(.exe) inside the bundle.
    pyinstaller_name = "llamacpp-autotune" if (mode == "onedir" and args.zip) else args.name
    ext = ".exe" if os.name == "nt" else ""

    version_file: Optional[Path] = None
    if os.name == "nt":
        version_file = work_dir / "version_info.txt"
        version_file.write_text(
            render_windows_version_info(__version__, f"{pyinstaller_name}{ext}"),
            encoding="utf-8",
        )

    cmd = build_command(
        pyinstaller_name,
        dist_dir,
        work_dir,
        mode=mode,
        include_tk=include_tk,
        version_file=version_file,
    )
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(ROOT), check=True)

    if mode == "onedir":
        bundle_dir = dist_dir / pyinstaller_name
        binary = bundle_dir / f"{pyinstaller_name}{ext}"
    else:
        bundle_dir = dist_dir
        binary = dist_dir / f"{pyinstaller_name}{ext}"

    if not binary.is_file():
        print(f"[ERROR] Expected output binary was not created: {binary}", file=sys.stderr)
        return 1

    if not args.skip_smoke_test:
        env = dict(os.environ)
        env["AUTOTUNE_NO_PAUSE"] = "1"
        for flag in ("--version", "--help", "--system"):
            print(f"Smoke test: {binary.name} {flag}")
            subprocess.run([str(binary), flag], env=env, check=True)

    if args.zip:
        zip_path = dist_dir / f"{args.name}.zip"
        pack_directory_zip(bundle_dir, zip_path, root_folder_name="llamacpp-autotune")
        size_mb = zip_path.stat().st_size / (1024 * 1024)
        print(f"Built portable archive: {zip_path} ({size_mb:.1f} MiB)")
    else:
        size_mb = binary.stat().st_size / (1024 * 1024)
        print(f"Built: {binary} ({size_mb:.1f} MiB)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
