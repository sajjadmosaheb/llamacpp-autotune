#!/usr/bin/env python3
"""Build a standalone single-file executable using PyInstaller.

Usage:
    python packaging/build_exe.py
    python packaging/build_exe.py --name llamacpp-autotune-windows-x64

Requires PyInstaller (build-time only; the application itself has zero runtime
dependencies):
    pip install pyinstaller
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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


def build_command(name: str, dist_dir: Path, work_dir: Path, include_tk: bool = True) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--onefile",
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
    if include_tk:
        cmd += ["--hidden-import", "tkinter", "--hidden-import", "tkinter.filedialog"]
    else:
        cmd += ["--exclude-module", "tkinter"]
    cmd.append(str(ROOT / "autotune.py"))
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(description="Build standalone llamacpp-autotune executable.")
    parser.add_argument("--name", default=default_artifact_name(), help="output binary base name")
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

    cmd = build_command(args.name, dist_dir, work_dir, include_tk=include_tk)
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(ROOT), check=True)

    ext = ".exe" if os.name == "nt" else ""
    binary = dist_dir / f"{args.name}{ext}"
    if not binary.is_file():
        print(f"[ERROR] Expected output binary was not created: {binary}", file=sys.stderr)
        return 1

    size_mb = binary.stat().st_size / (1024 * 1024)
    print(f"Built: {binary} ({size_mb:.1f} MiB)")

    if not args.skip_smoke_test:
        env = dict(os.environ)
        env["AUTOTUNE_NO_PAUSE"] = "1"
        for flag in ("--version", "--help", "--system"):
            print(f"Smoke test: {binary.name} {flag}")
            subprocess.run([str(binary), flag], env=env, check=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
