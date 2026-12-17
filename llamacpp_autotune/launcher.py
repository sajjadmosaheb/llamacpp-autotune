"""Generate ready-to-run .bat / .sh launchers and a JSON report."""

from __future__ import annotations

import shlex
import stat
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .args import ServerFlags, build_server_args, command_line
from .bench import BenchmarkReport
from .util import AutotuneError, IS_MACOS, IS_WINDOWS, slugify, timestamp, write_json


@dataclass
class LauncherResult:
    paths: List[Path] = field(default_factory=list)
    config_path: Optional[Path] = None
    command: List[str] = field(default_factory=list)
    port: int = 8080
    alias: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "paths": [str(p) for p in self.paths],
            "config": str(self.config_path) if self.config_path else None,
            "command": command_line(self.command),
            "port": self.port,
            "alias": self.alias,
        }


def _sanitize_echo(text: str) -> str:
    for char in ("%", "&", "<", ">", "|", "^"):
        text = text.replace(char, {"%": "%%"}.get(char, "^" + char))
    return text


def _bat_escape(text: str) -> str:
    return text.replace("%", "%%")


def _sh_dq(text: str) -> str:
    """Escape text for use inside a POSIX double-quoted string."""
    for char in ("\\", '"', "$", "`"):
        text = text.replace(char, "\\" + char)
    return text


def _windows_launcher(
    report: BenchmarkReport,
    args: Sequence[str],
    port: int,
    alias: str,
) -> str:
    model = report.model
    vendor = [str(p) for p in report.backend.vendor_dirs if p.is_dir()]
    lines = [
        "@echo off",
        "chcp 65001 >nul",
        f"title llama.cpp - {_sanitize_echo(model.name)}",
        "setlocal EnableExtensions",
    ]
    if vendor:
        lines.append('set "PATH=' + ";".join(_bat_escape(v) for v in vendor) + ';%PATH%"')
    lines += [
        "echo ============================================================",
        f"echo  {_sanitize_echo(model.name)}  ({_sanitize_echo(model.quant)})",
        f"echo  Model : {_sanitize_echo(str(model.path))}",
        f"echo  URL   : http://127.0.0.1:{port}/v1",
        f"echo  Config: {_sanitize_echo(report.best.describe())}",
        "echo ============================================================",
        "echo.",
    ]
    cmdline = subprocess.list2cmdline(list(args)).replace("%", "%%")
    lines.append(cmdline)
    lines += [
        "set \"RC=%errorlevel%\"",
        "echo.",
        "if not \"%RC%\"==\"0\" (",
        "  echo [ERROR] llama-server exited with code %RC%.",
        f"  echo Check that no other server is using port {port}.",
        ")",
        "pause",
        "endlocal",
    ]
    return "\r\n".join(lines) + "\r\n"


def _posix_launcher(
    report: BenchmarkReport,
    args: Sequence[str],
    port: int,
    alias: str,
) -> str:
    model = report.model
    vendor = [str(p) for p in report.backend.vendor_dirs if p.is_dir()]
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
    ]
    if vendor:
        lib_var = "DYLD_LIBRARY_PATH" if IS_MACOS else "LD_LIBRARY_PATH"
        lines.append(
            "export "
            + lib_var
            + '="'
            + _sh_dq(":".join(vendor))
            + "${"
            + lib_var
            + ':+:$'
            + lib_var
            + '}"'
        )
    lines += [
        "echo " + shlex.quote("============================================================"),
        "echo " + shlex.quote(f" {model.name}  ({model.quant})"),
        "echo " + shlex.quote(f" Model : {model.path}"),
        "echo " + shlex.quote(f" URL   : http://127.0.0.1:{port}/v1"),
        "echo " + shlex.quote(f" Config: {report.best.describe()}"),
        "echo " + shlex.quote("============================================================"),
        "echo",
        f'if [[ ! -f {shlex.quote(str(model.path))} ]]; then',
        '  echo "[ERROR] model file not found" >&2',
        "  exit 1",
        "fi",
        f'if [[ ! -x {shlex.quote(str(report.backend.server))} ]]; then',
        '  echo "[ERROR] llama-server is not executable" >&2',
        "  exit 1",
        "fi",
        "",
        "exec " + shlex.join(list(args)),
        "",
    ]
    return "\n".join(lines)


def generate_launchers(
    report: BenchmarkReport,
    out_dir: Path,
    port: int = 8080,
    alias: Optional[str] = None,
    flags: Optional[ServerFlags] = None,
    mmproj: bool = False,
    target_os: Optional[str] = None,
) -> LauncherResult:
    if not (1 <= port <= 65535):
        raise AutotuneError(f"invalid port {port}")
    out_dir = Path(out_dir)
    launcher_dir = out_dir / "launchers"
    config_dir = out_dir / "configs"
    launcher_dir.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)

    alias = alias or report.model.alias
    flags = flags or report.backend.flags or ServerFlags()
    args = build_server_args(
        report.backend.server,
        report.model,
        report.best,
        report.ctx,
        port,
        alias,
        flags,
        mmproj=mmproj,
    )

    target = target_os or ("windows" if IS_WINDOWS else "linux")
    result = LauncherResult(command=args, port=port, alias=alias)
    if target == "windows":
        content = _windows_launcher(report, args, port, alias)
        path = launcher_dir / f"run-{slugify(alias)}.bat"
        path.write_text(content, encoding="utf-8", newline="")
        result.paths.append(path)
    else:
        content = _posix_launcher(report, args, port, alias)
        path = launcher_dir / f"run-{slugify(alias)}.sh"
        path.write_text(content, encoding="utf-8", newline="\n")
        try:
            path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        except OSError:
            pass
        result.paths.append(path)

    payload = report.to_dict()
    payload["launcher"] = {
        "port": port,
        "alias": alias,
        "command": command_line(args),
        "paths": [str(p) for p in result.paths],
    }
    config_path = config_dir / f"{slugify(alias)}.json"
    write_json(config_path, payload)
    result.config_path = config_path
    return result


def print_summary(ui: Any, report: BenchmarkReport, result: LauncherResult) -> None:
    ui.section("done", "your fastest configuration")
    ui.kv(
        [
            ("Model", f"{report.model.name} · {report.model.quant}"),
            ("Best config", report.best.describe()),
            (
                "Speed",
                f"{report.best_sample.tok_s:.1f} tok/s"
                if report.best_sample.tok_s
                else "not measured (dry run)",
            ),
            ("Context", f"{report.ctx:,} tokens"),
            ("Threads", f"{report.threads} / {report.threads_batch}"),
            (
                "VRAM free",
                f"{report.best_sample.vram_free_mib} MiB"
                if report.best_sample.vram_free_mib is not None
                else "not measured",
            ),
            ("Launcher", str(result.paths[0]) if result.paths else "?"),
            ("Report", str(result.config_path) if result.config_path else "?"),
        ]
    )
    ui.hint("")
    ui.hint("Run the launcher, then point OpenCode/Cline/Continue at:")
    ui.hint(f"  Base URL : http://127.0.0.1:{result.port}/v1")
    ui.hint("  API key  : local (anything)")
    ui.hint(f"  Model    : {result.alias}")
