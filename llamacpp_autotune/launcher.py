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
from .util import AutotuneError, IS_MACOS, IS_WINDOWS, slugify, write_json


@dataclass
class LauncherResult:
    paths: List[Path] = field(default_factory=list)
    config_path: Optional[Path] = None
    readme_path: Optional[Path] = None
    folder: Optional[Path] = None
    command: List[str] = field(default_factory=list)
    port: int = 8080
    alias: str = ""
    mmproj: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "paths": [str(p) for p in self.paths],
            "config": str(self.config_path) if self.config_path else None,
            "readme": str(self.readme_path) if self.readme_path else None,
            "folder": str(self.folder) if self.folder else None,
            "command": command_line(self.command),
            "port": self.port,
            "alias": self.alias,
            "mmproj": self.mmproj,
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


def _write_text(path: Path, content: str, newline: str) -> None:
    # Path.write_text(newline=...) needs Python 3.10; the project supports 3.9.
    with open(path, "w", encoding="utf-8", newline=newline) as handle:
        handle.write(content)


def _windows_launcher(
    report: BenchmarkReport,
    args: Sequence[str],
    port: int,
    alias: str,
    mmproj: bool,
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
        f"echo  ID    : {_sanitize_echo(alias)}",
        f"echo  URL   : http://127.0.0.1:{port}/v1",
        f"echo  Config: {_sanitize_echo(report.best.describe())}",
        f"echo  Vision: {'on (projector on CPU)' if mmproj else 'off'}",
        "echo ============================================================",
        f"echo  Only one model can run at a time on port {port}.",
        "echo  Stop any other llama-server window before starting this one.",
        "echo.",
        f'netstat -ano | findstr /r /c:":{port} .*LISTENING" >nul',
        "if not errorlevel 1 (",
        f"  echo [ERROR] Port {port} is already in use.",
        "  echo Stop the other server first. Only one model can run at a time.",
        "  echo.",
        "  pause",
        "  exit /b 1",
        ")",
        "echo.",
    ]
    cmdline = subprocess.list2cmdline(list(args)).replace("%", "%%")
    lines.append(cmdline)
    lines += [
        'set "RC=%errorlevel%"',
        "echo.",
        'if not "%RC%"=="0" (',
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
    mmproj: bool,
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
        "echo " + shlex.quote(f" ID    : {alias}"),
        "echo " + shlex.quote(f" URL   : http://127.0.0.1:{port}/v1"),
        "echo " + shlex.quote(f" Config: {report.best.describe()}"),
        "echo " + shlex.quote(f" Vision: {'on (projector on CPU)' if mmproj else 'off'}"),
        "echo " + shlex.quote("============================================================"),
        "echo " + shlex.quote(f" Only one model can run at a time on port {port}."),
        "echo " + shlex.quote(" Stop any other llama-server before starting this one."),
        "echo",
        "# Refuse to start when another server already listens on the shared port.",
        "port_in_use() {",
        f'  if (exec 3<>"/dev/tcp/127.0.0.1/{port}") 2>/dev/null; then',
        "    return 0",
        "  fi",
        f'  if command -v ss >/dev/null 2>&1 && ss -ltn 2>/dev/null | grep -qE "[:.]{port}[[:space:]]"; then',
        "    return 0",
        "  fi",
        f"  if command -v lsof >/dev/null 2>&1 && lsof -nP -iTCP:{port} -sTCP:LISTEN >/dev/null 2>&1; then",
        "    return 0",
        "  fi",
        "  return 1",
        "}",
        "if port_in_use; then",
        f'  echo "[ERROR] Port {port} is already in use." >&2',
        '  echo "Stop the other server first. Only one model can run at a time." >&2',
        "  exit 1",
        "fi",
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


def _readme_text(
    report: BenchmarkReport,
    alias: str,
    port: int,
    mmproj: bool,
    launcher_name: str,
) -> str:
    model = report.model
    speed = (
        f"{report.best_sample.tok_s:.1f} tok/s"
        if report.best_sample.tok_s
        else "not measured (dry run)"
    )
    if launcher_name.endswith(".bat"):
        how = f"Double-click {launcher_name}, or run it from a terminal."
    else:
        how = f"Run ./{launcher_name} from a terminal, or double-click it where your file manager allows."
    lines = [
        f"{model.name} ({model.quant})",
        "=" * 60,
        "",
        "How to start",
        "------------",
        how,
        "Keep the window open while OpenCode is using the model.",
        "Press Ctrl+C or close the window to stop the server.",
        "",
        "Connection",
        "----------",
        f"Base URL : http://127.0.0.1:{port}/v1",
        "API key  : local (any value)",
        f"Model ID : {alias}",
        "",
        "Only one model can run at a time",
        "--------------------------------",
        f"Port {port} is shared by every generated server.",
        "Stop the current server window before starting another model.",
        "",
        "Configuration",
        "-------------",
        f"Best config : {report.best.describe()}",
        f"Context     : {report.ctx:,} tokens",
        f"Threads     : {report.threads} / {report.threads_batch}",
        f"Speed       : {speed}",
        f"Vision      : {'on (projector on CPU)' if mmproj else 'off'}",
        "",
        "OpenCode",
        "--------",
        f'opencode run --model local/{alias} "Hello"',
        "",
        "Full benchmark report: report.json",
        "",
    ]
    return "\n".join(lines)


def generate_launchers(
    report: BenchmarkReport,
    out_dir: Path,
    port: int = 8080,
    alias: Optional[str] = None,
    flags: Optional[ServerFlags] = None,
    mmproj: bool = True,
    target_os: Optional[str] = None,
) -> LauncherResult:
    if not (1 <= port <= 65535):
        raise AutotuneError(f"invalid port {port}")
    out_dir = Path(out_dir)
    alias = alias or report.model.alias
    flags = flags or report.backend.flags or ServerFlags()
    mmproj_used = bool(mmproj and report.model.mmproj and (flags.mmproj or not flags.raw))
    args = build_server_args(
        report.backend.server,
        report.model,
        report.best,
        report.ctx,
        port,
        alias,
        flags,
        mmproj=mmproj_used,
    )

    target = target_os or ("windows" if IS_WINDOWS else "linux")
    model_dir = out_dir / slugify(alias)
    model_dir.mkdir(parents=True, exist_ok=True)
    result = LauncherResult(
        command=args,
        port=port,
        alias=alias,
        mmproj=mmproj_used,
        folder=model_dir,
    )
    if target == "windows":
        content = _windows_launcher(report, args, port, alias, mmproj_used)
        path = model_dir / "model-server.bat"
        _write_text(path, content, "")
        launcher_name = path.name
    else:
        content = _posix_launcher(report, args, port, alias, mmproj_used)
        path = model_dir / "model-server.sh"
        _write_text(path, content, "\n")
        try:
            path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        except OSError:
            pass
        launcher_name = path.name
    result.paths.append(path)

    readme_path = model_dir / "README.txt"
    _write_text(
        readme_path,
        _readme_text(report, alias, port, mmproj_used, launcher_name),
        "\r\n" if target == "windows" else "\n",
    )
    result.readme_path = readme_path

    payload = report.to_dict()
    payload["launcher"] = {
        "port": port,
        "alias": alias,
        "mmproj": mmproj_used,
        "command": command_line(args),
        "paths": [str(p) for p in result.paths],
        "readme": str(readme_path),
        "folder": str(model_dir),
    }
    config_path = model_dir / "report.json"
    write_json(config_path, payload)
    result.config_path = config_path
    return result


def print_summary(ui: Any, report: BenchmarkReport, result: LauncherResult) -> None:
    ui.section("done", "your fastest configuration")
    speed = (
        f"{report.best_sample.tok_s:.1f} tok/s"
        if report.best_sample.tok_s
        else "not measured (dry run)"
    )
    rows = [
        ("Model", f"{report.model.name} · {report.model.quant}"),
        ("Best config", report.best.describe()),
        ("Speed", speed),
        ("Context", f"{report.ctx:,} tokens"),
        ("Threads", f"{report.threads} / {report.threads_batch}"),
        (
            "VRAM free",
            f"{report.best_sample.vram_free_mib} MiB"
            if report.best_sample.vram_free_mib is not None
            else "not measured",
        ),
        ("Image input", "on (projector on CPU)" if result.mmproj else "off"),
        ("Server folder", str(result.folder) if result.folder else "?"),
        ("Launcher", str(result.paths[0]) if result.paths else "?"),
        ("Report", str(result.config_path) if result.config_path else "?"),
    ]
    ui.kv(rows)
    launcher_name = result.paths[0].name if result.paths else "model-server.bat"
    ui.hint("")
    if launcher_name.endswith(".bat"):
        ui.hint(f"Start the server by double-clicking {launcher_name}.")
    else:
        ui.hint(f"Start the server by running ./{launcher_name}.")
    ui.hint("Then connect with:")
    ui.hint(f"  Base URL : http://127.0.0.1:{result.port}/v1")
    ui.hint("  API key  : local (anything)")
    ui.hint(f"  Model    : {result.alias}")
    ui.hint("")
    ui.warn(f"Only one model can run at a time on port {result.port}.")
    ui.hint("Stop the current server window before starting another model.")
