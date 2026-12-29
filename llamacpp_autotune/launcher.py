"""Generate ready-to-run .bat / .sh launchers (with startup warm-up) and a JSON report."""

from __future__ import annotations

import shlex
import stat
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .args import RunConfig, ServerFlags, build_server_args, command_line
from .bench import BenchmarkReport
from .sysinfo import SystemInfo
from .util import AutotuneError, IS_MACOS, IS_WINDOWS, slugify, write_json

WARMUP_PROMPT = "Write a short Python function add(a, b) that returns their sum."
WARMUP_MAX_TOKENS = 64
WARMUP_TIMEOUT_S = 600


@dataclass
class LauncherResult:
    paths: List[Path] = field(default_factory=list)
    config_path: Optional[Path] = None
    readme_path: Optional[Path] = None
    warmup_path: Optional[Path] = None
    folder: Optional[Path] = None
    command: List[str] = field(default_factory=list)
    port: int = 8080
    alias: str = ""
    mmproj: bool = False
    warmup: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "paths": [str(p) for p in self.paths],
            "config": str(self.config_path) if self.config_path else None,
            "readme": str(self.readme_path) if self.readme_path else None,
            "warmup_script": str(self.warmup_path) if self.warmup_path else None,
            "folder": str(self.folder) if self.folder else None,
            "command": command_line(self.command),
            "port": self.port,
            "alias": self.alias,
            "mmproj": self.mmproj,
            "warmup": self.warmup,
        }


def _sanitize_echo(text: str) -> str:
    for char in ("%", "&", "<", ">", "|", "^"):
        text = text.replace(char, {"%": "%%"}.get(char, "^" + char))
    return text


def _bat_escape(text: str) -> str:
    return text.replace("%", "%%")


def _ps_sq(text: str) -> str:
    """Escape text for use inside a PowerShell single-quoted string."""
    return text.replace("'", "''")


def _sh_dq(text: str) -> str:
    """Escape text for use inside a POSIX double-quoted string."""
    for char in ("\\", '"', "$", "`"):
        text = text.replace(char, "\\" + char)
    return text


def _write_text(path: Path, content: str, newline: str) -> None:
    # Path.write_text(newline=...) needs Python 3.10; the project supports 3.9.
    with open(path, "w", encoding="utf-8", newline=newline) as handle:
        handle.write(content)


def _apply_launcher_defaults(cfg: RunConfig, flags: ServerFlags, system: SystemInfo) -> RunConfig:
    """Enable safe prompt-cache defaults in the generated launcher when supported."""
    updates: Dict[str, Any] = {}
    ram_gib = system.ram_gib or 0.0
    if cfg.cache_ram is None and flags.cache_ram and ram_gib >= 24.0:
        updates["cache_ram"] = "auto" if flags.cache_ram_auto else 1024
    if cfg.ctx_checkpoints is None and flags.ctx_checkpoints and ram_gib >= 16.0:
        updates["ctx_checkpoints"] = 12
    return cfg.replace(**updates) if updates else cfg


def _windows_warmup_script(
    port: int,
    title: str,
    max_tokens: int = WARMUP_MAX_TOKENS,
    timeout_s: int = WARMUP_TIMEOUT_S,
) -> str:
    """Render a PowerShell 5.1+ companion script that waits for /health and warms up the model."""
    ready_title = _ps_sq(f"READY - {title}")
    lines = [
        "param(",
        f"  [int]$Port = {port},",
        f"  [int]$TimeoutSeconds = {timeout_s},",
        f"  [int]$MaxTokens = {max_tokens}",
        ")",
        "$ErrorActionPreference = 'SilentlyContinue'",
        "$ProgressPreference = 'SilentlyContinue'",
        "# Disable Windows console QuickEdit mode so clicking the server window never freezes llama-server.",
        "try {",
        "  $sig = @'",
        "[DllImport(\"kernel32.dll\", SetLastError = true)] public static extern IntPtr GetStdHandle(int nStdHandle);",
        "[DllImport(\"kernel32.dll\", SetLastError = true)] public static extern bool GetConsoleMode(IntPtr hConsoleHandle, out uint lpMode);",
        "[DllImport(\"kernel32.dll\", SetLastError = true)] public static extern bool SetConsoleMode(IntPtr hConsoleHandle, uint dwMode);",
        "'@",
        "  $con = Add-Type -MemberDefinition $sig -Name 'AutotuneConsoleMode' -Namespace 'Win32' -PassThru",
        "  $hIn = $con::GetStdHandle(-10)",
        "  [uint32]$mode = 0",
        "  if ($con::GetConsoleMode($hIn, [ref]$mode)) {",
        "    $newMode = ($mode -band (-bnot 0x0040)) -bor 0x0080",
        "    $null = $con::SetConsoleMode($hIn, $newMode)",
        "  }",
        "} catch {}",
        "$healthUrl = \"http://127.0.0.1:$Port/health\"",
        "$chatUrl = \"http://127.0.0.1:$Port/v1/chat/completions\"",
        "$deadline = (Get-Date).AddSeconds($TimeoutSeconds)",
        "$serverSeen = $false",
        "$ready = $false",
        "",
        "while ((Get-Date) -lt $deadline) {",
        "  $proc = Get-Process -Name 'llama-server' -ErrorAction SilentlyContinue",
        "  if ($proc) { $serverSeen = $true } elseif ($serverSeen) { exit 0 }",
        "  try {",
        "    $resp = Invoke-WebRequest -UseBasicParsing -Uri $healthUrl -TimeoutSec 2",
        "    if ($resp.StatusCode -eq 200) { $ready = $true; break }",
        "  } catch {}",
        "  Start-Sleep -Milliseconds 1000",
        "}",
        "if (-not $ready) { exit 0 }",
        "",
        "Write-Host ''",
        "Write-Host '  [warmup] /health is up - warming up CUDA graphs, MoE cache and lazy pages ...' -ForegroundColor Cyan",
        "$sw = [System.Diagnostics.Stopwatch]::StartNew()",
        "$body = @{",
        f"  messages = @(@{{ role = 'user'; content = '{_ps_sq(WARMUP_PROMPT)}' }})",
        "  max_tokens = $MaxTokens",
        "  temperature = 0",
        "  stream = $false",
        "  cache_prompt = $true",
        "} | ConvertTo-Json -Depth 4 -Compress",
        "try {",
        "  $null = Invoke-RestMethod -Method Post -Uri $chatUrl -ContentType 'application/json' -Body $body -TimeoutSec 300",
        "  $sw.Stop()",
        "  $secs = [math]::Round($sw.Elapsed.TotalSeconds, 1)",
        f"  try {{ [Console]::Title = '{ready_title}' }} catch {{}}",
        "  Write-Host ''",
        "  Write-Host '  ============================================================' -ForegroundColor Green",
        "  Write-Host (\"   [READY] Warm-up complete in {0}s!\" -f $secs) -ForegroundColor Green",
        "  Write-Host (\"   OpenCode URL : http://127.0.0.1:{0}/v1\" -f $Port) -ForegroundColor Green",
        "  Write-Host '   First reply in OpenCode will now start right away.' -ForegroundColor Green",
        "  Write-Host '  ============================================================' -ForegroundColor Green",
        "  Write-Host ''",
        "} catch {",
        "  $sw.Stop()",
        "  Write-Host ''",
        "  Write-Host '  [warmup] Warning: warm-up request did not finish; server is still running.' -ForegroundColor Yellow",
        "  Write-Host ''",
        "}",
    ]
    return "\r\n".join(lines) + "\r\n"


def _windows_launcher(
    report: BenchmarkReport,
    launcher_cfg: RunConfig,
    args: Sequence[str],
    port: int,
    alias: str,
    mmproj: bool,
    warmup_name: str = "warmup.ps1",
) -> str:
    model = report.model
    vendor = [str(p) for p in report.backend.vendor_dirs if p.is_dir()]
    cache_bits = []
    if launcher_cfg.cache_ram is not None and launcher_cfg.cache_ram != "":
        cache_bits.append(f"cache-ram {launcher_cfg.cache_ram}")
    if launcher_cfg.ctx_checkpoints is not None:
        cache_bits.append(f"ctx-checkpoints {launcher_cfg.ctx_checkpoints}")
    lines = [
        "@echo off",
        "chcp 65001 >nul",
        f"title LOADING - llama.cpp - {_sanitize_echo(model.name)}",
        "setlocal EnableExtensions",
    ]
    if vendor:
        lines.append('set "PATH=' + ";".join(_bat_escape(v) for v in vendor) + ';%PATH%"')
    lines += [
        "echo ============================================================",
        f"echo  {_sanitize_echo(model.name)}  ({_sanitize_echo(model.quant)})",
        f"echo  Model : {_sanitize_echo(str(model.path))}",
        f"echo  ID    : {_sanitize_echo(alias)}",
        f"echo  URL   : http://127.0.0.1:{port}/v1  (wait for [READY] below)",
        f"echo  Config: {_sanitize_echo(launcher_cfg.describe())}",
    ]
    if cache_bits:
        lines.append(f"echo  Cache : {_sanitize_echo(', '.join(cache_bits))}")
    if model.mtp_model and "draft-mtp" in launcher_cfg.spec_type:
        lines.append(f"echo  MTP   : {_sanitize_echo(model.mtp_model.name)}")
    lines += [
        f"echo  Vision: {'on (projector on CPU)' if mmproj else 'off'}",
        "echo  Warmup: automatic (set AUTOTUNE_NO_WARMUP=1 to skip)",
        "echo ============================================================",
        f"echo  Only one model can run at a time on port {port}.",
        "echo  Stop any other llama-server window before starting this one.",
        "echo.",
        f'netstat -ano | findstr /r /c:":{port} .*LISTENING" >nul',
        "if not errorlevel 1 (",
        f"  echo [ERROR] Port {port} is already in use.",
        "  echo Stop the other server first. Only one model can run at a time.",
        "  echo.",
        "  if not defined AUTOTUNE_NO_PAUSE pause",
        "  exit /b 1",
        ")",
        "echo.",
        f'if not defined AUTOTUNE_NO_WARMUP if exist "%~dp0{warmup_name}" (',
        f'  start "" /b powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0{warmup_name}" -Port {port}',
        ")",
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
        "if not defined AUTOTUNE_NO_PAUSE pause",
        "endlocal & exit /b %RC%",
    ]
    return "\r\n".join(lines) + "\r\n"


def _posix_launcher(
    report: BenchmarkReport,
    launcher_cfg: RunConfig,
    args: Sequence[str],
    port: int,
    alias: str,
    mmproj: bool,
) -> str:
    model = report.model
    vendor = [str(p) for p in report.backend.vendor_dirs if p.is_dir()]
    cache_bits = []
    if launcher_cfg.cache_ram is not None and launcher_cfg.cache_ram != "":
        cache_bits.append(f"cache-ram {launcher_cfg.cache_ram}")
    if launcher_cfg.ctx_checkpoints is not None:
        cache_bits.append(f"ctx-checkpoints {launcher_cfg.ctx_checkpoints}")
    warmup_payload = (
        '{"messages":[{"role":"user","content":"'
        + WARMUP_PROMPT
        + '"}],"max_tokens":'
        + str(WARMUP_MAX_TOKENS)
        + ',"temperature":0,"stream":false,"cache_prompt":true}'
    )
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
        "echo " + shlex.quote(f" URL   : http://127.0.0.1:{port}/v1  (wait for [READY] below)"),
        "echo " + shlex.quote(f" Config: {launcher_cfg.describe()}"),
    ]
    if cache_bits:
        lines.append("echo " + shlex.quote(f" Cache : {', '.join(cache_bits)}"))
    if model.mtp_model and "draft-mtp" in launcher_cfg.spec_type:
        lines.append("echo " + shlex.quote(f" MTP   : {model.mtp_model.name}"))
    lines += [
        "echo " + shlex.quote(f" Vision: {'on (projector on CPU)' if mmproj else 'off'}"),
        "echo " + shlex.quote(" Warmup: automatic (set AUTOTUNE_NO_WARMUP=1 to skip)"),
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
        "# Wait for /health and run one real warm-up request in the background.",
        "# exec below preserves $$, so this helper exits automatically if llama-server stops.",
        'PARENT_PID="$$"',
        'if [[ -z "${AUTOTUNE_NO_WARMUP:-}" ]] && command -v curl >/dev/null 2>&1; then',
        "  (",
        f"    deadline=$((SECONDS + {WARMUP_TIMEOUT_S}))",
        '    ready=0',
        '    while (( SECONDS < deadline )); do',
        '      kill -0 "$PARENT_PID" 2>/dev/null || exit 0',
        f'      if curl -sf --max-time 2 "http://127.0.0.1:{port}/health" >/dev/null 2>&1; then',
        "        ready=1",
        "        break",
        "      fi",
        "      sleep 1",
        "    done",
        '    if (( ready == 1 )); then',
        "      echo",
        '      echo "  [warmup] /health is up - warming up CUDA graphs, MoE cache and lazy pages ..."',
        "      t0=$SECONDS",
        f'      if curl -sf --max-time 300 -H "Content-Type: application/json" --data-binary {shlex.quote(warmup_payload)} "http://127.0.0.1:{port}/v1/chat/completions" >/dev/null 2>&1; then',
        "        elapsed=$((SECONDS - t0))",
        "        echo",
        '        echo "  ============================================================"',
        '        echo "   [READY] Warm-up complete in ${elapsed}s!"',
        f'        echo "   OpenCode URL : http://127.0.0.1:{port}/v1"',
        '        echo "   First reply in OpenCode will now start right away."',
        '        echo "  ============================================================"',
        "        echo",
        "      else",
        "        echo",
        '        echo "  [warmup] Warning: warm-up request did not finish; server is still running."',
        "        echo",
        "      fi",
        "    fi",
        "  ) &",
        "fi",
        "",
        "exec " + shlex.join(list(args)),
        "",
    ]
    return "\n".join(lines)


def _readme_text(
    report: BenchmarkReport,
    launcher_cfg: RunConfig,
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
        "Wait until the [READY] banner appears before sending the first message in OpenCode.",
        "The launcher automatically warms up CUDA graphs, MoE cache and lazy pages on startup.",
        "(Set AUTOTUNE_NO_WARMUP=1 if you ever want to skip startup warm-up.)",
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
        f"Best config : {launcher_cfg.describe()}",
        f"Context     : {report.ctx:,} tokens",
        f"Threads     : {report.threads} / {report.threads_batch}",
        f"Speed       : {speed}",
        f"Vision      : {'on (projector on CPU)' if mmproj else 'off'}",
    ]
    if launcher_cfg.cache_ram is not None and launcher_cfg.cache_ram != "":
        lines.append(f"RAM cache   : {launcher_cfg.cache_ram}")
    if launcher_cfg.ctx_checkpoints is not None:
        lines.append(f"Checkpoints : {launcher_cfg.ctx_checkpoints}")
    lines += [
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
    launcher_cfg = _apply_launcher_defaults(report.best, flags, report.system)
    mmproj_used = bool(mmproj and report.model.mmproj and (flags.mmproj or not flags.raw))
    args = build_server_args(
        report.backend.server,
        report.model,
        launcher_cfg,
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
        warmup=True,
    )
    if target == "windows":
        warmup_path = model_dir / "warmup.ps1"
        _write_text(
            warmup_path,
            _windows_warmup_script(port=port, title=report.model.name),
            "",
        )
        result.warmup_path = warmup_path
        content = _windows_launcher(
            report,
            launcher_cfg,
            args,
            port,
            alias,
            mmproj_used,
            warmup_name=warmup_path.name,
        )
        path = model_dir / "model-server.bat"
        _write_text(path, content, "")
        launcher_name = path.name
    else:
        content = _posix_launcher(report, launcher_cfg, args, port, alias, mmproj_used)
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
        _readme_text(report, launcher_cfg, alias, port, mmproj_used, launcher_name),
        "\r\n" if target == "windows" else "\n",
    )
    result.readme_path = readme_path

    payload = report.to_dict()
    payload["launcher"] = {
        "port": port,
        "alias": alias,
        "mmproj": mmproj_used,
        "warmup": True,
        "warmup_script": str(result.warmup_path) if result.warmup_path else None,
        "cache_ram": launcher_cfg.cache_ram,
        "ctx_checkpoints": launcher_cfg.ctx_checkpoints,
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
        ("Warm-up", "auto on server start (wait for [READY])" if result.warmup else "off"),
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
    ui.hint("Wait for the [READY] banner, then connect with:")
    ui.hint(f"  Base URL : http://127.0.0.1:{result.port}/v1")
    ui.hint("  API key  : local (anything)")
    ui.hint(f"  Model    : {result.alias}")
    ui.hint("")
    ui.warn(f"Only one model can run at a time on port {result.port}.")
    ui.hint("Stop the current server window before starting another model.")
