"""Hardware and operating-system detection (stdlib only)."""

from __future__ import annotations

import ctypes
import os
import platform
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from .util import GIB, IS_LINUX, IS_MACOS, IS_WINDOWS, run, run_text

try:  # Python 3.9+
    from typing import Dict
except ImportError:  # pragma: no cover
    Dict = dict  # type: ignore


@dataclass
class GPUInfo:
    index: int
    name: str
    total_mib: int
    free_mib: int
    driver: str = ""
    compute: str = ""

    @property
    def used_mib(self) -> int:
        return max(0, self.total_mib - self.free_mib)


@dataclass
class SystemInfo:
    os_name: str
    os_version: str
    arch: str
    cpu: str
    physical_cores: int
    logical_cores: int
    ram_bytes: int
    gpus: List[GPUInfo] = field(default_factory=list)
    cuda_driver: str = ""
    cuda_toolkit: str = ""
    python_version: str = ""

    @property
    def primary_gpu(self) -> Optional[GPUInfo]:
        return self.gpus[0] if self.gpus else None

    @property
    def ram_gib(self) -> float:
        return self.ram_bytes / GIB if self.ram_bytes else 0.0

    def summary_rows(self) -> List[Tuple[str, str]]:
        rows = [
            ("OS", f"{self.os_name} {self.os_version} ({self.arch})"),
            ("CPU", f"{self.cpu}  ·  {self.physical_cores} cores / {self.logical_cores} threads"),
            ("RAM", f"{self.ram_gib:.1f} GiB" if self.ram_bytes else "unknown"),
        ]
        if self.gpus:
            for gpu in self.gpus:
                rows.append(
                    (
                        "GPU" if gpu.index == 0 else f"GPU {gpu.index}",
                        f"{gpu.name}  ·  {gpu.total_mib} MiB VRAM  ·  {gpu.free_mib} MiB free  ·  driver {gpu.driver or '?'}",
                    )
                )
        else:
            rows.append(("GPU", "no NVIDIA GPU detected (CPU inference only)"))
        rows.append(("CUDA", f"driver {self.cuda_driver or '?'}  ·  toolkit {self.cuda_toolkit or 'not found'}"))
        rows.append(("Python", self.python_version))
        return rows


def _windows_cpu_name() -> str:
    try:
        import winreg

        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        )
        value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
        return str(value).strip()
    except Exception:
        return platform.processor().strip()


def _cpu_name() -> str:
    if IS_WINDOWS:
        return _windows_cpu_name() or "unknown CPU"
    if IS_LINUX:
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    if IS_MACOS:
        value = run_text(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
        if value:
            return value
    return platform.processor().strip() or platform.machine() or "unknown CPU"


def _physical_cores(logical: int) -> int:
    if IS_WINDOWS:
        p = run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum",
            ],
            timeout=20,
        )
        if p and p.returncode == 0:
            try:
                value = int((p.stdout or "").strip())
                if value > 0:
                    return value
            except ValueError:
                pass
        return max(1, logical // 2)
    if IS_LINUX:
        try:
            pairs = set()
            physical = None
            core = None
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("physical id"):
                    physical = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    core = line.split(":", 1)[1].strip()
                elif not line.strip():
                    if physical is not None and core is not None:
                        pairs.add((physical, core))
                    physical = core = None
            if pairs:
                return len(pairs)
        except OSError:
            pass
        return max(1, logical // 2)
    if IS_MACOS:
        p = run(["sysctl", "-n", "hw.physicalcpu"], timeout=10)
        if p and p.returncode == 0:
            try:
                return int((p.stdout or "").strip())
            except ValueError:
                pass
    return max(1, logical // 2)


def _ram_bytes() -> int:
    if IS_WINDOWS:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys)
        return 0
    if IS_LINUX:
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb * 1024
        except (OSError, ValueError):
            pass
    if IS_MACOS:
        p = run(["sysctl", "-n", "hw.memsize"], timeout=10)
        if p and p.returncode == 0:
            try:
                return int((p.stdout or "").strip())
            except ValueError:
                pass
    return 0


def _gpus() -> Tuple[List[GPUInfo], str]:
    cuda_version = ""
    smi = run(["nvidia-smi"], timeout=15)
    if smi and smi.returncode == 0:
        match = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*([0-9.]+)", smi.stdout or "")
        if match:
            cuda_version = match.group(1)

    p = run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ],
        timeout=15,
    )
    gpus: List[GPUInfo] = []
    if p and p.returncode == 0:
        for line in (p.stdout or "").splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 5:
                continue
            try:
                index = int(parts[0])
                total = int(float(parts[2]))
                free = int(float(parts[3]))
            except ValueError:
                continue
            gpus.append(
                GPUInfo(
                    index=index,
                    name=parts[1],
                    total_mib=total,
                    free_mib=free,
                    driver=parts[4],
                )
            )
    return gpus, cuda_version


def _toolkit_version() -> str:
    p = run(["nvcc", "--version"], timeout=10)
    if not p or p.returncode != 0:
        return ""
    match = re.search(r"release\s+([0-9.]+)", (p.stdout or "") + (p.stderr or ""))
    return match.group(1) if match else ""


def collect_system() -> SystemInfo:
    uname = platform.uname()
    logical = os.cpu_count() or 1
    gpus, cuda_driver = _gpus()
    py_ver = platform.python_version()
    if getattr(sys, "frozen", False):
        py_ver = f"{py_ver} (standalone)"
    return SystemInfo(
        os_name=uname.system or platform.system() or "unknown",
        os_version=uname.release or platform.release() or "",
        arch=uname.machine or platform.machine() or "",
        cpu=_cpu_name(),
        physical_cores=_physical_cores(logical),
        logical_cores=logical,
        ram_bytes=_ram_bytes(),
        gpus=gpus,
        cuda_driver=cuda_driver,
        cuda_toolkit=_toolkit_version(),
        python_version=py_ver,
    )
