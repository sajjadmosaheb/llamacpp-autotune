"""Server flags, run configurations and command-line construction."""

from __future__ import annotations

import dataclasses
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

from .models import Model
from .sysinfo import SystemInfo
from .util import IS_WINDOWS

_LONG_RE = re.compile(r"(?<![\w-])(--[a-zA-Z0-9][a-zA-Z0-9-]*)")
_SHORT_RE = re.compile(r"(?<![\w-])(-[a-zA-Z]{1,4})(?=[\s,\[])")


@dataclass
class ServerFlags:
    long: Set[str] = field(default_factory=set)
    short: Set[str] = field(default_factory=set)
    raw: str = ""

    @classmethod
    def parse(cls, help_text: str) -> "ServerFlags":
        return cls(
            long=set(_LONG_RE.findall(help_text)),
            short=set(_SHORT_RE.findall(help_text)),
            raw=help_text,
        )

    def has(self, *names: str) -> bool:
        for name in names:
            if name.startswith("--") and name in self.long:
                return True
            if not name.startswith("--") and name in self.short:
                return True
        return False

    @property
    def n_cpu_moe(self) -> bool:
        return self.has("--n-cpu-moe", "-ncmoe")

    @property
    def spec_type(self) -> bool:
        return self.has("--spec-type")

    @property
    def lazy_mode(self) -> bool:
        return self.has("--lazy-mode", "-lzm")

    @property
    def jinja(self) -> bool:
        return self.has("--jinja")

    @property
    def mmproj(self) -> bool:
        return self.has("--mmproj")

    @property
    def mmproj_device(self) -> bool:
        return self.has("--mmproj-device")

    @property
    def no_mmproj(self) -> bool:
        return self.has("--no-mmproj")

    @property
    def metrics(self) -> bool:
        return self.has("--metrics")

    @property
    def flash_attn(self) -> bool:
        return self.has("--flash-attn", "-fa")

    @property
    def cache_type(self) -> bool:
        return self.has("--cache-type-k", "-ctk")

    @property
    def no_webui(self) -> bool:
        return self.has("--no-webui", "--no-ui")

    @property
    def reasoning_effort(self) -> bool:
        return self.has("--reasoning-effort")

    @property
    def moe_cache(self) -> bool:
        return self.has("--moe-cache-mib")

    @property
    def override_tensor(self) -> bool:
        return self.has("--override-tensor", "-ot")

    @property
    def load_mode(self) -> bool:
        return self.has("--load-mode", "-lm")

    @property
    def spec_draft_n_max(self) -> bool:
        return self.has("--spec-draft-n-max")


@dataclass
class RunConfig:
    n_cpu_moe: Optional[int] = None
    n_gpu_layers: str = "all"
    spec_type: str = "none"
    kv_type: str = "q8_0"
    flash_attn: bool = True
    threads: Optional[int] = None
    threads_batch: Optional[int] = None
    moe_cache_mib: Optional[int] = None
    spec_draft_n_max: Optional[int] = None
    override_tensor: Optional[str] = None
    lazy_mode: Optional[str] = None
    load_mode: Optional[str] = None
    extra: List[str] = field(default_factory=list)
    label: str = ""

    def describe(self) -> str:
        if self.n_cpu_moe is not None:
            offload = f"n-cpu-moe={self.n_cpu_moe}"
        else:
            offload = f"ngl={self.n_gpu_layers}"
        if self.moe_cache_mib:
            offload += f" + cache {self.moe_cache_mib} MiB"
        spec = self.spec_type if self.spec_type != "none" else "no-spec"
        if self.spec_draft_n_max is not None and "draft-mtp" in self.spec_type:
            spec += f" (draft {self.spec_draft_n_max})"
        parts = [offload, spec, f"kv {self.kv_type}"]
        if self.override_tensor:
            if "per_layer_token_embd" in self.override_tensor:
                parts.append("PLE→CPU")
            else:
                parts.append(f"ot {self.override_tensor}")
        if self.lazy_mode and self.lazy_mode != "auto":
            parts.append(f"lazy {self.lazy_mode}")
        if self.load_mode:
            parts.append(f"load {self.load_mode}")
        return " · ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def replace(self, **changes: Any) -> "RunConfig":
        return dataclasses.replace(self, **changes)


def thread_heuristic(system: SystemInfo) -> tuple:
    physical = system.physical_cores or max(2, (system.logical_cores or 4) // 2)
    logical = system.logical_cores or physical
    if physical <= 4:
        threads = max(2, physical)
        batch = max(threads, logical)
    else:
        threads = max(4, physical - 4)
        batch = max(threads, logical - 4)
    return int(threads), int(batch)


def build_server_args(
    server: Path,
    model: Model,
    cfg: RunConfig,
    ctx: int,
    port: int,
    alias: str,
    flags: ServerFlags,
    mmproj: bool = False,
) -> List[str]:
    args: List[str] = [
        str(server),
        "-m",
        str(model.path),
        "--alias",
        alias,
        "-c",
        str(ctx),
        "-np",
        "1",
        "-ngl",
        str(cfg.n_gpu_layers),
    ]
    if model.is_moe and cfg.n_cpu_moe is not None and flags.n_cpu_moe:
        args += ["--n-cpu-moe", str(cfg.n_cpu_moe)]
        if cfg.moe_cache_mib and flags.moe_cache:
            args += ["--moe-cache-mib", str(cfg.moe_cache_mib)]
    if flags.flash_attn:
        args += ["-fa", "on" if cfg.flash_attn else "off"]
    if flags.cache_type and cfg.kv_type != "f16":
        args += ["-ctk", cfg.kv_type, "-ctv", cfg.kv_type]
    if cfg.threads:
        args += ["-t", str(cfg.threads)]
    if cfg.threads_batch:
        args += ["-tb", str(cfg.threads_batch)]
    if flags.lazy_mode:
        args += ["-lzm", cfg.lazy_mode or "auto"]
    if cfg.load_mode and flags.load_mode:
        args += ["--load-mode", cfg.load_mode]
    if cfg.override_tensor and flags.override_tensor:
        args += ["-ot", cfg.override_tensor]
    if mmproj and model.mmproj and (flags.mmproj or not flags.raw):
        args += ["--mmproj", str(model.mmproj)]
        # Keep the projector on the CPU: no extra VRAM and no text-speed hit.
        if flags.mmproj_device:
            args += ["--mmproj-device", "none"]
    elif flags.no_mmproj:
        args.append("--no-mmproj")
    if flags.jinja:
        args.append("--jinja")
    if flags.metrics:
        args.append("--metrics")
    if cfg.spec_type and cfg.spec_type != "none" and flags.spec_type:
        args += ["--spec-type", cfg.spec_type]
        if "draft-mtp" in cfg.spec_type and flags.spec_draft_n_max:
            draft_max = cfg.spec_draft_n_max if cfg.spec_draft_n_max is not None else 3
            args += ["--spec-draft-n-max", str(draft_max)]
        if "ngram-mod" in cfg.spec_type:
            for flag, value in (
                ("--spec-ngram-mod-n-match", "24"),
                ("--spec-ngram-mod-n-min", "48"),
                ("--spec-ngram-mod-n-max", "64"),
            ):
                if flags.has(flag):
                    args += [flag, value]
    args += ["--host", "127.0.0.1", "--port", str(port)]
    args += list(cfg.extra)
    return args


def command_line(args: Sequence[str]) -> str:
    if IS_WINDOWS:
        return subprocess.list2cmdline(list(args))
    return shlex.join(list(args))
