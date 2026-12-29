"""Server flags, run configurations and command-line construction."""

from __future__ import annotations

import dataclasses
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Union

from .models import Model
from .sysinfo import SystemInfo
from .util import IS_WINDOWS

_LONG_RE = re.compile(r"(?<![\w-])(--[a-zA-Z0-9][a-zA-Z0-9-]*)")
_SHORT_RE = re.compile(r"(?<![\w-])(-[a-zA-Z]{1,4})(?=[\s,\[])")
_MOE_CACHE_AUTO_RE = re.compile(r"--moe-cache-mib\b[^\n]{0,80}\bauto\b", re.IGNORECASE)
_CACHE_RAM_AUTO_RE = re.compile(r"(?:--cache-ram|-cram)\b[^\n]{0,80}\bauto\b", re.IGNORECASE)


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
    def no_mmproj_offload(self) -> bool:
        return self.has("--no-mmproj-offload")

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
    def moe_cache_auto(self) -> bool:
        return self.moe_cache and bool(_MOE_CACHE_AUTO_RE.search(self.raw))

    @property
    def moe_cache_cpu_share(self) -> bool:
        return self.has("--moe-cache-cpu-share")

    @property
    def moe_cache_fit(self) -> bool:
        return self.has("--moe-cache-fit")

    @property
    def override_tensor(self) -> bool:
        return self.has("--override-tensor", "-ot")

    @property
    def load_mode(self) -> bool:
        return self.has("--load-mode", "-lm")

    @property
    def spec_draft_n_max(self) -> bool:
        return self.has("--spec-draft-n-max")

    @property
    def spec_draft_p_min(self) -> bool:
        return self.has("--spec-draft-p-min")

    @property
    def model_draft(self) -> bool:
        return self.has("--model-draft", "-md")

    @property
    def fit(self) -> bool:
        return self.has("--fit", "-fit")

    @property
    def fit_target(self) -> bool:
        return self.has("--fit-target", "-fitt")

    @property
    def ubatch_size(self) -> bool:
        return self.has("--ubatch-size", "-ub")

    @property
    def batch_size(self) -> bool:
        return self.has("--batch-size", "-b")

    @property
    def kv_unified(self) -> bool:
        return self.has("--kv-unified", "-kvu")

    @property
    def cache_ram(self) -> bool:
        return self.has("--cache-ram", "-cram")

    @property
    def cache_ram_auto(self) -> bool:
        return self.cache_ram and bool(_CACHE_RAM_AUTO_RE.search(self.raw))

    @property
    def ctx_checkpoints(self) -> bool:
        return self.has("--ctx-checkpoints", "--swa-checkpoints", "-ctkc")

    @property
    def no_context_shift(self) -> bool:
        return self.has("--no-context-shift")


@dataclass
class RunConfig:
    n_cpu_moe: Optional[int] = None
    n_gpu_layers: str = "all"
    spec_type: str = "none"
    kv_type: str = "q8_0"
    flash_attn: bool = True
    threads: Optional[int] = None
    threads_batch: Optional[int] = None
    moe_cache_mib: Optional[Union[int, str]] = None
    moe_cache_cpu_share: Optional[float] = None
    moe_cache_fit: bool = False
    spec_draft_n_max: Optional[int] = None
    spec_draft_p_min: Optional[float] = None
    override_tensor: Optional[str] = None
    lazy_mode: Optional[str] = None
    load_mode: Optional[str] = None
    fit: Optional[str] = None
    fit_target: Optional[int] = None
    ubatch_size: Optional[int] = None
    kv_unified: bool = False
    cache_ram: Optional[Union[int, str]] = None
    ctx_checkpoints: Optional[int] = None
    no_context_shift: bool = False
    extra: List[str] = field(default_factory=list)
    label: str = ""

    def describe(self) -> str:
        if self.fit == "on":
            offload = f"fit on ({self.fit_target} MiB)" if self.fit_target is not None else "fit on"
        elif self.moe_cache_fit:
            offload = "moe-cache-fit"
        elif self.n_cpu_moe is not None:
            offload = f"n-cpu-moe={self.n_cpu_moe}"
        else:
            offload = f"ngl={self.n_gpu_layers}"
        if self.moe_cache_mib:
            if isinstance(self.moe_cache_mib, str):
                offload += f" + cache {self.moe_cache_mib}"
            else:
                offload += f" + cache {self.moe_cache_mib} MiB"
        if self.moe_cache_cpu_share:
            offload += f" (cpu-share {self.moe_cache_cpu_share:g})"
        spec = self.spec_type if self.spec_type != "none" else "no-spec"
        if "draft-mtp" in self.spec_type:
            extras = []
            if self.spec_draft_n_max is not None:
                extras.append(f"draft {self.spec_draft_n_max}")
            if self.spec_draft_p_min is not None:
                extras.append(f"p-min {self.spec_draft_p_min:g}")
            if extras:
                spec += f" ({', '.join(extras)})"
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
        if self.ubatch_size is not None:
            parts.append(f"ub {self.ubatch_size}")
        if self.threads is not None:
            # Show thread count only when non-default/explicitly labeled during sweeps.
            if self.label and ("threads-" in self.label or self.label.startswith("t")):
                parts.append(f"t {self.threads}")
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
    elif physical <= 6:
        # 6-core non-hybrid CPUs (e.g. i5-12400): use all physical cores and leave HT slack.
        threads = physical
        batch = max(threads, logical - 2)
    elif physical <= 8:
        threads = physical - 2
        batch = max(threads, logical - 4)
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
    ]
    if cfg.fit == "on" and flags.fit:
        args += ["--fit", "on"]
        if cfg.fit_target is not None and flags.fit_target:
            args += ["--fit-target", str(cfg.fit_target)]
    else:
        args += ["-ngl", str(cfg.n_gpu_layers)]
        if cfg.fit == "off" and flags.fit:
            args += ["--fit", "off"]
    if model.is_moe and cfg.fit != "on":
        if cfg.moe_cache_fit and flags.moe_cache_fit:
            args.append("--moe-cache-fit")
        elif cfg.n_cpu_moe is not None and flags.n_cpu_moe:
            args += ["--n-cpu-moe", str(cfg.n_cpu_moe)]
            if cfg.moe_cache_mib and flags.moe_cache:
                args += ["--moe-cache-mib", str(cfg.moe_cache_mib)]
            if cfg.moe_cache_cpu_share and cfg.moe_cache_cpu_share > 0 and flags.moe_cache_cpu_share:
                args += ["--moe-cache-cpu-share", f"{cfg.moe_cache_cpu_share:g}"]
    elif model.is_moe and cfg.fit == "on" and cfg.moe_cache_mib and flags.moe_cache:
        args += ["--moe-cache-mib", str(cfg.moe_cache_mib)]
    if flags.flash_attn:
        args += ["-fa", "on" if cfg.flash_attn else "off"]
    if flags.cache_type and cfg.kv_type != "f16":
        args += ["-ctk", cfg.kv_type, "-ctv", cfg.kv_type]
    if cfg.ubatch_size is not None and flags.ubatch_size:
        args += ["-ub", str(cfg.ubatch_size)]
    if cfg.kv_unified and flags.kv_unified:
        args.append("--kv-unified")
    if cfg.cache_ram is not None and cfg.cache_ram != "" and flags.cache_ram:
        args += ["--cache-ram", str(cfg.cache_ram)]
    if cfg.ctx_checkpoints is not None and flags.ctx_checkpoints:
        args += ["--ctx-checkpoints", str(cfg.ctx_checkpoints)]
    if cfg.no_context_shift and flags.no_context_shift:
        args.append("--no-context-shift")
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
        # Prefer upstream/Unsloth --no-mmproj-offload; fall back to LM Studio --mmproj-device none.
        if flags.no_mmproj_offload:
            args.append("--no-mmproj-offload")
        elif flags.mmproj_device:
            args += ["--mmproj-device", "none"]
    elif flags.no_mmproj:
        args.append("--no-mmproj")
    if flags.jinja:
        args.append("--jinja")
    if flags.metrics:
        args.append("--metrics")
    if cfg.spec_type and cfg.spec_type != "none" and flags.spec_type:
        args += ["--spec-type", cfg.spec_type]
        if "draft-mtp" in cfg.spec_type:
            if model.mtp_model and (flags.model_draft or not flags.raw):
                args += ["-md", str(model.mtp_model)]
            if flags.spec_draft_n_max:
                draft_max = cfg.spec_draft_n_max if cfg.spec_draft_n_max is not None else 2
                args += ["--spec-draft-n-max", str(draft_max)]
            if cfg.spec_draft_p_min is not None and flags.spec_draft_p_min:
                args += ["--spec-draft-p-min", f"{cfg.spec_draft_p_min:g}"]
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
