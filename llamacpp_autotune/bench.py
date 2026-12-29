"""Benchmark orchestration: load models, measure tok/s, find the best flags."""

from __future__ import annotations

import atexit
import os
import statistics
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import __version__
from .args import RunConfig, ServerFlags, build_server_args, thread_heuristic
from .discover import Backend
from .models import Model
from .sysinfo import SystemInfo
from .util import (
    CREATE_NO_WINDOW,
    MIB,
    AutotuneError,
    HttpError,
    env_with_libs,
    find_free_port,
    http_json,
    human_bytes,
    run,
    slugify,
    timestamp,
)

BENCH_PROMPT = """You are a senior Python engineer. Write a complete, production-ready Python module with type hints and docstrings that provides:
1. merge_intervals(intervals) - merge overlapping closed intervals.
2. parse_duration(text) - parse strings like "1h30m", "45s", "2d4h" into seconds.
3. A thread-safe LRU cache class with get/set and capacity eviction.
Include three pytest unit tests for each function."""

DEFAULT_HEADROOM_MIB = 512
DEFAULT_MAX_TOKENS = 160
DEFAULT_LOAD_TIMEOUT = 600
# CUDA graphs and scratch buffers are allocated on the first requests, after
# the load-time VRAM measurement. Keep room for them when probing fit.
RUNTIME_RESERVE_MIB = 256
# MoE cache profiles add speculative-decoding buffers on top of the runtime
# reserve. 640 MiB covers a typical MTP head plus graphs on current builds;
# a profile that still runs tight is retried with a smaller cache.
MOE_CACHE_RESERVE_MIB = 640
MIN_MOE_CACHE_MIB = 512
MOE_CACHE_STEP_MIB = 256
PLE_OVERRIDE = "per_layer_token_embd=CPU"


class BenchError(Exception):
    def __init__(self, kind: str, message: str, tail: str = "", log_path: Optional[Path] = None):
        self.kind = kind
        self.tail = tail
        self.log_path = log_path
        super().__init__(message)


@dataclass
class BenchSample:
    ok: bool
    config: RunConfig
    tok_s: Optional[float] = None
    prompt_tok_s: Optional[float] = None
    completion_tokens: Optional[int] = None
    load_s: Optional[float] = None
    elapsed_s: Optional[float] = None
    vram_used_mib: Optional[int] = None
    vram_free_mib: Optional[int] = None
    error: str = ""
    error_kind: str = ""
    tail: str = ""
    log_path: Optional[Path] = None

    def to_dict(self) -> Dict[str, Any]:
        data = {
            "ok": self.ok,
            "config": self.config.to_dict(),
            "tok_s": self.tok_s,
            "prompt_tok_s": self.prompt_tok_s,
            "completion_tokens": self.completion_tokens,
            "load_s": self.load_s,
            "elapsed_s": self.elapsed_s,
            "vram_used_mib": self.vram_used_mib,
            "vram_free_mib": self.vram_free_mib,
            "error": self.error,
            "error_kind": self.error_kind,
            "log": str(self.log_path) if self.log_path else None,
        }
        return data


@dataclass
class BenchOptions:
    ctx: int = 32768
    quick: bool = False
    thorough: bool = False
    headroom_mib: int = DEFAULT_HEADROOM_MIB
    max_tokens: int = DEFAULT_MAX_TOKENS
    load_timeout: float = DEFAULT_LOAD_TIMEOUT
    log_dir: Path = field(default_factory=lambda: Path("autotune-out") / "logs")
    gpu_index: Optional[int] = None
    extra: List[str] = field(default_factory=list)
    mmproj: bool = True


@dataclass
class BenchmarkReport:
    model: Model
    backend: Backend
    system: SystemInfo
    ctx: int
    threads: int
    threads_batch: int
    best: RunConfig
    best_sample: BenchSample
    attempts: List[BenchSample] = field(default_factory=list)
    dry_run: bool = False
    duration_s: float = 0.0
    headroom_mib: int = DEFAULT_HEADROOM_MIB
    final_validated: bool = True
    final_runs: int = 0
    final_median_tok_s: Optional[float] = None
    final_stdev_tok_s: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool": "llamacpp-autotune",
            "version": __version__,
            "dry_run": self.dry_run,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "duration_s": round(self.duration_s, 2),
            "ctx": self.ctx,
            "threads": self.threads,
            "threads_batch": self.threads_batch,
            "headroom_mib": self.headroom_mib,
            "validation": {
                "passed": self.final_validated,
                "runs": self.final_runs,
                "median_tok_s": self.final_median_tok_s,
                "stdev_tok_s": self.final_stdev_tok_s,
            },
            "system": {
                "os": self.system.os_name,
                "os_version": self.system.os_version,
                "arch": self.system.arch,
                "cpu": self.system.cpu,
                "physical_cores": self.system.physical_cores,
                "logical_cores": self.system.logical_cores,
                "ram_gib": round(self.system.ram_gib, 1),
                "gpus": [
                    {
                        "name": gpu.name,
                        "vram_mib": gpu.total_mib,
                        "driver": gpu.driver,
                    }
                    for gpu in self.system.gpus
                ],
                "cuda_driver": self.system.cuda_driver,
                "cuda_toolkit": self.system.cuda_toolkit,
            },
            "backend": {
                "name": self.backend.name,
                "server": str(self.backend.server),
                "kind": self.backend.kind,
                "vendor_dirs": [str(p) for p in self.backend.vendor_dirs],
            },
            "model": {
                "path": str(self.model.path),
                "name": self.model.name,
                "arch": self.model.arch,
                "quant": self.model.quant,
                "size_bytes": self.model.size_bytes,
                "param_count": self.model.param_count,
                "block_count": self.model.block_count,
                "expert_count": self.model.expert_count,
                "expert_used": self.model.expert_used,
                "context_length": self.model.context_length,
                "has_mtp": self.model.has_mtp,
                "has_ple": self.model.has_ple,
                "efforts": self.model.efforts,
            },
            "best": self.best.to_dict(),
            "best_sample": self.best_sample.to_dict(),
            "attempts": [sample.to_dict() for sample in self.attempts],
        }


def classify_failure(code: int, tail: str, timed_out: bool = False) -> str:
    if timed_out:
        return "timeout"
    lower = (tail or "").lower()
    if code in (-1073741515, 3221225781, -1073741701, -1073741511, 3221225789):
        return "dll"
    if any(
        phrase in lower
        for phrase in (
            "out of memory",
            "failed to allocate",
            "cudamalloc",
            "cuda error",
            "alloc_buffer: allocating",
            "not enough memory",
            "insufficient memory",
            "ggml_backend_cuda_buffer_type_alloc_buffer",
        )
    ):
        return "oom"
    if any(phrase in lower for phrase in ("dll load failed", "error while loading shared libraries", "entry point")):
        return "dll"
    return "crash"


def moe_cache_budget(
    sanity_free_mib: Optional[int],
    headroom_mib: int,
    model_mib: float = 0.0,
    reserve_mib: int = MOE_CACHE_RESERVE_MIB,
) -> Optional[int]:
    """Pick a --moe-cache-mib value that fits next to the runtime reserve.

    ``sanity_free_mib`` is the free VRAM measured after loading the model with
    every expert on the CPU and no expert cache. That is the budget we can
    spend on cached experts, minus headroom and the space speculative decoding
    and CUDA graphs need later.
    """
    if not sanity_free_mib:
        return None
    budget = int(sanity_free_mib) - int(headroom_mib) - int(reserve_mib)
    if model_mib:
        budget = min(budget, int(model_mib))
    if budget < MIN_MOE_CACHE_MIB:
        return None
    return (budget // MOE_CACHE_STEP_MIB) * MOE_CACHE_STEP_MIB


def _is_usable(sample: BenchSample, headroom_mib: int) -> bool:
    if not (sample.ok and sample.tok_s):
        return False
    if sample.vram_free_mib is None:
        return True
    return sample.vram_free_mib >= headroom_mib


def _best_fitting(samples: Sequence[BenchSample], headroom_mib: int) -> Optional[BenchSample]:
    usable = [s for s in samples if _is_usable(s, headroom_mib)]
    return max(usable, key=lambda s: s.tok_s or 0.0) if usable else None


def _spec_candidates(model: Model, flags: ServerFlags, quick: bool) -> List[Tuple[str, Optional[int]]]:
    """Speculative-decoding modes worth measuring for this model/backend."""
    candidates: List[Tuple[str, Optional[int]]] = [("none", None)]
    if not flags.spec_type:
        return candidates
    can_mtp = model.has_mtp and (model.mtp_model is None or flags.model_draft)
    if can_mtp:
        if quick:
            candidates.append(("draft-mtp", 1))
        elif flags.spec_draft_n_max:
            candidates.append(("draft-mtp", 1))
            candidates.append(("draft-mtp", 2))
            candidates.append(("draft-mtp", 3))
        else:
            candidates.append(("draft-mtp", None))
    if not (quick and can_mtp):
        candidates.append(("ngram-mod", None))
    if can_mtp and not quick:
        candidates.append(("draft-mtp,ngram-mod", 1 if flags.spec_draft_n_max else None))
    return candidates


def _label_for_spec(spec_type: str, draft_max: Optional[int]) -> str:
    label = f"spec-{spec_type}"
    if draft_max is not None and "draft-mtp" in spec_type:
        label += f"-d{draft_max}"
    return label


def _ple_candidate(model: Model, flags: ServerFlags) -> Optional[Tuple[str, Optional[str]]]:
    """Return the (override-tensor, lazy-mode) pair for PLE models, if possible."""
    if not (model.has_ple and flags.override_tensor):
        return None
    return PLE_OVERRIDE, ("on" if flags.lazy_mode else None)


class ServerSession:
    def __init__(
        self,
        server: Path,
        vendor_dirs: Sequence[Path],
        args: Sequence[str],
        port: int,
        log_path: Path,
        load_timeout: float,
        gpu_index: Optional[int] = None,
    ):
        self.server = Path(server)
        self.vendor_dirs = list(vendor_dirs)
        self.args = list(args)
        self.port = port
        self.log_path = Path(log_path)
        self.load_timeout = load_timeout
        self.gpu_index = gpu_index
        self.proc: Optional[subprocess.Popen] = None
        self._log = None
        self.load_s: Optional[float] = None

    def start(self) -> None:
        self.port = find_free_port(self.port, avoid={8080})
        args = list(self.args)
        if "--port" in args:
            index = args.index("--port")
            args[index + 1] = str(self.port)
        env = env_with_libs(self.vendor_dirs)
        if self.gpu_index is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_index)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "w", encoding="utf-8", errors="replace")
        try:
            self.proc = subprocess.Popen(
                args,
                stdout=self._log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=env,
                creationflags=CREATE_NO_WINDOW,
            )
        except OSError as exc:
            raise BenchError("launch", f"cannot start llama-server: {exc}", log_path=self.log_path) from None
        atexit.register(self.stop)
        self._wait_ready()

    def _wait_ready(self) -> None:
        started = time.monotonic()
        while time.monotonic() - started < self.load_timeout:
            if self.proc is None:
                raise BenchError("launch", "server process disappeared", log_path=self.log_path)
            code = self.proc.poll()
            if code is not None:
                raise self._failure(code)
            try:
                http_json(f"http://127.0.0.1:{self.port}/health", timeout=2)
                self.load_s = time.monotonic() - started
                time.sleep(0.25)
                return
            except HttpError:
                pass
            except AutotuneError:
                pass
            time.sleep(0.4)
        self.stop()
        raise BenchError(
            "timeout",
            f"server did not become ready in {int(self.load_timeout)}s",
            tail=self._tail(),
            log_path=self.log_path,
        )

    def _failure(self, code: int) -> BenchError:
        tail = self._tail()
        kind = classify_failure(code, tail)
        return BenchError(kind, f"llama-server exited with code {code}", tail=tail, log_path=self.log_path)

    def _request(self, max_tokens: int) -> Dict[str, Any]:
        payload = {
            "messages": [{"role": "user", "content": BENCH_PROMPT}],
            "max_tokens": max_tokens,
            "temperature": 0.2,
            "top_p": 0.9,
            "seed": 42,
            "stream": False,
            "cache_prompt": False,
        }
        try:
            return http_json(
                f"http://127.0.0.1:{self.port}/v1/chat/completions",
                payload,
                timeout=900,
            )
        except HttpError as exc:
            raise BenchError("http", f"completion request failed: {exc.status}", tail=exc.body[:2000]) from None
        except AutotuneError as exc:
            raise BenchError("http", str(exc)) from None

    def bench(self, max_tokens: int) -> Dict[str, Any]:
        # A full-length warm-up is important for lazy-loaded expert caches and
        # PLE tables: the first pass pays page-in costs that steady-state use
        # does not. Measure the second, warm pass.
        self._request(max_tokens)
        started = time.perf_counter()
        response = self._request(max_tokens)
        elapsed = time.perf_counter() - started
        timings = response.get("timings") or {}
        usage = response.get("usage") or {}
        tok_s = timings.get("predicted_per_second")
        completion = timings.get("predicted_n") or usage.get("completion_tokens")
        if not tok_s and completion:
            tok_s = float(completion) / max(0.001, elapsed)
        return {
            "tok_s": float(tok_s) if tok_s else None,
            "prompt_tok_s": timings.get("prompt_per_second"),
            "completion_tokens": completion,
            "elapsed_s": elapsed,
        }

    def vram(self) -> Tuple[Optional[int], Optional[int]]:
        cmd = ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"]
        if self.gpu_index is not None:
            cmd.insert(1, f"--id={self.gpu_index}")
        proc = run(cmd, timeout=10)
        if not proc or proc.returncode != 0:
            return None, None
        lines = [line for line in (proc.stdout or "").splitlines() if line.strip()]
        if not lines:
            return None, None
        parts = [part.strip() for part in lines[0].split(",")]
        if len(parts) < 2:
            return None, None
        try:
            return int(float(parts[0])), int(float(parts[1]))
        except ValueError:
            return None, None

    def _tail(self, lines: int = 60) -> str:
        try:
            if self._log:
                self._log.flush()
            if not self.log_path.is_file():
                return ""
            content = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(content[-lines:])
        except OSError:
            return ""

    def stop(self) -> None:
        proc = self.proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=10)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    pass
        if self._log is not None:
            try:
                self._log.close()
            except Exception:
                pass
            self._log = None
        try:
            atexit.unregister(self.stop)
        except Exception:
            pass

    def __enter__(self) -> "ServerSession":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


@dataclass
class BenchContext:
    server: Path
    vendor_dirs: List[Path]
    model: Model
    backend: Backend
    system: SystemInfo
    flags: ServerFlags
    opts: BenchOptions
    alias: str
    port: int
    log_dir: Path
    gpu_index: Optional[int]
    ui: Any
    attempts: List[BenchSample] = field(default_factory=list)

    def run_once(self, cfg: RunConfig, do_bench: bool = True) -> BenchSample:
        args = build_server_args(
            self.server,
            self.model,
            cfg,
            self.opts.ctx,
            self.port,
            self.alias,
            self.flags,
            mmproj=self.opts.mmproj,
        )
        log_path = self.log_dir / f"{timestamp()}-{slugify(cfg.label or 'run')}.log"
        sample = BenchSample(ok=False, config=cfg, log_path=log_path)
        session = ServerSession(
            server=self.server,
            vendor_dirs=self.vendor_dirs,
            args=args,
            port=self.port,
            log_path=log_path,
            load_timeout=self.opts.load_timeout,
            gpu_index=self.gpu_index,
        )
        try:
            session.start()
            sample.load_s = session.load_s
            sample.vram_used_mib, sample.vram_free_mib = session.vram()
            if do_bench:
                result = session.bench(self.opts.max_tokens)
                sample.tok_s = result["tok_s"]
                sample.prompt_tok_s = result["prompt_tok_s"]
                sample.completion_tokens = result["completion_tokens"]
                sample.elapsed_s = result["elapsed_s"]
                # Graph/scratch allocation happens on the first requests.
                # Report the post-benchmark free VRAM, which is what a real
                # server has left after it starts serving.
                used, free = session.vram()
                if free is not None:
                    sample.vram_used_mib, sample.vram_free_mib = used, free
            sample.ok = True
        except BenchError as exc:
            sample.error = str(exc)
            sample.error_kind = exc.kind
            sample.tail = exc.tail
        except Exception as exc:  # pragma: no cover - defensive
            sample.error = f"unexpected: {exc}"
            sample.error_kind = "unexpected"
        finally:
            session.stop()
        self.attempts.append(sample)
        return sample

    def report(self, sample: BenchSample) -> None:
        if sample.ok and sample.tok_s:
            free = f"{sample.vram_free_mib} MiB free" if sample.vram_free_mib is not None else "VRAM ?"
            self.ui.ok(
                f"{sample.config.describe():<40} {sample.tok_s:7.1f} tok/s   {free}   load {sample.load_s or 0:.1f}s"
            )
        elif sample.ok:
            free = f"{sample.vram_free_mib} MiB free" if sample.vram_free_mib is not None else "VRAM ?"
            self.ui.status(f"{sample.config.describe():<40} loaded   {free}")
        else:
            self.ui.warn(f"{sample.config.describe():<40} {sample.error_kind}: {sample.error}")


def _best_sample(samples: Sequence[BenchSample]) -> Optional[BenchSample]:
    usable = [s for s in samples if s.ok and s.tok_s]
    return max(usable, key=lambda s: s.tok_s or 0.0) if usable else None


def _probe_fits(ctx: BenchContext, cfg: RunConfig) -> Tuple[bool, BenchSample]:
    sample = ctx.run_once(cfg, do_bench=False)
    ctx.report(sample)
    if not sample.ok:
        if sample.error_kind == "oom":
            return False, sample
        raise AutotuneError(
            f"server failed while probing {cfg.describe()}: {sample.error}\n"
            f"log: {sample.log_path}"
        )
    if sample.vram_free_mib is None:
        raise AutotuneError(
            "nvidia-smi did not report free VRAM, so the tool cannot verify that "
            "a configuration fits without risking an out-of-memory crash. "
            "Check that `nvidia-smi` works in this terminal and try again."
        )
    return sample.vram_free_mib >= ctx.opts.headroom_mib + RUNTIME_RESERVE_MIB, sample


def _bench_configs(ctx: BenchContext, configs: Sequence[RunConfig]) -> List[BenchSample]:
    samples: List[BenchSample] = []
    for cfg in configs:
        ctx.ui.status(f"benchmarking {cfg.describe()} ...")
        sample = ctx.run_once(cfg, do_bench=True)
        ctx.report(sample)
        samples.append(sample)
    return samples


def _summarize_final_validation(
    final_samples: Sequence[BenchSample],
    fallback: BenchSample,
    headroom_mib: int,
) -> Tuple[BenchSample, bool, Optional[float], Optional[float], int]:
    """Summarize repeated final-validation runs using true median and stdev.

    When at least one validation run passes VRAM headroom checks, returns the
    usable sample closest to the true median (breaking ties conservatively
    toward the lower throughput), along with ``(validated=True, median_tok_s,
    stdev_tok_s, usable_runs)``. When every validation run fails, falls back
    explicitly to ``fallback`` with ``validated=False``.
    """
    usable = [s for s in final_samples if _is_usable(s, headroom_mib)]
    if not usable:
        return fallback, False, None, None, 0

    speeds = [s.tok_s for s in usable if s.tok_s is not None]
    median_tok_s = round(statistics.median(speeds), 2)
    stdev_tok_s = round(statistics.stdev(speeds), 2) if len(speeds) > 1 else None
    representative = min(
        usable,
        key=lambda s: (abs((s.tok_s or 0.0) - median_tok_s), s.tok_s or 0.0),
    )
    return representative, True, median_tok_s, stdev_tok_s, len(speeds)


def run_benchmark(
    model: Model,
    backend: Backend,
    system: SystemInfo,
    opts: BenchOptions,
    ui: Any,
    alias: Optional[str] = None,
    port: int = 8091,
) -> BenchmarkReport:
    started = time.monotonic()
    if port == 8080:
        raise AutotuneError("the benchmark port may not be 8080 (reserved for your running server)")
    flags = backend.flags or ServerFlags()
    if model.is_moe and not flags.n_cpu_moe:
        raise AutotuneError(
            "This llama-server build does not support --n-cpu-moe, which is required "
            "to keep MoE experts in RAM. Use a newer llama.cpp/LM Studio backend."
        )
    if model.block_count is None:
        raise AutotuneError("Cannot determine the model's layer count from GGUF metadata.")

    threads, threads_batch = thread_heuristic(system)
    alias = alias or model.alias
    ctx = BenchContext(
        server=backend.server,
        vendor_dirs=backend.vendor_dirs,
        model=model,
        backend=backend,
        system=system,
        flags=flags,
        opts=opts,
        alias=alias,
        port=port,
        log_dir=opts.log_dir,
        gpu_index=opts.gpu_index,
        ui=ui,
    )
    attempts = ctx.attempts
    block_count = int(model.block_count)

    # ------------------------------------------------------------------ sanity
    # Explicitly disable --fit on manual sweeps so builds that default to
    # --fit on (e.g. upstream/Unsloth llama.cpp) do not silently override our
    # probed -ncmoe / -ngl / --moe-cache-mib layout.
    manual_fit = "off" if flags.fit else None
    ui.status("sanity check: loading the model ...")
    if model.is_moe:
        sanity = RunConfig(
            n_cpu_moe=block_count,
            n_gpu_layers="all",
            spec_type="none",
            kv_type="q8_0",
            flash_attn=True,
            threads=threads,
            threads_batch=threads_batch,
            fit=manual_fit,
            extra=list(opts.extra),
            label="sanity",
        )
    else:
        sanity = RunConfig(
            n_cpu_moe=None,
            n_gpu_layers="0",
            spec_type="none",
            kv_type="q8_0",
            flash_attn=True,
            threads=threads,
            threads_batch=threads_batch,
            fit=manual_fit,
            extra=list(opts.extra),
            label="sanity",
        )
    sanity_sample = ctx.run_once(sanity, do_bench=False)
    ctx.report(sanity_sample)
    if not sanity_sample.ok:
        raise AutotuneError(
            f"The model could not be loaded even in the safest configuration.\n"
            f"{sanity_sample.error}\nlog: {sanity_sample.log_path}"
        )

    # ------------------------------------------------------------- fit search
    base = RunConfig(
        n_cpu_moe=None,
        n_gpu_layers="all",
        spec_type="none",
        kv_type="q8_0",
        flash_attn=True,
        threads=threads,
        threads_batch=threads_batch,
        fit=manual_fit,
        extra=list(opts.extra),
    )

    if not system.gpus:
        ui.warn("no NVIDIA GPU detected; running CPU-only without a VRAM fit search")
        base = base.replace(n_cpu_moe=None, n_gpu_layers="0")
        configs = [base.replace(label="cpu-only")]
    elif model.is_moe:
        ui.status(f"searching the smallest --n-cpu-moe that fits in VRAM (headroom {opts.headroom_mib} MiB) ...")
        low, high = 0, block_count
        best_n: Optional[int] = None
        while low <= high:
            mid = (low + high) // 2
            cfg = base.replace(n_cpu_moe=mid, label=f"probe-n{mid}")
            fits, _ = _probe_fits(ctx, cfg)
            if fits:
                best_n = mid
                high = mid - 1
            else:
                low = mid + 1
        if best_n is None:
            ui.warn("even all experts on CPU did not leave enough VRAM; falling back to CPU-only inference")
            base = base.replace(n_cpu_moe=block_count, n_gpu_layers="0")
        else:
            ui.ok(f"smallest fitting --n-cpu-moe = {best_n}")
            base = base.replace(n_cpu_moe=best_n)
        start_n = base.n_cpu_moe or 0
        candidates = sorted({min(block_count, n) for n in (start_n, start_n + 1, start_n + 2, start_n + 4)})
        configs = [base.replace(n_cpu_moe=n, label=f"n{n}") for n in candidates]
    else:
        ui.status(f"searching the largest -ngl that fits in VRAM (headroom {opts.headroom_mib} MiB) ...")
        low, high = 0, block_count
        best_layers = 0
        while low <= high:
            mid = (low + high) // 2
            cfg = base.replace(n_gpu_layers=str(mid), label=f"probe-ngl{mid}")
            fits, _ = _probe_fits(ctx, cfg)
            if fits:
                best_layers = mid
                low = mid + 1
            else:
                high = mid - 1
        ui.ok(f"largest fitting -ngl = {best_layers}")
        base = base.replace(n_gpu_layers=str(best_layers))
        candidates = sorted({max(0, best_layers - offset) for offset in (0, 2, 4)})
        configs = [base.replace(n_gpu_layers=str(n), label=f"ngl{n}") for n in candidates]

    bench_samples = _bench_configs(ctx, configs)
    best = _best_fitting(bench_samples, opts.headroom_mib)
    if best is None:
        raise AutotuneError("No configuration produced a successful benchmark.")
    best_cfg = best.config

    def retry_with_room(cfg: RunConfig, sample: BenchSample) -> Optional[RunConfig]:
        """Give a configuration that ran out of (or too low on) VRAM more room."""
        tight = (
            sample.ok
            and sample.vram_free_mib is not None
            and sample.vram_free_mib < opts.headroom_mib
        )
        if not (sample.error_kind == "oom" or tight):
            return None
        if isinstance(cfg.moe_cache_mib, int) and cfg.moe_cache_mib > 0:
            lower = cfg.moe_cache_mib - MOE_CACHE_STEP_MIB
            if lower >= MIN_MOE_CACHE_MIB:
                return cfg.replace(moe_cache_mib=lower, label=f"{cfg.label or 'run'}-room")
            return None
        if cfg.moe_cache_mib == "auto" or cfg.moe_cache_fit or cfg.fit == "on":
            return None
        if model.is_moe and cfg.n_cpu_moe is not None and cfg.n_cpu_moe + 2 <= block_count:
            return cfg.replace(n_cpu_moe=cfg.n_cpu_moe + 2, label=f"{cfg.label or 'run'}-room")
        if not model.is_moe:
            try:
                layers = max(0, int(cfg.n_gpu_layers) - 2)
            except ValueError:
                layers = 0
            return cfg.replace(n_gpu_layers=str(layers), label=f"{cfg.label or 'run'}-room")
        return None

    def run_with_retries(cfg: RunConfig, do_bench: bool = True) -> BenchSample:
        sample = ctx.run_once(cfg, do_bench=do_bench)
        ctx.report(sample)
        for _ in range(2):
            retry = retry_with_room(cfg, sample)
            if retry is None:
                break
            cfg = retry
            sample = ctx.run_once(cfg, do_bench=do_bench)
            ctx.report(sample)
        return sample

    # -------------------------------------------------- MoE expert cache sweep
    # When experts do not all fit on the GPU, llama.cpp can keep a GPU-side
    # cache of CPU-resident experts (--moe-cache-mib). Size that cache from
    # the free VRAM measured after the all-CPU sanity load, then let the
    # benchmark decide whether the all-CPU + cache layout beats the static
    # layer split. Also test auto cache / --moe-cache-fit / CPU miss sharing
    # when advertised by llama-server --help.
    if (
        system.gpus
        and model.is_moe
        and (flags.moe_cache or flags.moe_cache_fit)
        and best_cfg.n_gpu_layers != "0"
        and best_cfg.n_cpu_moe is not None
        and 0 < best_cfg.n_cpu_moe <= block_count
    ):
        cache_candidates: List[RunConfig] = []
        if flags.moe_cache:
            budget = moe_cache_budget(sanity_sample.vram_free_mib, opts.headroom_mib, model.size_bytes / MIB)
            if budget:
                ui.status(f"testing a GPU expert cache (--moe-cache-mib {budget}, sized from measured free VRAM) ...")
                cache_candidates.append(
                    best_cfg.replace(
                        n_cpu_moe=block_count,
                        moe_cache_mib=budget,
                        label=f"cache-{budget}mib",
                    )
                )
            else:
                ui.info("not enough free VRAM for a manual expert cache; keeping the static layer split.")
            if flags.moe_cache_auto:
                cache_candidates.append(
                    best_cfg.replace(
                        n_cpu_moe=block_count,
                        moe_cache_mib="auto",
                        label="cache-auto",
                    )
                )
        if flags.moe_cache_fit:
            cache_candidates.append(
                best_cfg.replace(
                    n_cpu_moe=None,
                    moe_cache_mib=None,
                    moe_cache_fit=True,
                    label="moe-cache-fit",
                )
            )
        for cfg in cache_candidates:
            if cfg.label != cache_candidates[0].label:
                ui.status(f"testing {cfg.describe()} ...")
            cache_sample = run_with_retries(cfg)
            if _is_usable(cache_sample, opts.headroom_mib) and (
                best.tok_s is None or (cache_sample.tok_s or 0.0) > best.tok_s
            ):
                best = cache_sample
                best_cfg = cache_sample.config
                ui.ok(f"expert cache wins: {best_cfg.describe()}")

        if (
            not opts.quick
            and flags.moe_cache_cpu_share
            and best_cfg.moe_cache_mib
            and not best_cfg.moe_cache_fit
        ):
            ui.status("testing hybrid CPU/GPU expert cache miss sharing ...")
            for share in (0.2, 0.4):
                cfg = best_cfg.replace(
                    moe_cache_cpu_share=share,
                    label=f"cpu-share-{share:g}",
                )
                share_sample = run_with_retries(cfg)
                if _is_usable(share_sample, opts.headroom_mib) and (
                    best.tok_s is None or (share_sample.tok_s or 0.0) > best.tok_s
                ):
                    best = share_sample
                    best_cfg = share_sample.config
                    ui.ok(f"CPU cache share wins: {best_cfg.describe()}")

    # ------------------------------------------------------------ auto-fit test
    # Compare llama.cpp's native --fit on (as used by Unsloth Desktop) against
    # our probed manual layout, without interfering with manual candidates.
    if system.gpus and flags.fit and not opts.quick and best_cfg.n_gpu_layers != "0":
        fit_target = max(opts.headroom_mib + RUNTIME_RESERVE_MIB, 1024)
        ui.status(f"testing native auto-fit (--fit on --fit-target {fit_target}) ...")
        fit_cfg = RunConfig(
            n_cpu_moe=None,
            n_gpu_layers="auto",
            spec_type="none",
            kv_type=best_cfg.kv_type,
            flash_attn=best_cfg.flash_attn,
            threads=best_cfg.threads,
            threads_batch=best_cfg.threads_batch,
            moe_cache_mib="auto" if (model.is_moe and flags.moe_cache_auto) else None,
            fit="on",
            fit_target=fit_target if flags.fit_target else None,
            extra=list(opts.extra),
            label="auto-fit",
        )
        fit_sample = ctx.run_once(fit_cfg, do_bench=True)
        ctx.report(fit_sample)
        if _is_usable(fit_sample, opts.headroom_mib) and (
            best.tok_s is None or (fit_sample.tok_s or 0.0) > best.tok_s
        ):
            best = fit_sample
            best_cfg = fit_sample.config
            ui.ok(f"auto-fit wins: {best_cfg.describe()}")

    # ----------------------------------------------------------- PLE offload
    # Some MoE models (e.g. Qwen4) carry large per-layer token embedding
    # tables. llama.cpp can keep those tensors on the CPU (-ot ...=CPU) and
    # stream them lazily with mmap (--load-mode mmap -lzm on), which avoids
    # blowing past RAM/VRAM on 32 GiB / 8 GiB machines. If PLE offload wins,
    # re-size --moe-cache-mib to capture any newly freed VRAM.
    ple = _ple_candidate(model, flags)
    if ple is not None and system.gpus and best_cfg.n_gpu_layers != "0":
        override, lazy_mode = ple
        load_mode = "mmap" if flags.load_mode else None
        if (
            best_cfg.override_tensor != override
            or best_cfg.lazy_mode != lazy_mode
            or (load_mode and best_cfg.load_mode != load_mode)
        ):
            ui.status("per-layer embeddings detected; testing PLE offload to CPU ...")
            cfg = best_cfg.replace(
                override_tensor=override,
                lazy_mode=lazy_mode,
                load_mode=load_mode,
                label="ple-cpu",
            )
            ple_sample = run_with_retries(cfg)
            if _is_usable(ple_sample, opts.headroom_mib) and (
                best.tok_s is None or (ple_sample.tok_s or 0.0) > best.tok_s
            ):
                best = ple_sample
                best_cfg = ple_sample.config
                ui.ok(f"PLE offload wins: {best_cfg.describe()}")

                if (
                    model.is_moe
                    and flags.moe_cache
                    and not best_cfg.moe_cache_fit
                    and best_cfg.fit != "on"
                    and best_cfg.moe_cache_mib != "auto"
                ):
                    new_budget: Optional[int] = None
                    if isinstance(best_cfg.moe_cache_mib, int) and ple_sample.vram_free_mib is not None:
                        candidate = moe_cache_budget(
                            best_cfg.moe_cache_mib + ple_sample.vram_free_mib,
                            opts.headroom_mib,
                            model.size_bytes / MIB,
                        )
                        if candidate and candidate >= best_cfg.moe_cache_mib + MOE_CACHE_STEP_MIB:
                            new_budget = candidate
                    elif best_cfg.moe_cache_mib is None:
                        ple_sanity = ctx.run_once(
                            best_cfg.replace(
                                n_cpu_moe=block_count,
                                moe_cache_mib=None,
                                label="ple-sanity",
                            ),
                            do_bench=False,
                        )
                        ctx.report(ple_sanity)
                        if ple_sanity.ok:
                            new_budget = moe_cache_budget(
                                ple_sanity.vram_free_mib,
                                opts.headroom_mib,
                                model.size_bytes / MIB,
                            )
                    if new_budget:
                        ui.status(f"re-sizing MoE expert cache after PLE offload (--moe-cache-mib {new_budget}) ...")
                        resize_cfg = best_cfg.replace(
                            n_cpu_moe=block_count,
                            moe_cache_mib=new_budget,
                            label=f"ple-cache-{new_budget}mib",
                        )
                        resize_sample = run_with_retries(resize_cfg)
                        if _is_usable(resize_sample, opts.headroom_mib) and (
                            best.tok_s is None or (resize_sample.tok_s or 0.0) > best.tok_s
                        ):
                            best = resize_sample
                            best_cfg = resize_sample.config
                            ui.ok(f"resized cache wins: {best_cfg.describe()}")

    # --------------------------------------------------------------- spec sweep
    specs = _spec_candidates(model, flags, opts.quick)
    ui.status("comparing speculative decoding modes ...")
    for spec_type, draft_max in specs:
        if spec_type == best_cfg.spec_type and draft_max == best_cfg.spec_draft_n_max:
            continue
        cfg = best_cfg.replace(
            spec_type=spec_type,
            spec_draft_n_max=draft_max,
            label=_label_for_spec(spec_type, draft_max),
        )
        spec_sample = run_with_retries(cfg)
        if _is_usable(spec_sample, opts.headroom_mib) and (
            best.tok_s is None or (spec_sample.tok_s or 0.0) > best.tok_s
        ):
            best = spec_sample
            best_cfg = spec_sample.config

    # ---------------------------------------------------------- thorough sweep
    if opts.thorough:
        ui.status(
            "thorough mode: checking KV type, flash attention, threads, ubatch, draft p-min and fit target ..."
        )
        variants: List[RunConfig] = []
        if best_cfg.kv_type != "f16":
            variants.append(best_cfg.replace(kv_type="f16", label="kv-f16"))
        if best_cfg.flash_attn:
            variants.append(best_cfg.replace(flash_attn=False, label="fa-off"))
        low_threads = max(2, (best_cfg.threads or threads) - 2)
        if low_threads != (best_cfg.threads or threads):
            variants.append(best_cfg.replace(threads=low_threads, label="threads-low"))
        if system.physical_cores and system.physical_cores > (best_cfg.threads or threads):
            variants.append(best_cfg.replace(threads=system.physical_cores, label="threads-high"))
        variants.append(best_cfg.replace(threads_batch=max(2, threads_batch - 4), label="batch-low"))
        if flags.ubatch_size and best_cfg.ubatch_size != 1024:
            variants.append(best_cfg.replace(ubatch_size=1024, label="ub-1024"))
        if "draft-mtp" in best_cfg.spec_type and flags.spec_draft_p_min and best_cfg.spec_draft_p_min is None:
            variants.append(best_cfg.replace(spec_draft_p_min=0.7, label="spec-pmin-0.7"))
        gpu = system.primary_gpu
        if (
            gpu
            and gpu.total_mib >= 12288
            and flags.fit
            and flags.fit_target
            and best_cfg.fit_target != 2048
        ):
            variants.append(
                best_cfg.replace(
                    fit="on",
                    fit_target=2048,
                    n_cpu_moe=None,
                    n_gpu_layers="auto",
                    moe_cache_mib="auto" if (model.is_moe and flags.moe_cache_auto) else None,
                    moe_cache_fit=False,
                    moe_cache_cpu_share=None,
                    label="auto-fit-2048",
                )
            )
        for cfg in variants:
            sample = ctx.run_once(cfg, do_bench=True)
            ctx.report(sample)
            if _is_usable(sample, opts.headroom_mib) and (
                best.tok_s is None or (sample.tok_s or 0.0) > best.tok_s
            ):
                best = sample
                best_cfg = sample.config

    # ------------------------------------------------------------ final check
    ui.status("final validation ...")
    validation_runs = 1 if opts.quick else 3
    finals = [
        best_cfg.replace(label="final" if i == 1 else f"final-{i}")
        for i in range(1, validation_runs + 1)
    ]
    final_samples = _bench_configs(ctx, finals)
    (
        best_sample,
        final_validated,
        final_median_tok_s,
        final_stdev_tok_s,
        final_runs,
    ) = _summarize_final_validation(final_samples, best, opts.headroom_mib)
    if not final_validated:
        ui.warn(
            "final validation failed (OOM or below VRAM headroom); "
            "falling back to best sweep sample."
        )
    best_cfg = best_sample.config

    duration = time.monotonic() - started
    report = BenchmarkReport(
        model=model,
        backend=backend,
        system=system,
        ctx=opts.ctx,
        threads=threads,
        threads_batch=threads_batch,
        best=best_cfg,
        best_sample=best_sample,
        attempts=list(attempts),
        duration_s=duration,
        headroom_mib=opts.headroom_mib,
        final_validated=final_validated,
        final_runs=final_runs,
        final_median_tok_s=final_median_tok_s,
        final_stdev_tok_s=final_stdev_tok_s,
    )
    return report


def print_results(ui: Any, report: BenchmarkReport) -> None:
    usable = [s for s in report.attempts if _is_usable(s, report.headroom_mib)]
    usable.sort(key=lambda s: s.tok_s or 0.0, reverse=True)
    ui.section("results", "benchmark")
    if usable:
        has_pp = any(s.prompt_tok_s for s in usable)
        rows = []
        for index, sample in enumerate(usable, start=1):
            cfg = sample.config
            label = cfg.describe()
            if sample is report.best_sample:
                label = ui.green(label + "  ← best")
            row = [
                str(index),
                label,
                f"{sample.tok_s:.1f}",
            ]
            if has_pp:
                row.append(f"{sample.prompt_tok_s:.0f}" if sample.prompt_tok_s else "?")
            row += [
                f"{sample.load_s:.1f}s" if sample.load_s else "?",
                f"{sample.vram_free_mib} MiB" if sample.vram_free_mib is not None else "?",
                "ok",
            ]
            rows.append(row)
        headers = ["#", "configuration", "tok/s"]
        aligns = ["r", "l", "r"]
        if has_pp:
            headers.append("pp tok/s")
            aligns.append("r")
        headers += ["load", "VRAM free", "status"]
        aligns += ["r", "r", "l"]
        ui.table(headers, rows, aligns)
    failures = [s for s in report.attempts if not s.ok]
    if failures:
        ui.info(f"{len(failures)} probe(s) failed (OOM or unsupported flags); see logs for details.")

    best = report.best_sample
    speed_text = f"{best.tok_s:.1f} tok/s"
    if report.final_validated and report.final_median_tok_s is not None:
        if report.final_stdev_tok_s is not None:
            speed_text = (
                f"{report.final_median_tok_s:.1f} ± {report.final_stdev_tok_s:.1f} tok/s "
                f"(median of {report.final_runs} validation runs)"
            )
        elif report.final_runs == 1:
            speed_text = f"{report.final_median_tok_s:.1f} tok/s (1 validation run)"
    ui.ok(
        f"best: {report.best.describe()} → {speed_text}, "
        f"{human_bytes(best.vram_used_mib * 1024 * 1024) if best.vram_used_mib else '?'} VRAM used"
    )
    if not report.final_validated:
        ui.warn("final validation did not pass; result reflects the best earlier sweep sample.")
    ui.info(f"benchmark time: {report.duration_s:.0f}s")
