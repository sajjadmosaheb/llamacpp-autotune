"""Command-line entry point for llamacpp-autotune."""

from __future__ import annotations

import argparse
import os
import re
import sys
import traceback
from pathlib import Path
from typing import Any, List, Optional, Sequence

from . import __version__
from .args import RunConfig, thread_heuristic
from .bench import (
    BenchOptions,
    BenchSample,
    BenchmarkReport,
    print_results,
    run_benchmark,
)
from .discover import Backend, Discovery, discover
from .launcher import generate_launchers, print_summary
from .models import Model, scan_models
from .opencode import add_model, find_config, load_config, strip_jsonc
from .sysinfo import SystemInfo, collect_system
from .ui import C, UI, init_console
from .util import (
    GIB,
    MIB,
    AutotuneError,
    find_free_port,
    find_processes,
    gpu_compute_apps,
    human_bytes,
    human_duration,
    human_params,
    port_in_use,
)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="llamacpp-autotune",
        description="Find the fastest llama.cpp configuration for your GGUF models.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--model", help="model path, name substring, or 1-based list index")
    parser.add_argument("--models-dir", action="append", default=[], help="extra folder to scan for GGUF files")
    parser.add_argument("--backend", help="llama-server path or backend name substring")
    parser.add_argument("--ctx", type=int, help="context length for benchmark and launcher (default: ask, 32768)")
    parser.add_argument("--port", type=int, default=8080, help="port written into the launcher (default 8080)")
    parser.add_argument("--bench-port", type=int, default=8091, help="preferred benchmark port (default 8091; 8080 is never used)")
    parser.add_argument("--alias", help="API model alias and OpenCode model id")
    parser.add_argument("--out", default="autotune-out", help="output folder for launchers, configs and logs")
    parser.add_argument(
        "--headroom-mib",
        type=int,
        default=512,
        help="free VRAM to keep after loading and after benchmarking (default 512)",
    )
    parser.add_argument("--max-tokens", type=int, default=160, help="generation tokens per benchmark run")
    parser.add_argument("--load-timeout", type=float, default=600, help="seconds to wait for model load")
    parser.add_argument("--gpu", type=int, help="GPU index to use (default 0)")
    parser.add_argument("--quick", action="store_true", help="fewer benchmark runs")
    parser.add_argument("--thorough", action="store_true", help="also test KV type, flash attention and threads")
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        metavar="ARG",
        help="extra llama-server token added to every benchmark and launcher (repeatable; use --extra-arg=--flag for options)",
    )
    parser.add_argument("--dry-run", action="store_true", help="do not start a server; generate an estimated config")
    parser.add_argument("--force", action="store_true", help="benchmark even if the GPU looks busy")
    parser.add_argument("--yes", action="store_true", help="non-interactive; requires --model")
    parser.add_argument("--add-opencode", action="store_true", help="add the model to OpenCode config without asking")
    parser.add_argument("--no-opencode", action="store_true", help="never modify OpenCode config")
    parser.add_argument(
        "--no-mmproj",
        action="store_true",
        help="do not load the model's image/audio projector (text-only server)",
    )
    parser.add_argument("--opencode-scope", choices=("global", "project"), default="global")
    parser.add_argument("--no-cache", action="store_true", help="ignore cached GGUF metadata")
    parser.add_argument("--no-color", action="store_true", help="disable ANSI colors")
    parser.add_argument("--list", action="store_true", help="list detected GGUF models and exit")
    parser.add_argument("--check", action="store_true", help="show system, backends and model folders, then exit")
    parser.add_argument("--system", action="store_true", help="show system information and exit")
    parser.add_argument("--debug", action="store_true", help="show tracebacks on errors")
    return parser.parse_args(argv)


def _fmt_ctx(value: Optional[int]) -> str:
    if not value:
        return "?"
    if value >= 1_048_576:
        return f"{value / 1_048_576:.1f}M"
    if value >= 1024:
        return f"{value // 1024}K"
    return str(value)


def _print_backends(ui: UI, disc: Discovery) -> None:
    rows = []
    for index, backend in enumerate(disc.backends, start=1):
        if backend.works is True:
            status = ui.green("ready")
        elif backend.works is False:
            status = ui.red("broken")
        else:
            status = ui.yellow("not checked")
        version = ".".join(str(part) for part in backend.version) if any(backend.version) else "?"
        rows.append([str(index), backend.name, backend.kind_label, version, backend.source, status])
    if rows:
        ui.table(
            ["#", "Backend", "Runtime", "Version", "Source", "Status"],
            rows,
            ["r", "l", "l", "r", "l", "l"],
        )
    else:
        ui.warn("No llama-server binary was found.")
    for backend in disc.backends:
        if backend.works is False:
            ui.info(f"{backend.name}: {backend.error}")
    if disc.notes:
        ui.info("CUDA: " + " · ".join(disc.notes))
    if disc.model_dirs:
        ui.info("model folders: " + ", ".join(str(p) for p in disc.model_dirs))
    else:
        ui.warn("No model folders found. Use --models-dir or set GGUF_DIRS.")


def _model_line(model: Model) -> str:
    moe = f"MoE {model.expert_count}x{model.expert_used or '?'}" if model.is_moe else "dense"
    bits = [model.quant or "?", human_bytes(model.size_bytes)]
    if model.param_count:
        bits.append(human_params(model.param_count))
    bits.append(moe)
    if model.context_length:
        bits.append(f"ctx {_fmt_ctx(model.context_length)}")
    if model.has_mtp:
        bits.append("MTP")
    if model.has_ple:
        bits.append("PLE")
    if model.mmproj:
        bits.append("vision")
    return "  ·  ".join(bits)


def _print_models(ui: UI, models: Sequence[Model]) -> None:
    for index, model in enumerate(models, start=1):
        number = ui.paint(f"{index:>2})", C.BOLD, C.CYAN)
        print(f"  {number} {model.name}  ·  {_model_line(model)}")


def _model_menu_items(models: Sequence[Model]) -> List[str]:
    return [f"{model.name}  ·  {_model_line(model)}" for model in models]


def _select_model(models: Sequence[Model], query: str) -> Model:
    query = query.strip()
    if query.isdigit():
        index = int(query)
        if 1 <= index <= len(models):
            return models[index - 1]
        raise AutotuneError(f"model index {index} is out of range (1-{len(models)})")
    path = Path(query).expanduser()
    if path.is_file():
        resolved = path.resolve()
        for model in models:
            if model.path.resolve() == resolved:
                return model
        raise AutotuneError(f"model file is not under the scanned folders: {path}")
    low = query.lower()
    matches = [
        model
        for model in models
        if low in str(model.path).lower() or low in model.name.lower() or low in model.alias.lower()
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise AutotuneError(f"no model matches {query!r}")
    names = ", ".join(f"{i + 1}) {m.name} {m.quant}" for i, m in enumerate(matches[:8]))
    raise AutotuneError(f"model query {query!r} is ambiguous: {names}")


def _select_backend(working: Sequence[Backend], query: str) -> Backend:
    path = Path(query).expanduser()
    if path.is_file():
        resolved = path.resolve()
        for backend in working:
            if backend.server.resolve() == resolved:
                return backend
        raise AutotuneError(f"backend is not available: {path}")
    low = query.lower()
    matches = [b for b in working if low in b.name.lower() or low in str(b.server).lower()]
    if matches:
        return matches[0]
    raise AutotuneError(f"no working backend matches {query!r}")


def _choose_ctx(ui: UI, model: Model, non_interactive: bool) -> int:
    trained = model.context_length or 32768
    candidates = [value for value in (8192, 16384, 32768, 65536, 131072) if value <= trained]
    if not candidates:
        candidates = [trained]
    if 32768 in candidates:
        default_ctx = 32768
    elif 16384 in candidates:
        default_ctx = 16384
    else:
        default_ctx = candidates[-1]
    if non_interactive:
        return default_ctx

    items = []
    for value in candidates:
        kv = model.kv_bytes(value, "q8_0")
        kv_text = f"  (~{human_bytes(kv)} KV q8_0)" if kv else ""
        marker = "  · recommended" if value == default_ctx else ""
        items.append(f"{value:>7,} tokens{kv_text}{marker}")
    items.append("custom ...")
    default_index = candidates.index(default_ctx)
    choice = ui.menu("Context length (more context uses more VRAM):", items, default=default_index)
    if choice is None:
        raise AutotuneError("cancelled")
    if choice == len(candidates):
        raw = ui.ask("Custom context length", str(default_ctx))
        try:
            value = int(raw.replace(",", "").replace("_", ""))
        except ValueError:
            raise AutotuneError(f"invalid context length: {raw!r}") from None
        if value < 512:
            raise AutotuneError("context length must be at least 512")
        return value
    return candidates[choice]


def _environment_warnings(system: SystemInfo, model: Model, launcher_port: int) -> List[str]:
    warnings: List[str] = []
    gpu = system.primary_gpu
    model_mib = model.size_bytes / MIB
    if gpu:
        threshold = max(4096, int(model_mib * 0.35))
        if gpu.free_mib < threshold:
            warnings.append(
                f"Only {gpu.free_mib} MiB VRAM is free on {gpu.name}; the benchmark needs the GPU to itself."
            )
    else:
        warnings.append("No NVIDIA GPU detected; the benchmark will run on CPU and may be slow.")

    names = ["llama-server", "llama-cli", "ollama", "koboldcpp", "vllm"]
    processes = find_processes(names)
    if processes:
        text = ", ".join(f"{p.name} (pid {p.pid})" for p in processes[:4])
        warnings.append(f"Running inference process(es): {text}")

    def memory_mib(app: Dict[str, Any]) -> float:
        try:
            return float(str(app.get("memory", "")).split()[0])
        except (ValueError, IndexError):
            return 0.0

    apps = [app for app in gpu_compute_apps() if memory_mib(app) >= 64]
    if apps:
        text = ", ".join(f"pid {app['pid']} ({app['name']}, {app['memory']} MiB)" for app in apps[:4])
        warnings.append(f"GPU compute apps detected: {text}")

    port_8080_busy = port_in_use(8080)
    if launcher_port == 8080 and port_8080_busy:
        warnings.append(
            "Port 8080 is already in use; benchmarks use a separate port, "
            "but stop the existing server before running the new launcher."
        )
    else:
        if port_8080_busy:
            warnings.append("Port 8080 is already in use; benchmarks use a separate port and never touch it.")
        if port_in_use(launcher_port):
            warnings.append(f"Port {launcher_port} is already in use; stop that server before running the new launcher.")
    if not model.is_moe and system.ram_bytes and model.size_bytes > system.ram_bytes * 0.9:
        warnings.append("Model is larger than 90% of RAM; mmap paging may slow loading and inference.")
    return warnings


def _preflight(ui: UI, args: argparse.Namespace, launcher_port: int, warnings: Sequence[str]) -> bool:
    """Explain what must be idle, then ask for explicit confirmation."""
    if args.dry_run:
        if warnings:
            ui.section("safety", "environment check")
            for warning in warnings:
                ui.warn(warning)
        ui.info("dry run: no server is started, so LM Studio can stay open.")
        return True

    ui.section("ready", "before the benchmark")
    ui.kv(
        [
            ("Server port", f"{launcher_port} (fixed for the generated server)"),
            ("Bench port", "a free port near 8091; 8080 is never used"),
            ("One model", "only one llama-server can run at a time"),
        ]
    )
    ui.info("1. In LM Studio, eject/unload every loaded model.")
    ui.info("2. Close games, renders, OBS, and other GPU-heavy apps.")
    ui.info("3. Leave the machine idle while the benchmark runs.")
    if warnings:
        ui.warn("Problems detected:")
        for warning in warnings:
            ui.warn(warning)

    if args.force:
        ui.warn("--force: continuing without confirmation.")
        return True
    if args.yes:
        if warnings:
            raise AutotuneError(
                "Refusing to benchmark while the GPU is busy. "
                "Stop the running server/apps, or pass --force."
            )
        return True

    question = (
        "Continue anyway? The benchmark will use the GPU."
        if warnings
        else "Is LM Studio empty and the GPU idle? Start the benchmark?"
    )
    if not ui.confirm(question, default=not warnings):
        ui.info("cancelled")
        return False
    return True


def _dry_run_report(
    model: Model,
    backend: Backend,
    system: SystemInfo,
    ctx: int,
    alias: str,
    ui: UI,
    extra: Sequence[str] = (),
) -> BenchmarkReport:
    threads, threads_batch = thread_heuristic(system)
    gpu = system.primary_gpu
    block_count = model.block_count or 32
    model_mib = model.size_bytes / MIB if model.size_bytes else 0.0
    if model.is_moe:
        if gpu and model_mib:
            fraction = 1.0 - (gpu.total_mib * 0.9 / model_mib)
        else:
            fraction = 0.5
        fraction = max(0.0, min(1.0, fraction))
        n_cpu_moe: Optional[int] = round(block_count * fraction)
        n_gpu_layers = "all"
    else:
        n_cpu_moe = None
        if gpu and model_mib and model_mib <= gpu.total_mib * 0.85:
            n_gpu_layers = "all"
        elif gpu and model_mib:
            n_gpu_layers = str(max(0, int(block_count * (gpu.total_mib * 0.85 / model_mib))))
        else:
            n_gpu_layers = "0"
    flags = backend.flags
    spec_draft_n_max = 1 if (model.has_mtp and flags and flags.spec_draft_n_max) else None
    best = RunConfig(
        n_cpu_moe=n_cpu_moe,
        n_gpu_layers=n_gpu_layers,
        spec_type="draft-mtp" if model.has_mtp else "none",
        spec_draft_n_max=spec_draft_n_max,
        kv_type="q8_0",
        flash_attn=True,
        threads=threads,
        threads_batch=threads_batch,
        extra=list(extra),
        label="dry-run",
    )
    sample = BenchSample(ok=True, config=best, tok_s=None)
    return BenchmarkReport(
        model=model,
        backend=backend,
        system=system,
        ctx=ctx,
        threads=threads,
        threads_batch=threads_batch,
        best=best,
        best_sample=sample,
        attempts=[],
        dry_run=True,
        duration_s=0.0,
    )


def _open_code_section(
    ui: UI,
    args: argparse.Namespace,
    model: Model,
    report: BenchmarkReport,
    alias: str,
    port: int,
) -> None:
    ui.section("opencode", "OpenCode")
    if args.no_opencode:
        ui.info("skipped (--no-opencode)")
        return
    scope = args.opencode_scope
    config_path = find_config(scope)
    ui.info(f"Add this model to {config_path} as local/{alias}.")
    ui.info("Only one model can run at a time; the entry always points at port 8080.")
    if args.add_opencode:
        do_add = True
    elif args.yes:
        do_add = False
    else:
        do_add = ui.confirm(f"Add {alias} to the OpenCode config?", default=True)
    if not do_add:
        ui.info("skipped")
        return

    existing = False
    if config_path.is_file():
        try:
            current = load_config(config_path)
            providers = current.get("providers")
            provider = providers.get("local") if isinstance(providers, dict) else None
            models = provider.get("models") if isinstance(provider, dict) else None
            existing = isinstance(models, dict) and alias in models
        except AutotuneError:
            pass
        original = config_path.read_text(encoding="utf-8")
        if strip_jsonc(original) != original.lstrip("\ufeff"):
            ui.warn("comments/trailing commas in the OpenCode config will be normalized (a backup is created).")
    else:
        if not (args.yes or args.add_opencode):
            if not ui.confirm(f"Create a new OpenCode config at {config_path}?", default=True):
                return

    output = min(16384, max(1024, report.ctx // 2))
    display_name = f"{model.name} {model.quant}".strip()
    path, backup, note, ref = add_model(
        scope=scope,
        port=port,
        model_id=alias,
        display_name=display_name,
        ctx=report.ctx,
        output=output,
        efforts=model.efforts,
    )
    if backup:
        ui.info(f"backup: {backup}")
    if note:
        ui.warn(note)
    action = "updated" if existing else "added"
    ui.ok(f"{action} {ref} in {path}")
    if model.efforts:
        variants = [e for e in model.efforts if e not in ("off", "none")]
        toggle = " + #none" if any(e in ("off", "none") for e in model.efforts) else ""
        if variants:
            ui.info("reasoning variants: " + ", ".join("#" + v for v in variants) + toggle)
            ui.hint(f"  opencode run --model {ref}#xhigh \"...\"")
    ui.hint("Pick it in OpenCode with /models, or use:")
    ui.hint(f"  opencode run --model {ref} \"...\"")


def _run(args: argparse.Namespace, ui: UI) -> int:
    ui.section(1, "System")
    system = collect_system()
    ui.kv(system.summary_rows())
    if args.system:
        return 0

    ui.section(2, "llama.cpp & models")
    ui.status("looking for backends, CUDA runtimes and GGUF folders ...")
    extra_dirs = [Path(value) for value in (args.models_dir or [])]
    disc = discover(
        system,
        extra_model_dirs=extra_dirs,
        do_probe=True,
        progress=ui.progress,
    )
    _print_backends(ui, disc)
    if args.check:
        return 0
    if not disc.backends:
        raise AutotuneError(
            "No llama-server found. Install llama.cpp or LM Studio, or set LLAMA_SERVER=/path/to/llama-server."
        )
    working = disc.working_backends
    if not working:
        raise AutotuneError(
            "Found llama-server binaries, but all of them failed to start. "
            "Open LM Studio once so its runtimes are complete, or pass --backend."
        )
    if not disc.model_dirs:
        raise AutotuneError(
            "No GGUF model folders found. Use --models-dir PATH or set GGUF_DIRS=dir1;dir2."
        )

    ui.status("reading GGUF metadata ...")
    scan = scan_models(disc.model_dirs, use_cache=not args.no_cache, progress=ui.progress)
    if scan.models:
        ui.ok(
            f"found {len(scan.models)} model(s)"
            + (f"  (cache hits: {scan.from_cache})" if scan.from_cache else "")
        )
    for path, error in scan.skipped[:5]:
        ui.warn(f"skipped {path.name}: {error}")
    if scan.skipped and len(scan.skipped) > 5:
        ui.warn(f"... and {len(scan.skipped) - 5} more skipped file(s)")
    if not scan.models:
        raise AutotuneError("No readable GGUF models found in: " + ", ".join(str(p) for p in disc.model_dirs))

    if args.list:
        _print_models(ui, scan.models)
        return 0

    if args.model:
        model = _select_model(scan.models, args.model)
    elif args.yes:
        raise AutotuneError("--yes requires --model (path, name substring or list index)")
    else:
        choice = ui.menu(
            "Which model do you want to build a server for?",
            _model_menu_items(scan.models),
        )
        if choice is None:
            return 0
        model = scan.models[choice]

    ui.section(3, "Model")
    ui.kv(model.summary_rows())

    ui.section(4, "Runtime & benchmark")
    if args.backend:
        backend = _select_backend(working, args.backend)
    else:
        backend = working[0]
    vendor_text = ", ".join(str(p) for p in backend.vendor_dirs) if backend.vendor_dirs else "none"
    flags = backend.flags
    features = []
    if flags:
        if flags.n_cpu_moe:
            features.append("n-cpu-moe")
        if flags.spec_type:
            features.append("spec-type")
        if flags.lazy_mode:
            features.append("lazy-mode")
        if flags.moe_cache:
            features.append("moe-cache")
        if flags.override_tensor:
            features.append("tensor-override")
        if flags.load_mode:
            features.append("load-mode")
        if flags.spec_draft_n_max:
            features.append("draft-n-max")
        if flags.jinja:
            features.append("jinja")
    ui.kv(
        [
            ("Server", str(backend.server)),
            ("Backend", f"{backend.name}  ({backend.kind_label})"),
            ("Vendor libs", vendor_text),
            ("Features", ", ".join(features) if features else "?"),
        ]
    )

    mmproj_enabled = bool(model.mmproj) and not args.no_mmproj
    if model.mmproj:
        if args.no_mmproj:
            ui.info("image input: off (--no-mmproj)")
        elif flags and not flags.mmproj and flags.raw:
            ui.warn("this backend does not advertise --mmproj; image input will be off.")
            mmproj_enabled = False
        else:
            ui.info(f"image input: on (projector on CPU: {model.mmproj.name})")
    else:
        ui.info("image input: off (no mmproj file next to the model)")

    if args.ctx is not None:
        ctx = args.ctx
    else:
        ctx = _choose_ctx(ui, model, args.yes)
    if ctx < 512:
        raise AutotuneError("context length must be at least 512")
    if model.context_length and ctx > model.context_length:
        ui.warn(f"Context {ctx:,} is above the model's trained limit of {model.context_length:,}.")
    kv_est = model.kv_bytes(ctx, "q8_0")
    if kv_est:
        ui.info(f"estimated KV cache at {ctx:,} tokens: ~{human_bytes(kv_est)} (q8_0)")

    alias = args.alias or model.alias
    if not re.fullmatch(r"[A-Za-z0-9._-]+", alias):
        raise AutotuneError("alias may only contain letters, digits, '.', '_' and '-'")
    launcher_port = args.port
    if not (1 <= launcher_port <= 65535):
        raise AutotuneError(f"invalid --port {launcher_port}")
    if args.bench_port == 8080:
        raise AutotuneError("--bench-port may not be 8080 (reserved for your running server)")
    bench_port = find_free_port(args.bench_port, avoid={8080, launcher_port})
    gpu_index = args.gpu if args.gpu is not None else (0 if system.gpus else None)
    if gpu_index is not None and system.gpus and not (0 <= gpu_index < len(system.gpus)):
        raise AutotuneError(f"--gpu {gpu_index} is out of range (detected {len(system.gpus)} GPU(s))")

    warnings = _environment_warnings(system, model, launcher_port)
    if not _preflight(ui, args, launcher_port, warnings):
        return 1

    out_dir = Path(args.out).expanduser().resolve()
    log_dir = out_dir / "logs"

    if args.dry_run:
        ui.warn("dry run: no server is started; parameters are estimates, not measurements.")
        if model.is_moe and flags and flags.moe_cache:
            ui.info("a real run sizes --moe-cache-mib from measured free VRAM and benchmarks it.")
        report = _dry_run_report(model, backend, system, ctx, alias, ui, extra=args.extra_arg)
    else:
        opts = BenchOptions(
            ctx=ctx,
            quick=args.quick,
            thorough=args.thorough,
            headroom_mib=args.headroom_mib,
            max_tokens=args.max_tokens,
            load_timeout=args.load_timeout,
            log_dir=log_dir,
            gpu_index=gpu_index,
            extra=list(args.extra_arg),
            mmproj=mmproj_enabled,
        )
        report = run_benchmark(model, backend, system, opts, ui, alias=alias, port=bench_port)
        print_results(ui, report)

    result = generate_launchers(
        report,
        out_dir=out_dir,
        port=launcher_port,
        alias=alias,
        flags=backend.flags,
        mmproj=mmproj_enabled,
    )
    _open_code_section(ui, args, model, report, alias, launcher_port)
    print_summary(ui, report, result)
    if report.dry_run:
        ui.hint("")
        ui.hint("This was a dry run. Run again without --dry-run (with the GPU idle) to measure real speeds.")
    else:
        ui.hint("")
        ui.hint("Tip: keep the launcher window open while OpenCode is using the model; Ctrl+C stops the server.")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    init_console()
    ui = UI(color=not args.no_color)
    ui.banner(__version__)
    try:
        return _run(args, ui)
    except KeyboardInterrupt:
        print()
        ui.warn("interrupted")
        return 130
    except AutotuneError as exc:
        print()
        ui.error(str(exc))
        return 1
    except Exception as exc:  # pragma: no cover - defensive
        print()
        if args.debug:
            traceback.print_exc()
        ui.error(f"unexpected error: {exc}")
        if not args.debug:
            ui.hint("Re-run with --debug to see the traceback.")
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
