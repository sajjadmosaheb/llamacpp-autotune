"""Tests for CLI helpers that do not start a server."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from llamacpp_autotune.args import ServerFlags
from llamacpp_autotune.cli import (
    _choose_ctx,
    _dry_run_report,
    _fmt_ctx,
    _run,
    _select_model,
    parse_args,
)
from llamacpp_autotune.discover import Backend, Discovery
from llamacpp_autotune.models import Model, ScanResult, scan_models
from llamacpp_autotune.sysinfo import GPUInfo, SystemInfo
from llamacpp_autotune.ui import UI
from llamacpp_autotune.util import AutotuneError
from tests.gguf_writer import moe_metadata, moe_tensors, write_gguf


def make_system(gpu: bool = True) -> SystemInfo:
    return SystemInfo(
        os_name="Test",
        os_version="1",
        arch="x86_64",
        cpu="Test CPU",
        physical_cores=14,
        logical_cores=20,
        ram_bytes=64 * 1024 ** 3,
        gpus=[GPUInfo(0, "Test GPU", 16384, 16000, "999.0")] if gpu else [],
    )


class SelectModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="autotune-cli-"))
        write_gguf(self.tmp / "Tiny-Q4_K_M.gguf", moe_metadata("Tiny MoE"), moe_tensors())
        write_gguf(self.tmp / "Other-Q5_K_M.gguf", moe_metadata("Other MoE"), moe_tensors())
        self.models = scan_models([self.tmp], use_cache=False).models

    def test_select_by_index(self) -> None:
        self.assertEqual(_select_model(self.models, "1").name, "Other MoE")
        self.assertEqual(_select_model(self.models, "2").name, "Tiny MoE")

    def test_select_by_substring(self) -> None:
        self.assertEqual(_select_model(self.models, "tiny").name, "Tiny MoE")

    def test_select_by_path(self) -> None:
        self.assertEqual(_select_model(self.models, str(self.models[0].path)).name, self.models[0].name)

    def test_ambiguous_query(self) -> None:
        with self.assertRaises(AutotuneError):
            _select_model(self.models, "moe")

    def test_missing_query(self) -> None:
        with self.assertRaises(AutotuneError):
            _select_model(self.models, "does-not-exist")

    def test_index_out_of_range(self) -> None:
        with self.assertRaises(AutotuneError):
            _select_model(self.models, "99")


class ContextTests(unittest.TestCase):
    def test_fmt_ctx(self) -> None:
        self.assertEqual(_fmt_ctx(None), "?")
        self.assertEqual(_fmt_ctx(512), "512")
        self.assertEqual(_fmt_ctx(32768), "32K")
        self.assertEqual(_fmt_ctx(1_048_576), "1.0M")

    def test_non_interactive_defaults(self) -> None:
        ui = UI(color=False, unicode=False)
        model = scan_models([], use_cache=False)  # placeholder
        self.assertEqual(model.models, [])
        tmp = Path(tempfile.mkdtemp(prefix="autotune-ctx-"))
        write_gguf(tmp / "Tiny-Q4_K_M.gguf", moe_metadata("Tiny"), moe_tensors())
        scanned = scan_models([tmp], use_cache=False).models[0]
        self.assertEqual(_choose_ctx(ui, scanned, True), 8192)

    def test_custom_context_is_bounded_by_training_length(self) -> None:
        ui = UI(color=False, unicode=False)
        tmp = Path(tempfile.mkdtemp(prefix="autotune-ctx2-"))
        write_gguf(tmp / "Long-Q4_K_M.gguf", moe_metadata("Long"), moe_tensors())
        scanned = scan_models([tmp], use_cache=False).models[0]
        scanned.context_length = 131072
        self.assertEqual(_choose_ctx(ui, scanned, True), 32768)


class DryRunTests(unittest.TestCase):
    def test_dry_run_report(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="autotune-dry-"))
        write_gguf(
            tmp / "Tiny-Q4_K_M.gguf",
            moe_metadata("Tiny"),
            moe_tensors() + [("blk.4.nextn.eh_proj.weight", (64, 64), 1)],
        )
        model = scan_models([tmp], use_cache=False).models[0]
        model.size_bytes = 10 * 1024 ** 3
        backend = Backend(
            server=Path("llama-server"),
            name="test",
            kind="cuda13",
            flags=ServerFlags.parse("--n-cpu-moe N --spec-type TYPE"),
        )
        report = _dry_run_report(
            model,
            backend,
            make_system(),
            32768,
            "tiny",
            UI(color=False, unicode=False),
            extra=["--cpu-range", "0-11"],
        )
        self.assertEqual(report.best.extra, ["--cpu-range", "0-11"])
        self.assertTrue(report.dry_run)
        self.assertIsNone(report.best_sample.tok_s)
        self.assertEqual(report.ctx, 32768)
        self.assertIsNotNone(report.best.n_cpu_moe)
        self.assertGreaterEqual(report.best.n_cpu_moe or 0, 0)
        self.assertLessEqual(report.best.n_cpu_moe or 0, model.block_count or 0)
        self.assertEqual(report.best.spec_type, "draft-mtp")


class DryRunFlowTests(unittest.TestCase):
    def test_run_wires_extra_args_into_output(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="autotune-flow-"))
        model_path = tmp / "Tiny-Q4_K_M.gguf"
        write_gguf(model_path, moe_metadata("Tiny"), moe_tensors())
        model = scan_models([tmp], use_cache=False).models[0]
        model.size_bytes = 10 * 1024 ** 3
        backend = Backend(
            server=Path("llama-server"),
            name="test-backend",
            kind="cuda13",
            flags=ServerFlags.parse("--n-cpu-moe N --spec-type TYPE"),
        )
        backend.works = True
        discovery = Discovery(backends=[backend], model_dirs=[tmp])
        out_dir = tmp / "out"
        args = parse_args(
            [
                "--model",
                "1",
                "--ctx",
                "8192",
                "--alias",
                "tiny",
                "--out",
                str(out_dir),
                "--dry-run",
                "--yes",
                "--no-opencode",
                "--no-color",
                "--extra-arg=--cpu-range",
                "--extra-arg",
                "0-11",
            ]
        )
        ui = UI(color=False, unicode=False)
        with (
            mock.patch("llamacpp_autotune.cli.collect_system", return_value=make_system()),
            mock.patch("llamacpp_autotune.cli.discover", return_value=discovery),
            mock.patch("llamacpp_autotune.cli.scan_models", return_value=ScanResult(models=[model])),
            mock.patch("llamacpp_autotune.cli.port_in_use", return_value=False),
            mock.patch("llamacpp_autotune.cli.find_processes", return_value=[]),
            mock.patch("llamacpp_autotune.cli.gpu_compute_apps", return_value=[]),
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                code = _run(args, ui)
        self.assertEqual(code, 0)
        payload = json.loads((out_dir / "tiny" / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["best"]["extra"], ["--cpu-range", "0-11"])
        launchers = list((out_dir / "tiny").glob("model-server.*"))
        self.assertEqual(len(launchers), 1)
        self.assertIn("--cpu-range", launchers[0].read_text(encoding="utf-8"))
        self.assertTrue((out_dir / "tiny" / "README.txt").is_file())


class ArgumentTests(unittest.TestCase):
    def test_defaults(self) -> None:
        args = parse_args(["--list"])
        self.assertTrue(args.list)
        self.assertEqual(args.port, 8080)
        self.assertEqual(args.bench_port, 8091)
        self.assertEqual(args.ctx, None)
        self.assertFalse(args.force)
        self.assertEqual(args.extra_arg, [])

    def test_extra_args(self) -> None:
        args = parse_args(["--model", "1", "--extra-arg=--cpu-range", "--extra-arg=0-11"])
        self.assertEqual(args.extra_arg, ["--cpu-range", "0-11"])

    def test_yes_requires_model(self) -> None:
        args = parse_args(["--yes"])
        self.assertTrue(args.yes)


if __name__ == "__main__":
    unittest.main()
