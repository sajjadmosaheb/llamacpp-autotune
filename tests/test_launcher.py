"""Tests for launcher generation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from llamacpp_autotune.args import RunConfig, ServerFlags
from llamacpp_autotune.bench import BenchSample, BenchmarkReport
from llamacpp_autotune.discover import Backend
from llamacpp_autotune.launcher import generate_launchers
from llamacpp_autotune.models import Model
from llamacpp_autotune.sysinfo import SystemInfo
from llamacpp_autotune.util import IS_MACOS

HELP = """
-m, --model MODEL
-ngl, --n-gpu-layers N
-ncmoe, --n-cpu-moe N
-fa, --flash-attn [on|off|auto]
-ctk, --cache-type-k TYPE
-lzm, --lazy-mode MODE
--spec-type TYPE
--jinja
--no-mmproj
--host HOST
--port PORT
--alias ALIAS
"""


def make_report(tmp: Path) -> BenchmarkReport:
    model_dir = tmp / "My Models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "Tiny-Q4_K_M.gguf"
    model_path.write_bytes(b"x")
    model = Model(
        path=model_path,
        shards=[model_path],
        size_bytes=10 * 1024 ** 3,
        name="Tiny MoE",
        arch="llama",
        quant="Q4_K_M",
        block_count=41,
        expert_count=256,
        expert_used=8,
        context_length=32768,
        param_count=35_000_000_000,
        has_mtp=True,
        efforts=["xhigh", "high", "low", "off"],
        kv_bytes_per_token_f16=1024,
    )
    backend = Backend(
        server=Path("C:/llama/llama-server.exe"),
        name="llama.cpp-cuda13",
        kind="cuda13",
        version=(2, 86, 1),
        source="LM Studio",
        vendor_dirs=[],
        flags=ServerFlags.parse(HELP),
    )
    system = SystemInfo(
        os_name="Test",
        os_version="1",
        arch="x86_64",
        cpu="Test CPU",
        physical_cores=14,
        logical_cores=20,
        ram_bytes=64 * 1024 ** 3,
    )
    best = RunConfig(
        n_cpu_moe=17,
        n_gpu_layers="all",
        spec_type="draft-mtp",
        kv_type="q8_0",
        flash_attn=True,
        threads=10,
        threads_batch=16,
    )
    sample = BenchSample(
        ok=True,
        config=best,
        tok_s=61.6,
        prompt_tok_s=800.0,
        completion_tokens=160,
        load_s=12.3,
        elapsed_s=2.6,
        vram_used_mib=14700,
        vram_free_mib=1306,
    )
    return BenchmarkReport(
        model=model,
        backend=backend,
        system=system,
        ctx=32768,
        threads=10,
        threads_batch=16,
        best=best,
        best_sample=sample,
        attempts=[sample],
        duration_s=120.0,
    )


class LauncherTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="autotune-launcher-"))
        self.report = make_report(self.tmp)
        self.out = self.tmp / "out"

    def test_windows_launcher(self) -> None:
        result = generate_launchers(
            self.report,
            out_dir=self.out,
            port=8080,
            alias="qwen4-35b-a3b",
            target_os="windows",
        )
        self.assertEqual(len(result.paths), 1)
        path = result.paths[0]
        self.assertEqual(path.suffix, ".bat")
        raw = path.read_bytes()
        self.assertTrue(raw.startswith(b"@echo off\r\n"))
        content = raw.decode("utf-8")
        self.assertIn("http://127.0.0.1:8080/v1", content)
        self.assertIn("--n-cpu-moe 17", content)
        self.assertIn("--alias qwen4-35b-a3b", content)
        self.assertIn("My Models", content)
        self.assertIn("pause", content)
        self.assertIn("\r\n", content)
        self.assertIsNotNone(result.config_path)
        payload = json.loads(result.config_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["launcher"]["alias"], "qwen4-35b-a3b")
        self.assertEqual(payload["best"]["n_cpu_moe"], 17)
        self.assertEqual(payload["best_sample"]["tok_s"], 61.6)

    def test_linux_launcher(self) -> None:
        result = generate_launchers(
            self.report,
            out_dir=self.out,
            port=8080,
            alias="qwen4-35b-a3b",
            target_os="linux",
        )
        path = result.paths[0]
        self.assertEqual(path.suffix, ".sh")
        content = path.read_text(encoding="utf-8")
        self.assertTrue(content.startswith("#!/usr/bin/env bash\n"))
        self.assertIn("exec ", content)
        self.assertIn("--n-cpu-moe 17", content)
        self.assertIn("My Models", content)
        self.assertIn("http://127.0.0.1:8080/v1", content)

    def test_linux_launcher_quotes_vendor_dir(self) -> None:
        vendor = self.tmp / "vendor $lib `x`"
        vendor.mkdir()
        self.report.backend.vendor_dirs = [vendor]
        result = generate_launchers(
            self.report,
            out_dir=self.out,
            port=8080,
            alias="qwen4-35b-a3b",
            target_os="linux",
        )
        content = result.paths[0].read_text(encoding="utf-8")
        lib_var = "DYLD_LIBRARY_PATH" if IS_MACOS else "LD_LIBRARY_PATH"
        self.assertIn(lib_var + '="', content)
        self.assertIn("vendor \\$lib \\`x\\`", content)
        self.assertIn("${" + lib_var + ":+:$" + lib_var + "}", content)

    def test_custom_port_and_alias(self) -> None:
        result = generate_launchers(
            self.report,
            out_dir=self.out,
            port=8095,
            alias="my-model",
            target_os="windows",
        )
        content = result.paths[0].read_text(encoding="utf-8")
        self.assertIn("http://127.0.0.1:8095/v1", content)
        self.assertIn("--port 8095", content)
        self.assertIn("--alias my-model", content)

    def test_invalid_port(self) -> None:
        with self.assertRaises(Exception):
            generate_launchers(self.report, out_dir=self.out, port=0, target_os="windows")


if __name__ == "__main__":
    unittest.main()
