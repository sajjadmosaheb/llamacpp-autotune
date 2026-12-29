"""Tests for launcher generation."""

from __future__ import annotations

import json
import subprocess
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
--mmproj FILE
--mmproj-device DEVICE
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
        self.assertEqual(path.name, "model-server.bat")
        self.assertEqual(path.parent, self.out / "qwen4-35b-a3b")
        self.assertEqual(result.folder, self.out / "qwen4-35b-a3b")
        self.assertIsNotNone(result.warmup_path)
        self.assertTrue(result.warmup_path.is_file())
        self.assertEqual(result.warmup_path.name, "warmup.ps1")
        warmup = result.warmup_path.read_text(encoding="utf-8")
        self.assertIn("/health", warmup)
        self.assertIn("/v1/chat/completions", warmup)
        self.assertIn("[READY]", warmup)
        self.assertIn("cache_prompt = $true", warmup)
        raw = path.read_bytes()
        self.assertTrue(raw.startswith(b"@echo off\r\n"))
        content = raw.decode("utf-8")
        self.assertIn("http://127.0.0.1:8080/v1", content)
        self.assertIn("wait for [READY]", content)
        self.assertIn("warmup.ps1", content)
        self.assertIn("AUTOTUNE_NO_WARMUP", content)
        self.assertIn("--n-cpu-moe 17", content)
        self.assertIn("--alias qwen4-35b-a3b", content)
        self.assertIn("My Models", content)
        self.assertIn("pause", content)
        self.assertIn("\r\n", content)
        self.assertIn("Only one model can run at a time", content)
        self.assertIn("Port 8080 is already in use", content)
        self.assertIsNotNone(result.config_path)
        self.assertEqual(result.config_path, self.out / "qwen4-35b-a3b" / "report.json")
        payload = json.loads(result.config_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["launcher"]["alias"], "qwen4-35b-a3b")
        self.assertEqual(payload["launcher"]["folder"], str(self.out / "qwen4-35b-a3b"))
        self.assertEqual(payload["launcher"]["mmproj"], False)
        self.assertEqual(payload["launcher"]["warmup"], True)
        self.assertEqual(payload["launcher"]["warmup_script"], str(result.warmup_path))
        self.assertEqual(payload["best"]["n_cpu_moe"], 17)
        self.assertEqual(payload["best_sample"]["tok_s"], 61.6)
        self.assertIsNotNone(result.readme_path)
        self.assertTrue(result.readme_path.is_file())
        readme = result.readme_path.read_text(encoding="utf-8")
        self.assertIn("Only one model can run at a time", readme)
        self.assertIn("model-server.bat", readme)
        self.assertIn("http://127.0.0.1:8080/v1", readme)
        self.assertIn("[READY]", readme)

    def test_launcher_enables_prompt_cache_defaults_when_supported(self) -> None:
        self.report.backend.flags = ServerFlags.parse(
            HELP + "\n-cram, --cache-ram N|auto\n--ctx-checkpoints N\n"
        )
        result = generate_launchers(
            self.report,
            out_dir=self.out,
            port=8080,
            alias="qwen4-35b-a3b",
            target_os="windows",
        )
        content = result.paths[0].read_text(encoding="utf-8")
        self.assertIn("--cache-ram auto", content)
        self.assertIn("--ctx-checkpoints 12", content)
        payload = json.loads(result.config_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["launcher"]["cache_ram"], "auto")
        self.assertEqual(payload["launcher"]["ctx_checkpoints"], 12)

    def test_windows_launcher_enables_mmproj_by_default(self) -> None:
        projector = self.tmp / "mmproj-Tiny-f16.gguf"
        projector.write_bytes(b"x")
        self.report.model.mmproj = projector
        result = generate_launchers(
            self.report,
            out_dir=self.out,
            port=8080,
            alias="qwen4-35b-a3b",
            target_os="windows",
        )
        content = result.paths[0].read_text(encoding="utf-8")
        self.assertTrue(result.mmproj)
        self.assertIn("--mmproj " + str(projector), content)
        self.assertIn("--mmproj-device none", content)
        self.assertIn("Vision: on (projector on CPU)", content)
        self.assertNotIn("--no-mmproj", content)
        readme = result.readme_path.read_text(encoding="utf-8")
        self.assertIn("Vision      : on (projector on CPU)", readme)

    def test_windows_launcher_can_disable_mmproj(self) -> None:
        projector = self.tmp / "mmproj-Tiny-f16.gguf"
        projector.write_bytes(b"x")
        self.report.model.mmproj = projector
        result = generate_launchers(
            self.report,
            out_dir=self.out,
            port=8080,
            alias="qwen4-35b-a3b",
            target_os="windows",
            mmproj=False,
        )
        content = result.paths[0].read_text(encoding="utf-8")
        self.assertFalse(result.mmproj)
        self.assertNotIn("--mmproj ", content)
        self.assertIn("--no-mmproj", content)

    def test_windows_warmup_disables_quickedit_and_shows_mtp_sidecar(self) -> None:
        mtp = self.tmp / "mtp-NemoChonk-Q8_0.gguf"
        mtp.write_bytes(b"x")
        self.report.model.mtp_model = mtp
        self.report.backend.flags = ServerFlags.parse(HELP + "\n-md, --model-draft FNAME\n")
        result = generate_launchers(
            self.report,
            out_dir=self.out,
            port=8080,
            alias="nemochonk",
            target_os="windows",
        )
        bat = result.paths[0].read_text(encoding="utf-8")
        self.assertIn("-md " + str(mtp), bat)
        self.assertIn("MTP   : mtp-NemoChonk-Q8_0.gguf", bat)
        warmup = result.warmup_path.read_text(encoding="utf-8")
        self.assertIn("SetConsoleMode", warmup)
        self.assertIn("0x0040", warmup)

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
        self.assertEqual(path.name, "model-server.sh")
        content = path.read_text(encoding="utf-8")
        self.assertTrue(content.startswith("#!/usr/bin/env bash\n"))
        self.assertIn("exec ", content)
        self.assertIn('PARENT_PID="$$"', content)
        self.assertIn("/health", content)
        self.assertIn("/v1/chat/completions", content)
        self.assertIn("[READY]", content)
        self.assertIn("AUTOTUNE_NO_WARMUP", content)
        self.assertIn("--n-cpu-moe 17", content)
        self.assertIn("My Models", content)
        self.assertIn("http://127.0.0.1:8080/v1", content)
        self.assertIn("Only one model can run at a time", content)
        self.assertIn("if port_in_use; then", content)
        self.assertIn('/dev/tcp/127.0.0.1/8080', content)
        self.assertIn("[ERROR] Port 8080 is already in use.", content)
        readme = result.readme_path.read_text(encoding="utf-8")
        self.assertIn("Run ./model-server.sh from a terminal", readme)

    def test_linux_launcher_syntax(self) -> None:
        from tests.test_entrypoints import _find_working_bash

        bash = _find_working_bash()
        if not bash:
            self.skipTest("no working bash is available on this machine")
        result = generate_launchers(
            self.report,
            out_dir=self.out,
            port=8080,
            alias="qwen4-35b-a3b",
            target_os="linux",
        )
        proc = subprocess.run(
            [bash, "-n", str(result.paths[0])],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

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
