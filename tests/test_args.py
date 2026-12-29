"""Tests for server flag detection and command construction."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from llamacpp_autotune.args import (
    RunConfig,
    ServerFlags,
    build_server_args,
    command_line,
    thread_heuristic,
)
from llamacpp_autotune.models import Model
from llamacpp_autotune.sysinfo import SystemInfo

HELP = """
usage: llama-server [options]

-m, --model MODEL
-ngl, --n-gpu-layers N
-ncmoe, --n-cpu-moe N
-fa, --flash-attn [on|off|auto]
-ctk, --cache-type-k TYPE
-ctv, --cache-type-v TYPE
-t, --threads N
-tb, --threads-batch N
-lzm, --lazy-mode MODE
--spec-type TYPE
--spec-draft-n-max N
--jinja
--mmproj FILE
--mmproj-device DEVICE
--no-mmproj
--metrics
--host HOST
--port PORT
--alias ALIAS
"""

ADVANCED_HELP = """
-lm, --load-mode MODE
-ot, --override-tensor <tensor name pattern>=<buffer type>,...
--moe-cache-mib N|auto
--moe-cache-cpu-share F
--moe-cache-fit
--spec-draft-p-min P
--spec-ngram-mod-n-match N
--spec-ngram-mod-n-min N
--spec-ngram-mod-n-max N
-fit, --fit [on|off]
-fitt, --fit-target MiB
-ub, --ubatch-size N
--no-mmproj-offload
-kvu, --kv-unified
-cram, --cache-ram N|auto
--ctx-checkpoints N
--no-context-shift
"""


def make_model(tmp: Path) -> Model:
    path = tmp / "Tiny-Q4_K_M.gguf"
    path.write_bytes(b"x")
    return Model(
        path=path,
        shards=[path],
        size_bytes=1,
        name="Tiny",
        arch="llama",
        quant="Q4_K_M",
        block_count=4,
        expert_count=8,
        expert_used=2,
        context_length=8192,
        param_count=1000,
        has_mtp=True,
        efforts=["xhigh", "high", "low", "off"],
        kv_bytes_per_token_f16=1024,
    )


def make_system(physical: int, logical: int) -> SystemInfo:
    return SystemInfo(
        os_name="Test",
        os_version="1",
        arch="x86_64",
        cpu="Test CPU",
        physical_cores=physical,
        logical_cores=logical,
        ram_bytes=32 * 1024 ** 3,
    )


class ServerFlagsTests(unittest.TestCase):
    def test_parse_help(self) -> None:
        flags = ServerFlags.parse(HELP + ADVANCED_HELP)
        self.assertTrue(flags.n_cpu_moe)
        self.assertTrue(flags.spec_type)
        self.assertTrue(flags.lazy_mode)
        self.assertTrue(flags.jinja)
        self.assertTrue(flags.mmproj)
        self.assertTrue(flags.mmproj_device)
        self.assertTrue(flags.no_mmproj)
        self.assertTrue(flags.metrics)
        self.assertTrue(flags.flash_attn)
        self.assertTrue(flags.cache_type)
        self.assertTrue(flags.moe_cache)
        self.assertTrue(flags.moe_cache_auto)
        self.assertTrue(flags.moe_cache_cpu_share)
        self.assertTrue(flags.moe_cache_fit)
        self.assertTrue(flags.override_tensor)
        self.assertTrue(flags.load_mode)
        self.assertTrue(flags.spec_draft_n_max)
        self.assertTrue(flags.spec_draft_p_min)
        self.assertTrue(flags.fit)
        self.assertTrue(flags.fit_target)
        self.assertTrue(flags.ubatch_size)
        self.assertTrue(flags.no_mmproj_offload)
        self.assertTrue(flags.kv_unified)
        self.assertTrue(flags.cache_ram)
        self.assertTrue(flags.cache_ram_auto)
        self.assertTrue(flags.ctx_checkpoints)
        self.assertTrue(flags.no_context_shift)
        self.assertTrue(flags.no_webui is False)
        self.assertTrue(flags.reasoning_effort is False)

    def test_unknown_flags_are_false(self) -> None:
        flags = ServerFlags.parse("--model MODEL --port PORT")
        self.assertFalse(flags.n_cpu_moe)
        self.assertFalse(flags.spec_type)
        self.assertFalse(flags.lazy_mode)
        self.assertFalse(flags.flash_attn)
        self.assertFalse(flags.moe_cache)
        self.assertFalse(flags.override_tensor)
        self.assertFalse(flags.load_mode)
        self.assertFalse(flags.spec_draft_n_max)


class BuildArgsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="autotune-args-"))
        self.model = make_model(self.tmp)
        self.flags = ServerFlags.parse(HELP)
        self.cfg = RunConfig(
            n_cpu_moe=17,
            n_gpu_layers="all",
            spec_type="draft-mtp",
            kv_type="q8_0",
            flash_attn=True,
            threads=10,
            threads_batch=16,
        )

    def test_moe_command(self) -> None:
        args = build_server_args(
            Path("llama-server"),
            self.model,
            self.cfg,
            32768,
            8080,
            "qwen4-35b-a3b",
            self.flags,
        )
        self.assertEqual(args[0], "llama-server")
        self.assertEqual(args[args.index("--n-cpu-moe") + 1], "17")
        self.assertEqual(args[args.index("-c") + 1], "32768")
        self.assertEqual(args[args.index("-np") + 1], "1")
        self.assertEqual(args[args.index("--port") + 1], "8080")
        self.assertEqual(args[args.index("--alias") + 1], "qwen4-35b-a3b")
        self.assertEqual(args[args.index("-fa") + 1], "on")
        self.assertEqual(args[args.index("-ctk") + 1], "q8_0")
        self.assertEqual(args[args.index("-ctv") + 1], "q8_0")
        self.assertEqual(args[args.index("-t") + 1], "10")
        self.assertEqual(args[args.index("-tb") + 1], "16")
        self.assertEqual(args[args.index("-lzm") + 1], "auto")
        self.assertEqual(args[args.index("--spec-type") + 1], "draft-mtp")
        self.assertEqual(args[args.index("--spec-draft-n-max") + 1], "2")
        self.assertIn("--jinja", args)
        self.assertIn("--no-mmproj", args)
        self.assertIn("--metrics", args)

    def test_unsupported_flags_are_not_emitted(self) -> None:
        args = build_server_args(
            Path("llama-server"),
            self.model,
            self.cfg,
            8192,
            8091,
            "tiny",
            ServerFlags(),
        )
        for flag in ("--n-cpu-moe", "-fa", "-ctk", "-ctv", "-lzm", "--spec-type", "--jinja", "--no-mmproj"):
            self.assertNotIn(flag, args)
        self.assertIn("-ngl", args)

    def test_mmproj(self) -> None:
        projector = self.tmp / "mmproj-Tiny-f16.gguf"
        projector.write_bytes(b"x")
        self.model.mmproj = projector
        args = build_server_args(
            Path("llama-server"),
            self.model,
            self.cfg,
            8192,
            8091,
            "tiny",
            self.flags,
            mmproj=True,
        )
        self.assertEqual(args[args.index("--mmproj") + 1], str(projector))
        self.assertEqual(args[args.index("--mmproj-device") + 1], "none")
        self.assertNotIn("--no-mmproj", args)

    def test_separate_mtp_sidecar_emits_model_draft(self) -> None:
        mtp = self.tmp / "mtp-NemoChonk-Q8_0.gguf"
        mtp.write_bytes(b"x")
        self.model.mtp_model = mtp
        flags = ServerFlags.parse(HELP + "\n-md, --model-draft FNAME\n")
        args = build_server_args(
            Path("llama-server"),
            self.model,
            self.cfg,
            32768,
            8080,
            "nemochonk",
            flags,
        )
        self.assertEqual(args[args.index("--spec-type") + 1], "draft-mtp")
        self.assertEqual(args[args.index("-md") + 1], str(mtp))

        # Older llama-server without -md omits -md cleanly.
        args_no_md = build_server_args(
            Path("llama-server"),
            self.model,
            self.cfg,
            32768,
            8080,
            "nemochonk",
            self.flags,
        )
        self.assertNotIn("-md", args_no_md)

    def test_extra_args_propagate(self) -> None:
        cfg = self.cfg.replace(extra=["--cpu-range", "0-11", "--cpu-range-batch", "0-19"])
        args = build_server_args(
            Path("llama-server"),
            self.model,
            cfg,
            32768,
            8080,
            "tiny",
            self.flags,
        )
        self.assertEqual(args[-4:], ["--cpu-range", "0-11", "--cpu-range-batch", "0-19"])

    def test_draft_n_max_requires_flag(self) -> None:
        help_without_draft = HELP.replace("--spec-draft-n-max N\n", "")
        args = build_server_args(
            Path("llama-server"),
            self.model,
            self.cfg,
            32768,
            8091,
            "tiny",
            ServerFlags.parse(help_without_draft),
        )
        self.assertIn("--spec-type", args)
        self.assertNotIn("--spec-draft-n-max", args)

    def test_dense_model_has_no_cpu_moe(self) -> None:
        dense = make_model(self.tmp)
        dense.expert_count = None
        dense.expert_used = None
        args = build_server_args(
            Path("llama-server"),
            dense,
            self.cfg,
            8192,
            8091,
            "tiny",
            self.flags,
        )
        self.assertNotIn("--n-cpu-moe", args)

    def test_advanced_flags_are_emitted_when_supported(self) -> None:
        flags = ServerFlags.parse(HELP + ADVANCED_HELP)
        cfg = self.cfg.replace(
            spec_type="draft-mtp,ngram-mod",
            spec_draft_n_max=1,
            moe_cache_mib=8192,
            override_tensor="per_layer_token_embd=CPU",
            lazy_mode="on",
            load_mode="mmap",
        )
        args = build_server_args(
            Path("llama-server"),
            self.model,
            cfg,
            32768,
            8080,
            "tiny",
            flags,
        )
        self.assertEqual(args[args.index("--moe-cache-mib") + 1], "8192")
        self.assertEqual(args[args.index("-ot") + 1], "per_layer_token_embd=CPU")
        self.assertEqual(args[args.index("-lzm") + 1], "on")
        self.assertEqual(args[args.index("--load-mode") + 1], "mmap")
        self.assertEqual(args[args.index("--spec-draft-n-max") + 1], "1")
        self.assertEqual(args[args.index("--spec-ngram-mod-n-match") + 1], "24")
        self.assertEqual(args[args.index("--spec-ngram-mod-n-min") + 1], "48")
        self.assertEqual(args[args.index("--spec-ngram-mod-n-max") + 1], "64")
        self.assertIn("cache 8192 MiB", cfg.describe())
        self.assertIn("PLE→CPU", cfg.describe())
        self.assertIn("lazy on", cfg.describe())
        self.assertIn("load mmap", cfg.describe())

    def test_advanced_flags_are_not_emitted_when_unsupported(self) -> None:
        legacy_flags = ServerFlags.parse(HELP)
        cfg = self.cfg.replace(
            spec_type="draft-mtp,ngram-mod",
            spec_draft_n_max=1,
            moe_cache_mib=8192,
            override_tensor="per_layer_token_embd=CPU",
            lazy_mode="on",
            load_mode="mmap",
        )
        args = build_server_args(
            Path("llama-server"),
            self.model,
            cfg,
            32768,
            8091,
            "tiny",
            legacy_flags,
        )
        for flag in (
            "--moe-cache-mib",
            "-ot",
            "--load-mode",
            "--spec-ngram-mod-n-match",
            "--spec-ngram-mod-n-min",
            "--spec-ngram-mod-n-max",
        ):
            self.assertNotIn(flag, args)
        self.assertEqual(args[args.index("-lzm") + 1], "on")
        self.assertEqual(args[args.index("--spec-draft-n-max") + 1], "1")

    def test_command_line_contains_server(self) -> None:
        text = command_line([str(Path("llama-server")), "-m", str(self.model.path)])
        self.assertIn("llama-server", text)
        self.assertIn(str(self.model.path), text)

    def test_mmproj_prefers_no_mmproj_offload_when_supported(self) -> None:
        projector = self.tmp / "mmproj-Tiny-bf16.gguf"
        projector.write_bytes(b"x")
        self.model.mmproj = projector
        flags = ServerFlags.parse(HELP + ADVANCED_HELP)
        args = build_server_args(
            Path("llama-server"),
            self.model,
            self.cfg,
            8192,
            8091,
            "tiny",
            flags,
            mmproj=True,
        )
        self.assertEqual(args[args.index("--mmproj") + 1], str(projector))
        self.assertIn("--no-mmproj-offload", args)
        self.assertNotIn("--mmproj-device", args)

    def test_fit_on_and_unsloth_style_flags(self) -> None:
        flags = ServerFlags.parse(HELP + ADVANCED_HELP)
        cfg = RunConfig(
            n_cpu_moe=None,
            n_gpu_layers="auto",
            fit="on",
            fit_target=2048,
            moe_cache_mib="auto",
            spec_type="draft-mtp",
            spec_draft_n_max=2,
            spec_draft_p_min=0.7,
            ubatch_size=1024,
            kv_unified=True,
            cache_ram="auto",
            ctx_checkpoints=12,
            no_context_shift=True,
        )
        args = build_server_args(Path("llama-server"), self.model, cfg, 65536, 8080, "qwen4", flags)
        self.assertEqual(args[args.index("--fit") + 1], "on")
        self.assertEqual(args[args.index("--fit-target") + 1], "2048")
        self.assertNotIn("-ngl", args)
        self.assertNotIn("--n-cpu-moe", args)
        self.assertEqual(args[args.index("--moe-cache-mib") + 1], "auto")
        self.assertEqual(args[args.index("--spec-draft-n-max") + 1], "2")
        self.assertEqual(args[args.index("--spec-draft-p-min") + 1], "0.7")
        self.assertEqual(args[args.index("-ub") + 1], "1024")
        self.assertIn("--kv-unified", args)
        self.assertEqual(args[args.index("--cache-ram") + 1], "auto")
        self.assertEqual(args[args.index("--ctx-checkpoints") + 1], "12")
        self.assertIn("--no-context-shift", args)
        desc = cfg.describe()
        self.assertIn("fit on (2048 MiB)", desc)
        self.assertIn("cache auto", desc)
        self.assertIn("draft 2, p-min 0.7", desc)
        self.assertIn("ub 1024", desc)


class ThreadHeuristicTests(unittest.TestCase):
    def test_hybrid_cpu(self) -> None:
        self.assertEqual(thread_heuristic(make_system(14, 20)), (10, 16))

    def test_small_cpu(self) -> None:
        self.assertEqual(thread_heuristic(make_system(4, 8)), (4, 8))
        self.assertEqual(thread_heuristic(make_system(2, 4)), (2, 4))

    def test_six_core_cpu(self) -> None:
        # i5-12400 (6 P-cores / 12 threads) should use all 6 physical cores, not 4.
        self.assertEqual(thread_heuristic(make_system(6, 12)), (6, 10))

    def test_desktop_cpu(self) -> None:
        self.assertEqual(thread_heuristic(make_system(8, 16)), (6, 12))


if __name__ == "__main__":
    unittest.main()
