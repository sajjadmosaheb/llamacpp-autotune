"""Tests for benchmark classification and sample selection."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from llamacpp_autotune.args import RunConfig, ServerFlags
from llamacpp_autotune.bench import (
    PLE_OVERRIDE,
    BenchContext,
    BenchOptions,
    BenchSample,
    _best_sample,
    _is_usable,
    _ple_candidate,
    _spec_candidates,
    _summarize_final_validation,
    classify_failure,
    moe_cache_budget,
    run_benchmark,
)
from llamacpp_autotune.discover import Backend
from llamacpp_autotune.models import Model
from llamacpp_autotune.sysinfo import GPUInfo, SystemInfo


class SilentUI:
    def status(self, *args, **kwargs):
        pass

    def ok(self, *args, **kwargs):
        pass

    def info(self, *args, **kwargs):
        pass

    def warn(self, *args, **kwargs):
        pass


def sample(ok: bool, tok_s: float | None, kind: str = "", free: int | None = None) -> BenchSample:
    return BenchSample(ok=ok, config=RunConfig(), tok_s=tok_s, error_kind=kind, vram_free_mib=free)


def model(mtp: bool = True, moe: bool = True, ple: bool = False) -> Model:
    return Model(
        path=None,  # type: ignore[arg-type]
        shards=[],
        size_bytes=30 * 1024 ** 3,
        name="Test",
        arch="test",
        quant="Q4_K_M",
        block_count=41,
        expert_count=256 if moe else None,
        expert_used=8 if moe else None,
        context_length=32768,
        param_count=1000,
        has_mtp=mtp,
        efforts=[],
        kv_bytes_per_token_f16=None,
        has_ple=ple,
    )


class ClassifyFailureTests(unittest.TestCase):
    def test_oom_messages(self) -> None:
        self.assertEqual(classify_failure(1, "ggml_backend_cuda_buffer_type_alloc_buffer: CUDA error: out of memory"), "oom")
        self.assertEqual(classify_failure(1, "failed to allocate buffer for model"), "oom")
        self.assertEqual(classify_failure(1, "cudaMalloc failed"), "oom")

    def test_dll_codes(self) -> None:
        self.assertEqual(classify_failure(-1073741515, ""), "dll")
        self.assertEqual(classify_failure(3221225781, ""), "dll")
        self.assertEqual(classify_failure(1, "error while loading shared libraries: libcudart"), "dll")

    def test_timeout_and_crash(self) -> None:
        self.assertEqual(classify_failure(0, "", timed_out=True), "timeout")
        self.assertEqual(classify_failure(1, "segmentation fault"), "crash")


class BestSampleTests(unittest.TestCase):
    def test_picks_fastest_successful(self) -> None:
        samples = [
            sample(True, 50.0),
            sample(False, 99.0, "oom"),
            sample(True, None),
            sample(True, 61.5),
        ]
        best = _best_sample(samples)
        self.assertIsNotNone(best)
        self.assertEqual(best.tok_s, 61.5)

    def test_returns_none_without_usable_samples(self) -> None:
        self.assertIsNone(_best_sample([sample(False, None, "oom"), sample(True, None)]))

    def test_server_flags_can_be_empty(self) -> None:
        flags = ServerFlags()
        self.assertFalse(flags.n_cpu_moe)
        self.assertFalse(flags.spec_type)


class MoeCacheBudgetTests(unittest.TestCase):
    def test_budget_reserves_headroom_and_runtime(self) -> None:
        # Qwen4-35B-A3B on a 16 GiB card: sanity load left 12541 MiB free.
        self.assertEqual(moe_cache_budget(12541, 512, 34000.0), 11264)

    def test_budget_rounds_down_and_respects_model_size(self) -> None:
        self.assertEqual(moe_cache_budget(3000, 512), 1792)
        self.assertEqual(moe_cache_budget(12541, 512, 5000.0), 4864)
        self.assertEqual(moe_cache_budget(12541, 4096), 7680)
        # 8 GiB cards with ~1.9 GiB free after all-CPU load can now test a 512 MiB cache.
        self.assertEqual(moe_cache_budget(1900, 512), 512)

    def test_budget_rejected_when_too_small_or_unknown(self) -> None:
        self.assertIsNone(moe_cache_budget(None, 512))
        self.assertIsNone(moe_cache_budget(1500, 512))
        self.assertIsNone(moe_cache_budget(1200, 512))


class UsableSampleTests(unittest.TestCase):
    def test_requires_speed_and_headroom(self) -> None:
        self.assertTrue(_is_usable(sample(True, 60.0, free=800), 512))
        self.assertFalse(_is_usable(sample(True, 60.0, free=400), 512))
        self.assertTrue(_is_usable(sample(True, 60.0, free=None), 512))

    def test_requires_success(self) -> None:
        self.assertFalse(_is_usable(sample(False, 90.0, "oom", free=4000), 512))
        self.assertFalse(_is_usable(sample(True, None, free=4000), 512))


class SpecCandidateTests(unittest.TestCase):
    MODERN = ServerFlags.parse("--spec-type TYPE --spec-draft-n-max N")
    LEGACY = ServerFlags.parse("--spec-type TYPE")

    def test_mtp_modern_sweeps_draft_limits(self) -> None:
        self.assertEqual(
            _spec_candidates(model(True), self.MODERN, quick=False),
            [
                ("none", None),
                ("draft-mtp", 1),
                ("draft-mtp", 2),
                ("draft-mtp", 3),
                ("ngram-mod", None),
                ("draft-mtp,ngram-mod", 1),
            ],
        )

    def test_mtp_quick_sweep_is_small(self) -> None:
        self.assertEqual(
            _spec_candidates(model(True), self.MODERN, quick=True),
            [("none", None), ("draft-mtp", 1)],
        )

    def test_legacy_backend_omits_draft_limit(self) -> None:
        self.assertEqual(
            _spec_candidates(model(True), self.LEGACY, quick=False),
            [("none", None), ("draft-mtp", None), ("ngram-mod", None), ("draft-mtp,ngram-mod", None)],
        )

    def test_non_mtp_and_no_spec_support(self) -> None:
        self.assertEqual(
            _spec_candidates(model(False), self.MODERN, quick=False),
            [("none", None), ("ngram-mod", None)],
        )
        self.assertEqual(
            _spec_candidates(model(False), self.MODERN, quick=True),
            [("none", None), ("ngram-mod", None)],
        )
        self.assertEqual(
            _spec_candidates(model(True), ServerFlags(), quick=False),
            [("none", None)],
        )


def test_system() -> SystemInfo:
    return SystemInfo(
        os_name="Test",
        os_version="1",
        arch="x86_64",
        cpu="Test CPU",
        physical_cores=14,
        logical_cores=20,
        ram_bytes=64 * 1024 ** 3,
        gpus=[GPUInfo(0, "Test GPU", 16384, 16000)],
    )


def backend(flags: ServerFlags) -> Backend:
    return Backend(
        server=Path("llama-server"),
        name="test",
        kind="cuda13",
        version=(2, 86, 1),
        flags=flags,
    )


class PleCandidateTests(unittest.TestCase):
    OVERRIDE = ServerFlags.parse("--override-tensor PATTERN")
    LAZY = ServerFlags.parse("--override-tensor PATTERN -lzm, --lazy-mode MODE")

    def test_only_models_with_ple_tensors_are_offered(self) -> None:
        self.assertIsNone(_ple_candidate(model(True, ple=False), self.LAZY))
        self.assertIsNone(_ple_candidate(model(True, ple=True), ServerFlags()))
        self.assertEqual(_ple_candidate(model(True, ple=True), self.OVERRIDE), (PLE_OVERRIDE, None))
        self.assertEqual(
            _ple_candidate(model(True, ple=True), self.LAZY),
            ("per_layer_token_embd=CPU", "on"),
        )


class RunBenchmarkSweepTests(unittest.TestCase):
    MODERN = ServerFlags.parse("--n-cpu-moe N --spec-type TYPE --moe-cache-mib N --spec-draft-n-max N")
    LEGACY = ServerFlags.parse("--n-cpu-moe N --spec-type TYPE --spec-draft-n-max N")
    PLE_FLAGS = ServerFlags.parse(
        "--n-cpu-moe N --spec-type TYPE --spec-draft-n-max N --override-tensor PATTERN -lzm, --lazy-mode MODE"
    )

    def options(self) -> BenchOptions:
        return BenchOptions(log_dir=Path(tempfile.mkdtemp(prefix="autotune-bench-")))

    def test_cache_profile_is_sized_by_vram_and_retried_when_tight(self) -> None:
        labels = []

        def fake_run_once(ctx, cfg, do_bench=True):
            labels.append(cfg.label)
            result = BenchSample(ok=True, config=cfg)
            label = cfg.label or ""
            if label == "sanity":
                result.vram_free_mib = 12500
            elif label.startswith("probe-n"):
                n = int(label[len("probe-n"):])
                free = 500 + (n - 14) * 400
                if free < ctx.opts.headroom_mib + 256:
                    result.ok = False
                    result.error_kind = "oom"
                else:
                    result.vram_free_mib = free
            elif cfg.moe_cache_mib is not None:
                if cfg.spec_type == "none":
                    result.tok_s = 70.0
                    result.vram_free_mib = 700
                elif cfg.spec_type == "draft-mtp" and cfg.spec_draft_n_max == 1:
                    if cfg.moe_cache_mib > 11008:
                        result.tok_s = 92.0
                        result.vram_free_mib = 400  # faster, but below headroom
                    else:
                        result.tok_s = 82.0
                        result.vram_free_mib = 660
                elif cfg.spec_type == "ngram-mod":
                    result.tok_s = 85.0
                    result.vram_free_mib = 900
                else:
                    result.tok_s = 60.0
                    result.vram_free_mib = 800
            elif cfg.spec_type == "draft-mtp" and cfg.spec_draft_n_max == 1:
                result.tok_s = 70.0
                result.vram_free_mib = 1000
            else:
                n = cfg.n_cpu_moe or 0
                result.tok_s = 65.0 - (n - 15)
                result.vram_free_mib = 900 + (n - 15) * 200
            ctx.attempts.append(result)
            return result

        with mock.patch.object(BenchContext, "run_once", new=fake_run_once):
            report = run_benchmark(
                model(True),
                backend(self.MODERN),
                test_system(),
                self.options(),
                SilentUI(),
                port=8091,
            )

        self.assertEqual(report.best.n_cpu_moe, 41)
        self.assertEqual(report.best.moe_cache_mib, 11008)
        self.assertEqual(report.best.spec_type, "ngram-mod")
        self.assertIsNone(report.best.spec_draft_n_max)
        self.assertEqual(report.best_sample.tok_s, 85.0)
        # The 11264 MiB cache budget was tried first, then reduced by 256 MiB
        # when the draft head left less than the requested headroom.
        self.assertIn("cache-11264mib", labels)
        self.assertIn("spec-draft-mtp-d1", labels)
        self.assertIn("spec-draft-mtp-d1-room", labels)
        tight = [s for s in report.attempts if s.config.label == "spec-draft-mtp-d1"][0]
        self.assertTrue(tight.ok)
        self.assertEqual(tight.vram_free_mib, 400)
        retried = [s for s in report.attempts if s.config.label == "spec-draft-mtp-d1-room"][0]
        self.assertEqual(retried.config.moe_cache_mib, 11008)

    def test_backend_without_cache_flag_never_uses_moe_cache(self) -> None:
        seen = []

        def fake_run_once(ctx, cfg, do_bench=True):
            seen.append(cfg)
            result = BenchSample(ok=True, config=cfg)
            label = cfg.label or ""
            if label == "sanity":
                result.vram_free_mib = 12500
            elif label.startswith("probe-n"):
                n = int(label[len("probe-n"):])
                free = 500 + (n - 14) * 400
                if free < ctx.opts.headroom_mib + 256:
                    result.ok = False
                    result.error_kind = "oom"
                else:
                    result.vram_free_mib = free
            elif cfg.spec_type == "draft-mtp" and cfg.spec_draft_n_max == 1:
                result.tok_s = 70.0
                result.vram_free_mib = 1000
            else:
                n = cfg.n_cpu_moe or 0
                result.tok_s = 65.0 - (n - 15)
                result.vram_free_mib = 900 + (n - 15) * 200
            ctx.attempts.append(result)
            return result

        with mock.patch.object(BenchContext, "run_once", new=fake_run_once):
            report = run_benchmark(
                model(True),
                backend(self.LEGACY),
                test_system(),
                self.options(),
                SilentUI(),
                port=8091,
            )

        self.assertTrue(all(cfg.moe_cache_mib is None for cfg in seen))
        self.assertEqual(report.best.n_cpu_moe, 15)
        self.assertEqual(report.best.spec_type, "draft-mtp")
        self.assertEqual(report.best.spec_draft_n_max, 1)
        self.assertEqual(report.best_sample.tok_s, 70.0)

    def _ple_run(self, ple: bool):
        seen = []

        def fake_run_once(ctx, cfg, do_bench=True):
            seen.append(cfg)
            result = BenchSample(ok=True, config=cfg)
            label = cfg.label or ""
            if label == "sanity":
                result.vram_free_mib = 12500
            elif label.startswith("probe-n"):
                n = int(label[len("probe-n"):])
                free = 500 + (n - 14) * 400
                if free < ctx.opts.headroom_mib + 256:
                    result.ok = False
                    result.error_kind = "oom"
                else:
                    result.vram_free_mib = free
            elif cfg.spec_type == "draft-mtp" and cfg.spec_draft_n_max == 1:
                result.tok_s = 72.0
                result.vram_free_mib = 1000
            elif cfg.override_tensor == PLE_OVERRIDE and cfg.lazy_mode == "on":
                result.tok_s = 80.0 if cfg.spec_type == "none" else 74.0
                result.vram_free_mib = 1100
            else:
                n = cfg.n_cpu_moe or 0
                result.tok_s = 65.0 - (n - 15)
                result.vram_free_mib = 900 + (n - 15) * 200
            ctx.attempts.append(result)
            return result

        with mock.patch.object(BenchContext, "run_once", new=fake_run_once):
            report = run_benchmark(
                model(True, ple=ple),
                backend(self.PLE_FLAGS),
                test_system(),
                self.options(),
                SilentUI(),
                port=8091,
            )
        return report, seen

    def test_ple_model_offloads_large_embeddings_when_faster(self) -> None:
        report, seen = self._ple_run(ple=True)
        labels = [cfg.label for cfg in seen]
        self.assertIn("ple-cpu", labels)
        self.assertEqual(report.best.override_tensor, "per_layer_token_embd=CPU")
        self.assertEqual(report.best.lazy_mode, "on")
        self.assertEqual(report.best.spec_type, "none")
        self.assertEqual(report.best_sample.tok_s, 80.0)
        # PLE is decided before the speculative sweep, which builds on top of it.
        self.assertLess(labels.index("ple-cpu"), labels.index("spec-draft-mtp-d1"))
        spec_run = next(cfg for cfg in seen if cfg.label == "spec-draft-mtp-d1")
        self.assertEqual(spec_run.override_tensor, PLE_OVERRIDE)

    def test_ple_offload_is_skipped_without_ple_tensors(self) -> None:
        report, seen = self._ple_run(ple=False)
        self.assertFalse(any(cfg.label == "ple-cpu" for cfg in seen))
        self.assertIsNone(report.best.override_tensor)
        self.assertIsNone(report.best.lazy_mode)

    def test_unsloth_style_fit_auto_cache_cpu_share_and_ple_resize(self) -> None:
        flags = ServerFlags.parse(
            "--n-cpu-moe N --spec-type TYPE --spec-draft-n-max N --spec-draft-p-min P "
            "--moe-cache-mib N|auto --moe-cache-cpu-share F --moe-cache-fit "
            "--fit [on|off] --fit-target MiB -ub, --ubatch-size N "
            "--override-tensor PATTERN -lzm, --lazy-mode MODE -lm, --load-mode MODE"
        )
        seen = []

        def fake_run_once(ctx, cfg, do_bench=True):
            seen.append(cfg)
            result = BenchSample(ok=True, config=cfg)
            label = cfg.label or ""
            if label == "sanity":
                result.vram_free_mib = 5000
            elif label.startswith("probe-n"):
                n = int(label[len("probe-n"):])
                free = 500 + (n - 20) * 400
                if free < ctx.opts.headroom_mib + 256:
                    result.ok = False
                    result.error_kind = "oom"
                else:
                    result.vram_free_mib = free
            elif label == "cache-3840mib":
                result.tok_s = 70.0
                result.vram_free_mib = 1200
            elif label == "cache-auto":
                result.tok_s = 69.0
                result.vram_free_mib = 1000
            elif label == "moe-cache-fit":
                result.tok_s = 68.0
                result.vram_free_mib = 1000
            elif label == "cpu-share-0.2":
                result.tok_s = 74.0
                result.vram_free_mib = 1200
            elif label == "auto-fit":
                result.tok_s = 72.0
                result.vram_free_mib = 1200
            elif label == "ple-cpu":
                result.tok_s = 78.0
                result.vram_free_mib = 3000  # PLE offload freed extra VRAM!
            elif label.startswith("ple-cache-"):
                result.tok_s = 82.0
                result.vram_free_mib = 1200
            elif cfg.spec_type == "draft-mtp" and cfg.spec_draft_n_max == 2:
                result.tok_s = 94.0
                result.vram_free_mib = 1000
            else:
                result.tok_s = 60.0
                result.vram_free_mib = 1200
            ctx.attempts.append(result)
            return result

        with mock.patch.object(BenchContext, "run_once", new=fake_run_once):
            report = run_benchmark(
                model(True, ple=True),
                backend(flags),
                test_system(),
                self.options(),
                SilentUI(),
                port=8091,
            )

        labels = [cfg.label for cfg in seen]
        # Manual probes must explicitly disable --fit.
        sanity_cfg = next(cfg for cfg in seen if cfg.label == "sanity")
        self.assertEqual(sanity_cfg.fit, "off")
        self.assertIn("cache-auto", labels)
        self.assertIn("moe-cache-fit", labels)
        self.assertIn("cpu-share-0.2", labels)
        self.assertIn("auto-fit", labels)
        self.assertIn("ple-cpu", labels)
        # PLE offload freed 3000 MiB on top of 3840 MiB cache -> resized cache probed!
        self.assertTrue(any((l or "").startswith("ple-cache-") for l in labels))
        ple_cfg = next(cfg for cfg in seen if cfg.label == "ple-cpu")
        self.assertEqual(ple_cfg.load_mode, "mmap")
        self.assertEqual(report.best.override_tensor, PLE_OVERRIDE)
        self.assertEqual(report.best.load_mode, "mmap")
        self.assertEqual(report.best.moe_cache_cpu_share, 0.2)
        self.assertEqual(report.best.spec_type, "draft-mtp")
        self.assertEqual(report.best.spec_draft_n_max, 2)
        self.assertEqual(report.best_sample.tok_s, 94.0)


class FinalValidationTests(unittest.TestCase):
    def test_odd_runs_pick_exact_median_and_report_stdev(self) -> None:
        s1 = sample(True, 21.2, free=1000)
        s2 = sample(True, 28.7, free=1000)
        s3 = sample(True, 24.8, free=1000)
        fallback = sample(True, 25.0, free=1000)

        rep, validated, med, stdev, runs = _summarize_final_validation([s1, s2, s3], fallback, 512)

        self.assertTrue(validated)
        self.assertIs(rep, s3)
        self.assertEqual(med, 24.8)
        self.assertIsNotNone(stdev)
        self.assertGreater(stdev, 0.0)
        self.assertEqual(runs, 3)

    def test_even_runs_compute_true_median_and_break_ties_conservatively(self) -> None:
        low = sample(True, 21.2, free=1000)
        high = sample(True, 28.7, free=1000)
        fallback = sample(True, 25.0, free=1000)

        rep, validated, med, stdev, runs = _summarize_final_validation([low, high], fallback, 512)

        self.assertTrue(validated)
        # True median of [21.2, 28.7] is 24.95; tie breaks toward conservative lower sample.
        self.assertEqual(med, 24.95)
        self.assertIs(rep, low)
        self.assertAlmostEqual(stdev, 5.3, places=1)
        self.assertEqual(runs, 2)

    def test_all_failed_validation_falls_back_and_marks_unvalidated(self) -> None:
        oom = sample(False, None, kind="oom", free=0)
        tight = sample(True, 80.0, free=200)
        fallback = sample(True, 75.0, free=900)

        rep, validated, med, stdev, runs = _summarize_final_validation([oom, tight], fallback, 512)

        self.assertFalse(validated)
        self.assertIs(rep, fallback)
        self.assertIsNone(med)
        self.assertIsNone(stdev)
        self.assertEqual(runs, 0)

    def test_standard_mode_runs_three_final_validations_and_serializes_stats(self) -> None:
        labels = []
        final_speeds = iter([78.0, 81.0, 79.5])

        def fake_run_once(ctx, cfg, do_bench=True):
            labels.append(cfg.label)
            result = BenchSample(ok=True, config=cfg)
            label = cfg.label or ""
            if label == "sanity":
                result.vram_free_mib = 12500
            elif label.startswith("probe-n"):
                n = int(label[len("probe-n"):])
                free = 500 + (n - 14) * 400
                if free < ctx.opts.headroom_mib + 256:
                    result.ok = False
                    result.error_kind = "oom"
                else:
                    result.vram_free_mib = free
            elif label.startswith("final"):
                result.tok_s = next(final_speeds)
                result.vram_free_mib = 1100
            else:
                result.tok_s = 70.0
                result.vram_free_mib = 1000
            ctx.attempts.append(result)
            return result

        opts = BenchOptions(log_dir=Path(tempfile.mkdtemp(prefix="autotune-val-")))
        with mock.patch.object(BenchContext, "run_once", new=fake_run_once):
            report = run_benchmark(
                model(True),
                backend(RunBenchmarkSweepTests.LEGACY),
                test_system(),
                opts,
                SilentUI(),
                port=8091,
            )

        self.assertEqual([l for l in labels if (l or "").startswith("final")], ["final", "final-2", "final-3"])
        self.assertTrue(report.final_validated)
        self.assertEqual(report.final_runs, 3)
        self.assertEqual(report.final_median_tok_s, 79.5)
        self.assertAlmostEqual(report.final_stdev_tok_s, 1.5, places=2)
        payload = report.to_dict()
        self.assertEqual(
            payload["validation"],
            {"passed": True, "runs": 3, "median_tok_s": 79.5, "stdev_tok_s": 1.5},
        )


if __name__ == "__main__":
    unittest.main()
