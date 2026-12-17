"""Tests for benchmark classification and sample selection."""

from __future__ import annotations

import unittest

from llamacpp_autotune.args import RunConfig, ServerFlags
from llamacpp_autotune.bench import BenchSample, _best_sample, classify_failure


def sample(ok: bool, tok_s: float | None, kind: str = "") -> BenchSample:
    return BenchSample(ok=ok, config=RunConfig(), tok_s=tok_s, error_kind=kind)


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


if __name__ == "__main__":
    unittest.main()
