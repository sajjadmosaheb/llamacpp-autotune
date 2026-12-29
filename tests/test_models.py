"""Tests for model discovery, shard grouping and the metadata cache."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from llamacpp_autotune.models import scan_models
from tests.gguf_writer import moe_metadata, moe_tensors, write_gguf


class ModelScanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="autotune-models-"))

    def test_single_model(self) -> None:
        write_gguf(self.tmp / "Tiny-Q4_K_M.gguf", moe_metadata(), moe_tensors())
        scan = scan_models([self.tmp], use_cache=False)
        self.assertEqual(len(scan.models), 1)
        model = scan.models[0]
        self.assertEqual(model.name, "Tiny MoE")
        self.assertEqual(model.quant, "Q4_K_M")
        self.assertTrue(model.is_moe)
        self.assertFalse(model.is_split)
        self.assertEqual(model.block_count, 4)
        self.assertEqual(model.alias, "tiny-moe-q4-k-m")
        self.assertGreater(model.size_bytes, 0)

    def test_shards_are_grouped_and_params_summed(self) -> None:
        write_gguf(
            self.tmp / "Split-00001-of-00002.gguf",
            moe_metadata("Split Model"),
            [("blk.0.attn_q.weight", (64, 64), 1)],
        )
        write_gguf(
            self.tmp / "Split-00002-of-00002.gguf",
            moe_metadata("Split Model"),
            [("blk.1.attn_q.weight", (64, 64), 1)],
        )
        scan = scan_models([self.tmp], use_cache=False)
        self.assertEqual(len(scan.models), 1)
        model = scan.models[0]
        self.assertTrue(model.is_split)
        self.assertEqual(len(model.shards), 2)
        self.assertEqual(model.param_count, 2 * 64 * 64)
        expected_size = sum(shard.stat().st_size for shard in model.shards)
        self.assertEqual(model.size_bytes, expected_size)

    def test_mmproj_is_attached_and_not_listed_as_model(self) -> None:
        write_gguf(self.tmp / "Main-Q4_K_M.gguf", moe_metadata("Main Model"), moe_tensors())
        write_gguf(
            self.tmp / "mmproj-Main-f16.gguf",
            [("general.architecture", "str", "clip"), ("general.name", "str", "Projector")],
            [],
        )
        scan = scan_models([self.tmp], use_cache=False)
        self.assertEqual(len(scan.models), 1)
        model = scan.models[0]
        self.assertIsNotNone(model.mmproj)
        self.assertIn("mmproj", model.mmproj.name.lower())

    def test_metadata_cache_round_trip(self) -> None:
        write_gguf(
            self.tmp / "Cached-Q4_K_M.gguf",
            moe_metadata("Cached Model"),
            moe_tensors() + [("per_layer_token_embd.weight", (64, 64), 1)],
        )
        cache_root = self.tmp / "cache"
        with mock.patch("llamacpp_autotune.models.cache_dir", return_value=cache_root):
            first = scan_models([self.tmp], use_cache=True)
            self.assertEqual(len(first.models), 1)
            self.assertEqual(first.parsed, 1)
            self.assertEqual(first.from_cache, 0)
            self.assertTrue(first.models[0].has_ple)
            second = scan_models([self.tmp], use_cache=True)
            self.assertEqual(len(second.models), 1)
            self.assertEqual(second.parsed, 0)
            self.assertEqual(second.from_cache, 1)
            self.assertEqual(second.models[0].param_count, first.models[0].param_count)
            self.assertTrue(second.models[0].has_ple)

    def test_ple_tensor_in_later_shard_is_detected(self) -> None:
        write_gguf(
            self.tmp / "Split-00001-of-00002.gguf",
            moe_metadata("Split PLE"),
            [("blk.0.attn_q.weight", (64, 64), 1)],
        )
        write_gguf(
            self.tmp / "Split-00002-of-00002.gguf",
            moe_metadata("Split PLE"),
            [("per_layer_token_embd.weight", (64, 64), 1)],
        )
        scan = scan_models([self.tmp], use_cache=False)
        self.assertEqual(len(scan.models), 1)
        self.assertTrue(scan.models[0].has_ple)

    def test_skips_unreadable_gguf(self) -> None:
        (self.tmp / "broken.gguf").write_bytes(b"not really gguf")
        write_gguf(self.tmp / "Good-Q4_K_M.gguf", moe_metadata("Good Model"), moe_tensors())
        scan = scan_models([self.tmp], use_cache=False)
        self.assertEqual(len(scan.models), 1)
        self.assertEqual(len(scan.skipped), 1)

    def test_missing_directory_is_ignored(self) -> None:
        scan = scan_models([self.tmp / "missing"], use_cache=False)
        self.assertEqual(scan.models, [])

    def test_attaches_separate_mtp_sidecar_and_hides_it_from_list(self) -> None:
        folder = self.tmp / "NemoChonk-Nano"
        folder.mkdir()
        base = write_gguf(
            folder / "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf",
            moe_metadata("NemoChonk Nano"),
            moe_tensors(),
        )
        mtp = write_gguf(
            folder / "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
            moe_metadata("NemoChonk MTP"),
            moe_tensors(),
        )
        mmproj = folder / "mmproj-F16.gguf"
        mmproj.write_bytes(b"placeholder")

        scan = scan_models([self.tmp], use_cache=False)
        self.assertEqual(len(scan.models), 1)
        model = scan.models[0]
        self.assertEqual(model.path, base)
        self.assertEqual(model.mtp_model, mtp)
        self.assertEqual(model.mmproj, mmproj)
        self.assertTrue(model.has_mtp)

    def test_word_containing_mtp_is_not_treated_as_sidecar(self) -> None:
        write_gguf(
            self.tmp / "Attempt-7B-Q4_K_M.gguf",
            moe_metadata("Attempt 7B"),
            moe_tensors(),
        )
        scan = scan_models([self.tmp], use_cache=False)
        self.assertEqual(len(scan.models), 1)
        self.assertIsNone(scan.models[0].mtp_model)


if __name__ == "__main__":
    unittest.main()
