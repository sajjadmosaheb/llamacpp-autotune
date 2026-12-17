"""Tests for the dependency-free GGUF metadata reader."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from llamacpp_autotune.gguf import GGUFError, parse_efforts, quant_from_name, read_gguf
from tests.gguf_writer import moe_metadata, moe_tensors, write_gguf


class GGUFReaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="autotune-gguf-"))

    def test_reads_metadata_and_tensors(self) -> None:
        path = write_gguf(
            self.tmp / "Tiny-Q4_K_M.gguf",
            moe_metadata(),
            moe_tensors("blk.0") + [("blk.4.nextn.eh_proj.weight", (64, 64), 1)],
        )
        info = read_gguf(path)
        self.assertEqual(info.arch, "llama")
        self.assertEqual(info.name, "Tiny MoE")
        self.assertEqual(info.block_count, 4)
        self.assertEqual(info.expert_count, 8)
        self.assertEqual(info.expert_used, 2)
        self.assertEqual(info.context_length, 8192)
        self.assertEqual(info.quant, "Q4_K_M")
        self.assertTrue(info.has_mtp)
        self.assertEqual(info.nextn_layers, 0)  # detected from tensor names
        self.assertEqual(info.efforts, ["xhigh", "high", "low", "off"])
        self.assertEqual(info.param_count, 3 * 64 * 64)
        self.assertEqual(info.size_bytes, path.stat().st_size)

    def test_kv_cache_estimate(self) -> None:
        path = write_gguf(self.tmp / "Tiny-Q8_0.gguf", moe_metadata(), moe_tensors())
        info = read_gguf(path)
        # 4 layers * 2 kv heads * (32 + 32) * 2 bytes = 1024 bytes/token (f16)
        self.assertEqual(info.kv_bytes_per_token_f16, 1024)
        self.assertEqual(info.kv_bytes_for(1024, "f16"), 1024 * 1024)
        self.assertLess(info.kv_bytes_for(1024, "q8_0"), info.kv_bytes_for(1024, "f16"))

    def test_rejects_non_gguf(self) -> None:
        path = self.tmp / "not-a-model.gguf"
        path.write_bytes(b"NOTGGUF" + b"\0" * 32)
        with self.assertRaises(GGUFError):
            read_gguf(path)

    def test_quant_from_filename(self) -> None:
        self.assertEqual(quant_from_name("Qwen4-35B-A3B-Q4_K_M.gguf"), "Q4_K_M")
        self.assertEqual(quant_from_name("model-IQ2_XXS.gguf"), "IQ2_XXS")
        self.assertEqual(quant_from_name("model-f16.gguf"), "F16")
        self.assertEqual(quant_from_name("plain.gguf"), "")

    def test_parse_efforts_from_template(self) -> None:
        template = (
            "{% if reasoning_effort == 'max' %}raise_exception('Unexpected reasoning effort')"
            "{% endif %} Supported efforts are xhigh, high, low, off."
        )
        self.assertEqual(parse_efforts(template), ["xhigh", "high", "low", "off"])

    def test_parse_efforts_fallback(self) -> None:
        template = "reasoning effort not in ('low', 'medium', 'high')"
        self.assertEqual(parse_efforts(template), ["low", "medium", "high"])

    def test_parse_efforts_empty(self) -> None:
        self.assertEqual(parse_efforts(""), [])


if __name__ == "__main__":
    unittest.main()
