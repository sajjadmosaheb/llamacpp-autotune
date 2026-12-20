"""Tests for persistent user config (remembered model folders)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from llamacpp_autotune import config


class UserConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="autotune-cfg-"))

    def test_remember_and_load_round_trip(self) -> None:
        models_dir = self.tmp / "AI" / "Models"
        models_dir.mkdir(parents=True)
        cache_root = self.tmp / "cache"

        with mock.patch("llamacpp_autotune.config.cache_dir", return_value=cache_root):
            self.assertEqual(config.saved_model_dirs(), [])
            self.assertTrue(config.remember_model_dir(models_dir))
            # Remembering the same directory again is a no-op.
            self.assertFalse(config.remember_model_dir(models_dir))
            self.assertEqual(config.saved_model_dirs(), [models_dir.resolve()])

    def test_remember_accepts_file_and_ignores_missing(self) -> None:
        models_dir = self.tmp / "Models"
        models_dir.mkdir()
        gguf = models_dir / "demo.gguf"
        gguf.write_bytes(b"GGUF")
        cache_root = self.tmp / "cache"

        with mock.patch("llamacpp_autotune.config.cache_dir", return_value=cache_root):
            self.assertFalse(config.remember_model_dir(self.tmp / "does-not-exist"))
            self.assertTrue(config.remember_model_dir(gguf))
            self.assertEqual(config.saved_model_dirs(), [models_dir.resolve()])

    def test_corrupt_config_is_ignored(self) -> None:
        cache_root = self.tmp / "cache"
        cache_root.mkdir()
        (cache_root / "config.json").write_text("{not valid json", encoding="utf-8")

        with mock.patch("llamacpp_autotune.config.cache_dir", return_value=cache_root):
            self.assertEqual(config.saved_model_dirs(), [])


if __name__ == "__main__":
    unittest.main()
