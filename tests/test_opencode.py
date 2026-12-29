"""Tests for the JSONC-aware OpenCode integration."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from llamacpp_autotune.opencode import (
    PROVIDER_PACKAGE,
    add_model,
    find_config,
    load_config,
    merge_model,
    save_config,
    strip_jsonc,
)
from llamacpp_autotune.util import AutotuneError


class JsoncTests(unittest.TestCase):
    def test_strip_comments_and_trailing_commas(self) -> None:
        text = """{
  // line comment
  "url": "http://127.0.0.1:8080/v1",
  /* block comment */
  "list": [1, 2,],
  "text": "a // b, /* c */",
}
"""
        data = json.loads(strip_jsonc(text))
        self.assertEqual(data["url"], "http://127.0.0.1:8080/v1")
        self.assertEqual(data["list"], [1, 2])
        self.assertEqual(data["text"], "a // b, /* c */")

    def test_load_config_rejects_invalid(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="autotune-jsonc-"))
        path = tmp / "opencode.jsonc"
        path.write_text("{ nope", encoding="utf-8")
        with self.assertRaises(AutotuneError):
            load_config(path)


class MergeModelTests(unittest.TestCase):
    def test_creates_provider_and_reasoning_variants(self) -> None:
        config, note = merge_model(
            {},
            provider_id="local",
            port=8080,
            model_id="qwen4-35b-a3b",
            display_name="Qwen4 35B A3B Q4_K_M",
            ctx=32768,
            output=16384,
            efforts=["xhigh", "high", "low", "off"],
        )
        self.assertIsNone(note)
        self.assertEqual(config["$schema"], "https://opencode.ai/config.json")
        provider = config["providers"]["local"]
        self.assertEqual(provider["package"], PROVIDER_PACKAGE)
        self.assertEqual(provider["settings"]["baseURL"], "http://127.0.0.1:8080/v1")
        model = provider["models"]["qwen4-35b-a3b"]
        self.assertEqual(model["limit"], {"context": 32768, "output": 16384})
        self.assertTrue(model["capabilities"]["tools"])
        reasoning = model["capabilities"]["reasoning"]
        self.assertTrue(reasoning["supported"])
        self.assertTrue(reasoning["toggle"])
        self.assertEqual(reasoning["effort"], ["xhigh", "high", "low"])

    def test_merges_existing_provider(self) -> None:
        config = {
            "providers": {
                "local": {
                    "name": "My server",
                    "package": PROVIDER_PACKAGE,
                    "settings": {"baseURL": "http://127.0.0.1:8080/v1", "apiKey": "local"},
                    "models": {"other": {"name": "Other"}},
                }
            }
        }
        merged, note = merge_model(
            config,
            provider_id="local",
            port=8080,
            model_id="qwen4-35b-a3b",
            display_name="Qwen4",
            ctx=32768,
            output=16384,
            efforts=["high"],
        )
        self.assertIsNone(note)
        provider = merged["providers"]["local"]
        self.assertEqual(provider["name"], "My server")
        self.assertIn("other", provider["models"])
        self.assertIn("qwen4-35b-a3b", provider["models"])
        self.assertNotIn("toggle", provider["models"]["qwen4-35b-a3b"]["capabilities"]["reasoning"])

    def test_base_url_mismatch_note(self) -> None:
        config = {
            "providers": {
                "local": {
                    "settings": {"baseURL": "http://127.0.0.1:9999/v1"},
                    "models": {},
                }
            }
        }
        merged, note = merge_model(
            config,
            provider_id="local",
            port=8080,
            model_id="qwen",
            display_name="Qwen",
            ctx=8192,
            output=4096,
        )
        self.assertIsNotNone(note)
        self.assertIn("9999", note)
        self.assertEqual(merged["providers"]["local"]["settings"]["baseURL"], "http://127.0.0.1:9999/v1")

    def test_preserves_existing_limit_and_extra_fields(self) -> None:
        config = {
            "providers": {
                "local": {
                    "settings": {"baseURL": "http://127.0.0.1:8080/v1", "headers": {"X-Test": "1"}},
                    "models": {
                        "qwen": {
                            "name": "Old name",
                            "limit": {"context": 8192, "input": 8192, "output": 2048},
                            "options": {"temperature": 0.1},
                        }
                    },
                }
            }
        }
        merged, _ = merge_model(
            config,
            provider_id="local",
            port=8080,
            model_id="qwen",
            display_name="Qwen",
            ctx=32768,
            output=16384,
            efforts=["xhigh", "high", "low", "off"],
        )
        provider = merged["providers"]["local"]
        self.assertEqual(provider["settings"]["headers"], {"X-Test": "1"})
        entry = provider["models"]["qwen"]
        self.assertEqual(entry["limit"], {"context": 32768, "input": 8192, "output": 16384})
        self.assertEqual(entry["options"], {"temperature": 0.1})
        self.assertEqual(entry["capabilities"]["reasoning"]["effort"], ["xhigh", "high", "low"])

    def test_rejects_v1_config(self) -> None:
        with self.assertRaises(AutotuneError):
            merge_model({"provider": {}}, "local", 8080, "qwen", "Qwen", 8192, 4096)


class SaveConfigTests(unittest.TestCase):
    def test_backup_is_created(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="autotune-save-"))
        path = tmp / "opencode.jsonc"
        original = '{\n  // keep me\n  "a": 1,\n}\n'
        path.write_text(original, encoding="utf-8")
        backup = save_config(path, {"a": 2})
        self.assertIsNotNone(backup)
        self.assertTrue(backup.is_file())
        self.assertEqual(backup.read_text(encoding="utf-8"), original)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"a": 2})

    def test_add_model_round_trip(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="autotune-add-"))
        path, backup, note, ref = add_model(
            scope="project",
            port=8080,
            model_id="qwen",
            display_name="Qwen",
            ctx=8192,
            output=4096,
            efforts=["high"],
            cwd=tmp,
        )
        self.assertTrue(path.is_file())
        self.assertIsNone(backup)
        self.assertIsNone(note)
        self.assertEqual(ref, "local/qwen")
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertIn("qwen", data["providers"]["local"]["models"])

    def test_find_config_prefers_jsonc(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="autotune-find-"))
        (tmp / "opencode.jsonc").write_text("{}", encoding="utf-8")
        self.assertEqual(find_config("project", cwd=tmp), tmp / "opencode.jsonc")
        self.assertEqual(find_config("project", cwd=tmp / "missing"), tmp / "missing" / "opencode.jsonc")

    def test_toggle_only_and_clears_stale_reasoning(self) -> None:
        merged, _ = merge_model(
            {},
            provider_id="local",
            port=8080,
            model_id="qwen3",
            display_name="Qwen3",
            ctx=32768,
            output=16384,
            efforts=[],
            reasoning_toggle=True,
        )
        self.assertEqual(
            merged["providers"]["local"]["models"]["qwen3"]["capabilities"]["reasoning"],
            {"supported": True, "toggle": True},
        )
        # Re-merging without reasoning removes stale reasoning block.
        merged2, _ = merge_model(
            merged,
            provider_id="local",
            port=8080,
            model_id="qwen3",
            display_name="Qwen3",
            ctx=32768,
            output=16384,
            efforts=[],
            reasoning_toggle=False,
        )
        self.assertNotIn("reasoning", merged2["providers"]["local"]["models"]["qwen3"]["capabilities"])

    def test_fetch_online_reasoning_from_hf(self) -> None:
        from unittest import mock
        from llamacpp_autotune.opencode import fetch_online_reasoning

        class FakeResp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, _n=-1):
                return b"{% if reasoning_effort in ['low', 'medium', 'high'] %}<think>{% endif %}"

        with mock.patch("urllib.request.urlopen", return_value=FakeResp()):
            efforts, toggle = fetch_online_reasoning("https://huggingface.co/unsloth/NemoChonk-GGUF")
        self.assertEqual(efforts, ["low", "medium", "high"])
        self.assertTrue(toggle)

        # Non-HF URLs return empty without network calls.
        self.assertEqual(fetch_online_reasoning("https://example.com/model"), ([], False))


if __name__ == "__main__":
    unittest.main()
