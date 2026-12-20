"""Tests for Windows console Unicode fallback and progress line clearing."""

from __future__ import annotations

import contextlib
import io
import os
import unittest
from unittest import mock

from llamacpp_autotune import ui as ui_mod
from llamacpp_autotune.ui import UI


class ConsoleUnicodeTests(unittest.TestCase):
    def test_windows_conhost_falls_back_to_ascii(self) -> None:
        with (
            mock.patch.object(ui_mod, "IS_WINDOWS", True),
            mock.patch.dict(os.environ, {}, clear=True),
        ):
            self.assertFalse(ui_mod._unicode_ok())

    def test_windows_terminal_enables_unicode(self) -> None:
        with (
            mock.patch.object(ui_mod, "IS_WINDOWS", True),
            mock.patch.dict(os.environ, {"WT_SESSION": "abc-123"}, clear=True),
        ):
            self.assertTrue(ui_mod._unicode_ok())

    def test_env_overrides(self) -> None:
        with (
            mock.patch.object(ui_mod, "IS_WINDOWS", True),
            mock.patch.dict(os.environ, {"WT_SESSION": "1", "AUTOTUNE_ASCII": "1"}, clear=True),
        ):
            self.assertFalse(ui_mod._unicode_ok())
        with (
            mock.patch.object(ui_mod, "IS_WINDOWS", True),
            mock.patch.dict(os.environ, {"AUTOTUNE_UNICODE": "1"}, clear=True),
        ):
            self.assertTrue(ui_mod._unicode_ok())

    def test_ascii_mode_emits_pure_ascii(self) -> None:
        buf = io.StringIO()
        ui = UI(color=False, unicode=False)
        with contextlib.redirect_stdout(buf):
            ui.banner("0.1.0")
            ui.section(1, "System")
            ui.kv([("CPU", "Intel · 6 cores"), ("Note", "A — B … ± 1.0")])
            ui.table(["A", "B"], [["✓", "1 · 2"]])
            ui.status("loading …")
            ui.ok("done")
            ui.error("failed")
            ui.info("details · more")
        out = buf.getvalue()
        self.assertTrue(all(ord(ch) < 128 for ch in out), f"Non-ASCII found in: {out!r}")

    def test_progress_clears_previous_longer_label(self) -> None:
        class FakeTTY(io.StringIO):
            def isatty(self) -> bool:
                return True

        buf = FakeTTY()
        ui = UI(color=False, unicode=False)
        with (
            contextlib.redirect_stdout(buf),
            mock.patch("shutil.get_terminal_size", return_value=os.terminal_size((100, 24))),
        ):
            ui.progress(1, 2, "llama.cpp-win-x86_64-nvidia-cuda13-avx2")
            ui.progress(2, 2, "llama.cpp-win-x86_64-avx2")
        lines = buf.getvalue().split("\r")
        # Second progress write must pad trailing spaces to cover the shorter label.
        self.assertGreaterEqual(len(lines), 3)
        second_line = lines[2].rstrip("\n")
        self.assertTrue(second_line.endswith(" " * 10), f"Expected trailing padding in: {second_line!r}")


if __name__ == "__main__":
    unittest.main()
