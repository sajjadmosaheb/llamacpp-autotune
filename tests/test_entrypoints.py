"""Tests for the double-click and shell entry points."""

from __future__ import annotations

import os
import shutil
import subprocess
import unittest
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]


def _find_working_bash() -> Optional[str]:
    candidates = [shutil.which("bash")]
    if os.name == "nt":
        for root in (
            os.environ.get("ProgramFiles"),
            os.environ.get("ProgramFiles(x86)"),
            os.environ.get("LOCALAPPDATA"),
        ):
            if not root:
                continue
            candidates.append(str(Path(root) / "Git" / "bin" / "bash.exe"))
            candidates.append(str(Path(root) / "Programs" / "Git" / "bin" / "bash.exe"))
    for candidate in candidates:
        if not candidate or not Path(candidate).is_file():
            continue
        # On Windows `bash` is often the WSL stub, which fails without a distro.
        try:
            probe = subprocess.run([candidate, "-c", "exit 0"], capture_output=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            continue
        if probe.returncode == 0:
            return candidate
    return None


class EntryPointTests(unittest.TestCase):
    def test_windows_entrypoint_passes_arguments(self) -> None:
        raw = (ROOT / "AUTOTUNE.bat").read_bytes()
        self.assertTrue(raw.startswith(b"@echo off\r\n"))
        text = raw.decode("utf-8")
        self.assertIn("autotune.py %*", text)
        self.assertIn("Python 3.9", text)
        self.assertIn("\r\n", text)

    def test_posix_entrypoint_is_lf_shell_script(self) -> None:
        path = ROOT / "AUTOTUNE.sh"
        raw = path.read_bytes()
        self.assertTrue(raw.startswith(b"#!/usr/bin/env bash\n"))
        self.assertNotIn(b"\r\n", raw)
        text = raw.decode("utf-8")
        self.assertIn("autotune.py", text)
        self.assertIn('"$@"', text)
        self.assertIn("3, 9", text)
        self.assertIn("AUTOTUNE_NO_PAUSE", text)

    def test_posix_entrypoint_syntax(self) -> None:
        bash = _find_working_bash()
        if not bash:
            self.skipTest("no working bash is available on this machine")
        proc = subprocess.run(
            [bash, "-n", str(ROOT / "AUTOTUNE.sh")],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
