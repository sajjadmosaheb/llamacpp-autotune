"""Tests for backend family selection."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from llamacpp_autotune import discover as discover_mod
from llamacpp_autotune.discover import (
    Backend,
    _extract_dir_values,
    _lmstudio_homes,
    _probe_and_select,
    _unsloth_backends,
    deep_scan_gguf_dirs,
    find_model_dirs,
    quick_scan_model_dirs,
)
from llamacpp_autotune.util import IS_WINDOWS
from llamacpp_autotune.sysinfo import GPUInfo, SystemInfo


def make_system() -> SystemInfo:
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


def backend(name: str, kind: str, version: tuple[int, int, int]) -> Backend:
    return Backend(
        server=Path(f"{name}-{version[0]}.{version[1]}.{version[2]}/llama-server.exe"),
        name=name,
        kind=kind,
        version=version,
        source="test",
    )


class ProbeAndSelectTests(unittest.TestCase):
    def test_picks_newest_working_per_family(self) -> None:
        backends = [
            backend("cuda13", "cuda13", (2, 80, 0)),
            backend("cuda13", "cuda13", (2, 86, 1)),
            backend("cuda12", "cuda12", (2, 86, 1)),
            backend("cpu", "cpu", (2, 80, 0)),
            backend("cpu", "cpu", (2, 86, 1)),
        ]
        working = {
            ("cuda13", (2, 86, 1)),
            ("cuda13", (2, 80, 0)),
            ("cuda12", (2, 86, 1)),
            ("cpu", (2, 80, 0)),
        }
        probed: list[tuple[str, tuple[int, int, int]]] = []

        def fake_probe(self: Backend) -> None:
            probed.append((self.name, self.version))
            self.works = (self.name, self.version) in working

        calls: list[tuple[int, int, str]] = []
        with mock.patch.object(Backend, "probe", fake_probe):
            selected = _probe_and_select(backends, make_system(), lambda i, n, label: calls.append((i, n, label)))

        self.assertEqual(
            [(b.name, b.version) for b in selected],
            [
                ("cuda13", (2, 86, 1)),
                ("cuda12", (2, 86, 1)),
                ("cpu", (2, 80, 0)),
            ],
        )
        self.assertTrue(all(b.works for b in selected))
        # The broken CPU 2.86.1 is probed before falling back to 2.80.0.
        self.assertIn(("cpu", (2, 86, 1)), probed)
        self.assertIn(("cpu", (2, 80, 0)), probed)
        # Newest cuda13 works, so older cuda13 is not probed.
        self.assertNotIn(("cuda13", (2, 80, 0)), probed)
        self.assertEqual(calls, [(1, 3, "cuda13"), (2, 3, "cuda12"), (3, 3, "cpu")])

    def test_keeps_broken_newest_when_nothing_works(self) -> None:
        backends = [backend("cpu", "cpu", (2, 80, 0)), backend("cpu", "cpu", (2, 86, 1))]

        def fake_probe(self: Backend) -> None:
            self.works = False

        with mock.patch.object(Backend, "probe", fake_probe):
            selected = _probe_and_select(backends, make_system())
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].version, (2, 86, 1))
        self.assertFalse(selected[0].works)


class ModelDirDiscoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="autotune-disc-"))

    def test_extract_nested_lmstudio_settings_keys(self) -> None:
        data = {
            "language": "en",
            "app": {
                "downloadsFolder": "/mnt/e/AI/Models",
            },
            "modelsDirs": ["/mnt/d/GGUF"],
        }
        paths = _extract_dir_values(data)
        self.assertEqual(paths, [Path("/mnt/e/AI/Models"), Path("/mnt/d/GGUF")])

    def test_lmstudio_appdata_settings_and_home_pointer_are_discovered(self) -> None:
        fake_home = self.tmp / "home"
        fake_home.mkdir()
        custom_lm_home = self.tmp / "custom_lm"
        (custom_lm_home / "models").mkdir(parents=True)
        (fake_home / ".lmstudio-home-pointer").write_text(str(custom_lm_home), encoding="utf-8")

        appdata = self.tmp / "AppData" / "Roaming"
        lms_cfg = appdata / "LM Studio"
        lms_cfg.mkdir(parents=True)
        e_models = self.tmp / "E_Drive" / "AI" / "Models"
        e_models.mkdir(parents=True)
        (lms_cfg / "settings.json").write_text(
            json.dumps({"downloadsFolder": str(e_models)}),
            encoding="utf-8",
        )

        with (
            mock.patch.object(Path, "home", return_value=fake_home),
            mock.patch.object(discover_mod, "IS_WINDOWS", True),
            mock.patch.object(discover_mod, "saved_model_dirs", return_value=[]),
            mock.patch.dict(os.environ, {"APPDATA": str(appdata)}, clear=True),
        ):
            homes = _lmstudio_homes()
            self.assertIn(custom_lm_home.resolve(), homes)
            dirs, _notes = find_model_dirs()
            self.assertIn(e_models.resolve(), dirs)
            self.assertIn((custom_lm_home / "models").resolve(), dirs)

    def test_quick_scan_finds_nested_ai_models_and_skips_system_dirs(self) -> None:
        drive_e = self.tmp / "drive_e"
        nested = drive_e / "AI" / "Models" / "Qwen" / "qwen4-35b-a3b"
        nested.mkdir(parents=True)
        (nested / "qwen4-35b-a3b-Q4_K_M.gguf").write_bytes(b"GGUF")

        # Should be skipped completely.
        noise = drive_e / "node_modules" / "Models"
        noise.mkdir(parents=True)
        (noise / "ignored.gguf").write_bytes(b"GGUF")

        found = quick_scan_model_dirs(roots=[drive_e])
        self.assertIn((drive_e / "AI" / "Models").resolve(), found)
        self.assertNotIn(noise.resolve(), found)

    def test_deep_scan_finds_arbitrary_nested_gguf_dirs(self) -> None:
        drive_d = self.tmp / "drive_d"
        custom = drive_d / "Work" / "Experiments" / "Weights2026"
        custom.mkdir(parents=True)
        (custom / "custom.gguf").write_bytes(b"GGUF")

        found = deep_scan_gguf_dirs(roots=[drive_d])
        self.assertEqual(found, [custom.resolve()])

    def test_unsloth_backend_discovery_and_score_preference(self) -> None:
        unsloth_root = self.tmp / ".unsloth" / "llama.cpp"
        bin_dir = unsloth_root / "build" / "bin" / "Release"
        bin_dir.mkdir(parents=True)
        exe_name = "llama-server.exe" if IS_WINDOWS else "llama-server"
        lib_name = "cudart64_13.dll" if IS_WINDOWS else "libcudart.so.13"
        (bin_dir / exe_name).write_bytes(b"fake")
        (bin_dir / lib_name).write_bytes(b"fake")

        found = _unsloth_backends(roots=[unsloth_root])
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].source, "Unsloth")
        self.assertEqual(found[0].kind, "cuda13")
        self.assertIn(bin_dir, found[0].vendor_dirs)

        lm_backend = Backend(
            server=Path("lm/llama-server"),
            name="lm-cuda13",
            kind="cuda13",
            version=(2, 86, 1),
            source="LM Studio",
        )
        sys_info = make_system()
        self.assertGreater(found[0].score(sys_info), lm_backend.score(sys_info))


if __name__ == "__main__":
    unittest.main()
