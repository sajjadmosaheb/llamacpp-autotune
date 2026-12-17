"""Tests for backend family selection."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

from llamacpp_autotune.discover import Backend, _probe_and_select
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


if __name__ == "__main__":
    unittest.main()
