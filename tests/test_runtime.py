"""Tests for standalone llama.cpp runtime selection and installation."""

from __future__ import annotations

import io
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from llamacpp_autotune.discover import _downloaded_backends
from llamacpp_autotune.runtime import (
    _pick_release_with_binaries,
    download_runtime,
    extract_archive,
    parse_build_version,
    select_release_assets,
)
from llamacpp_autotune.sysinfo import GPUInfo, SystemInfo
from llamacpp_autotune.util import AutotuneError, IS_WINDOWS


SAMPLE_RELEASE = {
    "tag_name": "b5432",
    "assets": [
        {
            "name": "llama-b5432-bin-win-cuda-13.4-x64.zip",
            "browser_download_url": "https://example.invalid/win-cuda-13.4.zip",
            "size": 50_000_000,
        },
        {
            "name": "cudart-llama-bin-win-cuda-13.4-x64.zip",
            "browser_download_url": "https://example.invalid/cudart-13.4.zip",
            "size": 120_000_000,
        },
        {
            "name": "llama-b5432-bin-win-cuda-12.4-x64.zip",
            "browser_download_url": "https://example.invalid/win-cuda-12.4.zip",
            "size": 48_000_000,
        },
        {
            "name": "cudart-llama-bin-win-cuda-12.4-x64.zip",
            "browser_download_url": "https://example.invalid/cudart-12.4.zip",
            "size": 110_000_000,
        },
        {
            "name": "llama-b5432-bin-win-vulkan-x64.zip",
            "browser_download_url": "https://example.invalid/win-vulkan.zip",
            "size": 40_000_000,
        },
        {
            "name": "llama-b5432-bin-win-cpu-x64.zip",
            "browser_download_url": "https://example.invalid/win-cpu.zip",
            "size": 25_000_000,
        },
        {
            "name": "llama-b5432-bin-ubuntu-cuda-12.4-x64.tar.gz",
            "browser_download_url": "https://example.invalid/ubuntu-cuda-12.4.tar.gz",
            "size": 45_000_000,
        },
        {
            "name": "cudart-llama-b5432-bin-ubuntu-cuda-12.4-x64.tar.gz",
            "browser_download_url": "https://example.invalid/ubuntu-cudart-12.4.tar.gz",
            "size": 100_000_000,
        },
        {
            "name": "llama-b5432-bin-ubuntu-x64.tar.gz",
            "browser_download_url": "https://example.invalid/ubuntu-cpu.tar.gz",
            "size": 22_000_000,
        },
        {
            "name": "llama-b5432-bin-macos-arm64.tar.gz",
            "browser_download_url": "https://example.invalid/macos-arm64.tar.gz",
            "size": 28_000_000,
        },
    ],
}


def make_system(
    os_name: str = "Windows",
    arch: str = "AMD64",
    gpu: bool = True,
    cuda_driver: str = "13.2",
) -> SystemInfo:
    return SystemInfo(
        os_name=os_name,
        os_version="11",
        arch=arch,
        cpu="Test CPU",
        physical_cores=6,
        logical_cores=12,
        ram_bytes=32 * 1024 ** 3,
        gpus=[GPUInfo(0, "RTX 4060 Ti", 8188, 7900, "596.36")] if gpu else [],
        cuda_driver=cuda_driver if gpu else "",
    )


class SelectReleaseAssetsTests(unittest.TestCase):
    def test_windows_picks_highest_compatible_cuda_and_cudart(self) -> None:
        # Driver 13.2 cannot run CUDA 13.4, so 12.4 + matching cudart must be selected.
        plan = select_release_assets(SAMPLE_RELEASE, make_system("Windows", "AMD64", True, "13.2"))
        self.assertEqual(plan.tag, "b5432")
        self.assertEqual(plan.kind, "cuda12")
        self.assertEqual(plan.main_asset.name, "llama-b5432-bin-win-cuda-12.4-x64.zip")
        self.assertIsNotNone(plan.runtime_asset)
        self.assertEqual(plan.runtime_asset.name, "cudart-llama-bin-win-cuda-12.4-x64.zip")

    def test_windows_driver_13_4_picks_cuda13(self) -> None:
        plan = select_release_assets(SAMPLE_RELEASE, make_system("Windows", "AMD64", True, "13.4"))
        self.assertEqual(plan.kind, "cuda13")
        self.assertEqual(plan.main_asset.name, "llama-b5432-bin-win-cuda-13.4-x64.zip")
        self.assertIsNotNone(plan.runtime_asset)
        self.assertEqual(plan.runtime_asset.name, "cudart-llama-bin-win-cuda-13.4-x64.zip")

    def test_windows_old_driver_falls_back_to_vulkan(self) -> None:
        plan = select_release_assets(SAMPLE_RELEASE, make_system("Windows", "AMD64", True, "11.8"))
        self.assertEqual(plan.kind, "vulkan")
        self.assertEqual(plan.main_asset.name, "llama-b5432-bin-win-vulkan-x64.zip")
        self.assertIsNone(plan.runtime_asset)

    def test_windows_cpu_explicit_preference(self) -> None:
        plan = select_release_assets(SAMPLE_RELEASE, make_system("Windows", "AMD64", False), prefer="cpu")
        self.assertEqual(plan.kind, "cpu")
        self.assertEqual(plan.main_asset.name, "llama-b5432-bin-win-cpu-x64.zip")

    def test_linux_cuda_and_cpu(self) -> None:
        plan_gpu = select_release_assets(SAMPLE_RELEASE, make_system("Linux", "x86_64", True, "12.8"))
        self.assertEqual(plan_gpu.kind, "cuda12")
        self.assertEqual(plan_gpu.main_asset.name, "llama-b5432-bin-ubuntu-cuda-12.4-x64.tar.gz")
        self.assertIsNotNone(plan_gpu.runtime_asset)

        plan_cpu = select_release_assets(SAMPLE_RELEASE, make_system("Linux", "x86_64", False))
        self.assertEqual(plan_cpu.kind, "cpu")
        self.assertEqual(plan_cpu.main_asset.name, "llama-b5432-bin-ubuntu-x64.tar.gz")

    def test_macos_arm64_metal(self) -> None:
        plan = select_release_assets(SAMPLE_RELEASE, make_system("Darwin", "arm64", False))
        self.assertEqual(plan.kind, "metal")
        self.assertEqual(plan.main_asset.name, "llama-b5432-bin-macos-arm64.tar.gz")

    def test_parse_build_version(self) -> None:
        self.assertEqual(parse_build_version("b5432"), (0, 5432, 0))
        self.assertEqual(parse_build_version("b13656-mix-4a00bd3"), (0, 13656, 0))
        self.assertEqual(parse_build_version("2.86.1"), (2, 86, 1))

    def test_pick_release_with_binaries_skips_empty_releases(self) -> None:
        releases = [
            {
                "tag_name": "v1.2.0",
                "assets": [{"name": "nightly-tag.txt", "browser_download_url": "https://example.invalid/t", "size": 10}],
            },
            {
                "tag_name": "b13718",
                "assets": [
                    {
                        "name": "llama-b13718-bin-win-cpu-x64.zip",
                        "browser_download_url": "https://example.invalid/b13718.zip",
                        "size": 1000,
                    }
                ],
            },
        ]
        chosen = _pick_release_with_binaries(releases)
        self.assertEqual(chosen["tag_name"], "b13718")

    def test_unsloth_portable_release_selection(self) -> None:
        unsloth_release = {
            "tag_name": "b13656-mix-4a00bd3",
            "assets": [
                {
                    "name": "app-b13656-mix-4a00bd3-windows-x64-cuda13-newer.zip",
                    "browser_download_url": "https://example.invalid/cuda13-newer.zip",
                    "size": 414_000_000,
                },
                {
                    "name": "app-b13656-mix-4a00bd3-windows-x64-cuda13-portable.zip",
                    "browser_download_url": "https://example.invalid/cuda13-portable.zip",
                    "size": 573_000_000,
                },
                {
                    "name": "app-b13656-mix-4a00bd3-windows-x64-cuda12-portable.zip",
                    "browser_download_url": "https://example.invalid/cuda12-portable.zip",
                    "size": 660_000_000,
                },
                {
                    "name": "app-b13656-mix-4a00bd3-linux-x64-cuda13-portable.tar.gz",
                    "browser_download_url": "https://example.invalid/linux-cuda13-portable.tar.gz",
                    "size": 580_000_000,
                },
                {
                    "name": "llama-b13656-mix-4a00bd3-bin-macos-arm64.tar.gz",
                    "browser_download_url": "https://example.invalid/macos-arm64.tar.gz",
                    "size": 12_000_000,
                },
            ],
        }
        win13 = select_release_assets(
            unsloth_release,
            make_system("Windows", "AMD64", True, "13.2"),
            source="unsloth",
        )
        self.assertEqual(win13.kind, "cuda13")
        self.assertEqual(win13.main_asset.name, "app-b13656-mix-4a00bd3-windows-x64-cuda13-portable.zip")
        self.assertIsNone(win13.runtime_asset)

        win12 = select_release_assets(
            unsloth_release,
            make_system("Windows", "AMD64", True, "12.8"),
            source="unsloth",
        )
        self.assertEqual(win12.kind, "cuda12")
        self.assertEqual(win12.main_asset.name, "app-b13656-mix-4a00bd3-windows-x64-cuda12-portable.zip")

        linux13 = select_release_assets(
            unsloth_release,
            make_system("Linux", "x86_64", True, "13.2"),
            source="unsloth",
        )
        self.assertEqual(linux13.kind, "cuda13")
        self.assertEqual(linux13.main_asset.name, "app-b13656-mix-4a00bd3-linux-x64-cuda13-portable.tar.gz")

        mac = select_release_assets(
            unsloth_release,
            make_system("Darwin", "arm64", False),
            source="unsloth",
        )
        self.assertEqual(mac.kind, "metal")
        self.assertEqual(mac.main_asset.name, "llama-b13656-mix-4a00bd3-bin-macos-arm64.tar.gz")


class ArchiveSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="autotune-rt-"))

    def test_zip_slip_is_rejected(self) -> None:
        bad_zip = self.tmp / "evil.zip"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("../escape.txt", "boom")
        with self.assertRaises(AutotuneError):
            extract_archive(bad_zip, self.tmp / "out")

    def test_tar_slip_is_rejected(self) -> None:
        bad_tar = self.tmp / "evil.tar.gz"
        with tarfile.open(bad_tar, "w:gz") as tf:
            info = tarfile.TarInfo("../escape.txt")
            data = b"boom"
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        with self.assertRaises(AutotuneError):
            extract_archive(bad_tar, self.tmp / "out")


class DownloadRuntimeInstallTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="autotune-dl-"))

    def test_install_merges_cudart_and_is_discovered(self) -> None:
        server_name = "llama-server.exe" if IS_WINDOWS else "llama-server"
        lib_name = "cudart64_12.dll" if IS_WINDOWS else "libcudart.so.12"
        os_name = "Windows" if IS_WINDOWS else "Linux"
        arch = "AMD64" if IS_WINDOWS else "x86_64"

        main_zip = self.tmp / "main.zip"
        with zipfile.ZipFile(main_zip, "w") as zf:
            zf.writestr(f"llama-b5432/{server_name}", b"fake-binary")

        rt_zip = self.tmp / "cudart.zip"
        with zipfile.ZipFile(rt_zip, "w") as zf:
            zf.writestr(f"nested/{lib_name}", b"fake-cudart")

        release = {
            "tag_name": "b5432",
            "assets": [
                {
                    "name": f"llama-b5432-bin-{'win' if IS_WINDOWS else 'ubuntu'}-cuda-12.4-x64.zip",
                    "browser_download_url": "https://example.invalid/main.zip",
                    "size": 100,
                },
                {
                    "name": f"cudart-llama-bin-{'win' if IS_WINDOWS else 'ubuntu'}-cuda-12.4-x64.zip",
                    "browser_download_url": "https://example.invalid/cudart.zip",
                    "size": 100,
                },
            ],
        }

        def fake_download(url: str, dest: Path, **_kwargs) -> Path:
            src = main_zip if "main.zip" in url else rt_zip
            dest.write_bytes(src.read_bytes())
            return dest

        dest_root = self.tmp / "runtimes"
        with mock.patch("llamacpp_autotune.runtime._download_file", side_effect=fake_download):
            server_path, plan = download_runtime(
                make_system(os_name=os_name, arch=arch, gpu=True, cuda_driver="13.2"),
                dest_root=dest_root,
                release=release,
            )

        self.assertTrue(server_path.is_file())
        self.assertTrue((server_path.parent / lib_name).is_file())
        self.assertEqual(plan.kind, "cuda12")

        backends = _downloaded_backends(root=dest_root)
        self.assertEqual(len(backends), 1)
        self.assertEqual(backends[0].source, "standalone")
        self.assertEqual(backends[0].kind, "cuda12")
        self.assertEqual(backends[0].version, (0, 5432, 0))
        self.assertIn(server_path.parent, backends[0].vendor_dirs)


if __name__ == "__main__":
    unittest.main()
