"""Tests for packaging helpers (Windows VERSIONINFO, portable zip, winget manifests)."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str, module_name: str) -> ModuleType:
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


build_exe = _load_script("packaging/build_exe.py", "_test_build_exe")
generate_winget = _load_script("packaging/generate_winget.py", "_test_generate_winget")

build_command = build_exe.build_command
pack_directory_zip = build_exe.pack_directory_zip
parse_version_quad = build_exe.parse_version_quad
render_windows_version_info = build_exe.render_windows_version_info
render_winget_manifests = generate_winget.render_winget_manifests


class BuildExeHelperTests(unittest.TestCase):
    def test_parse_version_quad(self) -> None:
        self.assertEqual(parse_version_quad("0.2.1"), (0, 2, 1, 0))
        self.assertEqual(parse_version_quad("1.2.3.4"), (1, 2, 3, 4))
        self.assertEqual(parse_version_quad("v2.0"), (2, 0, 0, 0))

    def test_render_windows_version_info_contains_expected_fields(self) -> None:
        text = render_windows_version_info("0.2.1", "llamacpp-autotune.exe")
        self.assertIn("filevers=(0, 2, 1, 0)", text)
        self.assertIn("StringStruct('FileVersion', '0.2.1.0')", text)
        self.assertIn("StringStruct('OriginalFilename', 'llamacpp-autotune.exe')", text)
        self.assertIn("StringStruct('ProductName', 'llamacpp-autotune')", text)
        self.assertIn("MIT License", text)

    def test_build_command_supports_onedir_and_version_file(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="autotune-pkg-"))
        ver_file = tmp / "version_info.txt"
        cmd = build_command(
            "llamacpp-autotune",
            tmp / "dist",
            tmp / "work",
            mode="onedir",
            include_tk=True,
            version_file=ver_file,
        )
        self.assertIn("--onedir", cmd)
        self.assertNotIn("--onefile", cmd)
        self.assertIn("--version-file", cmd)
        self.assertIn(str(ver_file), cmd)

    def test_pack_directory_zip_uses_clean_root_folder(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="autotune-zip-"))
        src = tmp / "bundle"
        (src / "_internal").mkdir(parents=True)
        (src / "llamacpp-autotune.exe").write_bytes(b"exe")
        (src / "_internal" / "python312.dll").write_bytes(b"dll")
        zip_path = tmp / "llamacpp-autotune-windows-x64.zip"

        pack_directory_zip(src, zip_path, root_folder_name="llamacpp-autotune")
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = sorted(zf.namelist())
        self.assertEqual(
            names,
            [
                "llamacpp-autotune/_internal/python312.dll",
                "llamacpp-autotune/llamacpp-autotune.exe",
            ],
        )


class WingetManifestTests(unittest.TestCase):
    def test_render_winget_manifests(self) -> None:
        sha = "a" * 64
        files = render_winget_manifests("v0.2.1", sha)
        self.assertEqual(
            sorted(files.keys()),
            [
                "sajjadmosaheb.llamacpp-autotune.installer.yaml",
                "sajjadmosaheb.llamacpp-autotune.locale.en-US.yaml",
                "sajjadmosaheb.llamacpp-autotune.yaml",
            ],
        )
        installer = files["sajjadmosaheb.llamacpp-autotune.installer.yaml"]
        self.assertIn("PackageVersion: 0.2.1", installer)
        self.assertIn("InstallerType: zip", installer)
        self.assertIn("NestedInstallerType: portable", installer)
        self.assertIn("llamacpp-autotune\\llamacpp-autotune.exe", installer)
        self.assertIn(f"InstallerSha256: {'A' * 64}", installer)
        self.assertIn("/releases/download/v0.2.1/llamacpp-autotune-windows-x64.zip", installer)


if __name__ == "__main__":
    unittest.main()
