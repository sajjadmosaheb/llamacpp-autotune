#!/usr/bin/env python3
"""Generate Windows Package Manager (winget) manifests for a GitHub Release.

Usage:
    python packaging/generate_winget.py --version 0.2.1 --sha256 <64-hex-sha256>

Writes the three required YAML manifests under:
    dist/winget/manifests/s/sajjadmosaheb/llamacpp-autotune/<version>/

Submit them via PR to https://github.com/microsoft/winget-pkgs (or with `wingetcreate`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

PACKAGE_ID = "sajjadmosaheb.llamacpp-autotune"
PUBLISHER = "Sajjad Mosaheb"
REPO_URL = "https://github.com/sajjadmosaheb/llamacpp-autotune"


def render_winget_manifests(version: str, sha256: str) -> Dict[str, str]:
    clean_ver = version.lstrip("v").strip()
    clean_sha = sha256.strip().upper()
    download_url = f"{REPO_URL}/releases/download/v{clean_ver}/llamacpp-autotune-windows-x64.zip"

    version_yaml = (
        "# yaml-language-server: $schema=https://aka.ms/winget-manifest.version.1.6.0.schema.json\n"
        f"PackageIdentifier: {PACKAGE_ID}\n"
        f"PackageVersion: {clean_ver}\n"
        "DefaultLocale: en-US\n"
        "ManifestType: version\n"
        "ManifestVersion: 1.6.0\n"
    )

    installer_yaml = (
        "# yaml-language-server: $schema=https://aka.ms/winget-manifest.installer.1.6.0.schema.json\n"
        f"PackageIdentifier: {PACKAGE_ID}\n"
        f"PackageVersion: {clean_ver}\n"
        "InstallerType: zip\n"
        "NestedInstallerType: portable\n"
        "NestedInstallerFiles:\n"
        "  - RelativeFilePath: llamacpp-autotune\\llamacpp-autotune.exe\n"
        "    PortableCommandAlias: llamacpp-autotune\n"
        "Installers:\n"
        "  - Architecture: x64\n"
        f"    InstallerUrl: {download_url}\n"
        f"    InstallerSha256: {clean_sha}\n"
        "ManifestType: installer\n"
        "ManifestVersion: 1.6.0\n"
    )

    locale_yaml = (
        "# yaml-language-server: $schema=https://aka.ms/winget-manifest.defaultLocale.1.6.0.schema.json\n"
        f"PackageIdentifier: {PACKAGE_ID}\n"
        f"PackageVersion: {clean_ver}\n"
        "PackageLocale: en-US\n"
        f"Publisher: {PUBLISHER}\n"
        f"PublisherUrl: {REPO_URL}\n"
        f"PublisherSupportUrl: {REPO_URL}/issues\n"
        "PackageName: llamacpp-autotune\n"
        f"PackageUrl: {REPO_URL}\n"
        "License: MIT\n"
        f"LicenseUrl: {REPO_URL}/blob/main/LICENSE\n"
        "ShortDescription: Hardware-aware automatic benchmarking and configuration tuning for llama.cpp and local GGUF models.\n"
        "Tags:\n"
        "  - llama.cpp\n"
        "  - gguf\n"
        "  - llm\n"
        "  - ai\n"
        "  - benchmark\n"
        "  - cuda\n"
        "ManifestType: defaultLocale\n"
        "ManifestVersion: 1.6.0\n"
    )

    return {
        f"{PACKAGE_ID}.yaml": version_yaml,
        f"{PACKAGE_ID}.installer.yaml": installer_yaml,
        f"{PACKAGE_ID}.locale.en-US.yaml": locale_yaml,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate winget manifests for llamacpp-autotune.")
    parser.add_argument("--version", required=True, help="Release version (e.g. 0.2.1)")
    parser.add_argument("--sha256", required=True, help="SHA256 hash of llamacpp-autotune-windows-x64.zip")
    parser.add_argument("--out", default="dist/winget", help="Output base directory")
    args = parser.parse_args()

    clean_ver = args.version.lstrip("v").strip()
    if len(args.sha256.strip()) != 64:
        raise SystemExit("[ERROR] --sha256 must be a 64-character hex digest.")

    target_dir = Path(args.out) / "manifests" / "s" / "sajjadmosaheb" / "llamacpp-autotune" / clean_ver
    target_dir.mkdir(parents=True, exist_ok=True)
    for filename, content in render_winget_manifests(clean_ver, args.sha256).items():
        path = target_dir / filename
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
