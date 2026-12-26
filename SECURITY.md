# Security Policy

## Supported Versions

Only the latest release on the `main` branch is actively supported with security updates.

| Version | Supported |
| --- | --- |
| `0.3.x` | Yes |
| `< 0.3.0` | No |

## Reporting a Vulnerability

If you discover a security issue in `llamacpp-autotune`, please report it privately using [GitHub Security Advisories](https://github.com/sajjadmosaheb/llamacpp-autotune/security/advisories/new) rather than opening a public issue.

Please include:
- Affected version and OS
- Steps to reproduce or proof-of-concept
- Expected vs. actual behavior

Reports are acknowledged as promptly as possible, and fixes are released publicly once verified.

## Privacy Policy

`llamacpp-autotune` is a local-only hardware benchmarking and configuration tool:
- It **does not** collect telemetry, analytics, or crash reports.
- It **does not** transmit personal data, model weights, prompts, or local file paths to any remote server.
- Network access only occurs when the user explicitly opts to download a standalone `llama.cpp` runtime from GitHub Releases (`ggml-org/llama.cpp` or `unslothai/llama.cpp`, via `--download-runtime` or confirming the interactive download prompt). All benchmark requests go exclusively to `127.0.0.1`.

## Code Signing Policy

Free code signing for official Windows release artifacts is intended to be provided by [SignPath.io](https://signpath.io), using a certificate by the [SignPath Foundation](https://signpath.org).

### Project Roles

- **Maintainer / Author / Committer:** [@sajjadmosaheb](https://github.com/sajjadmosaheb)
- **Reviewer:** [@sajjadmosaheb](https://github.com/sajjadmosaheb)
- **Release Approver:** [@sajjadmosaheb](https://github.com/sajjadmosaheb)

All project maintainers enforce Multi-Factor Authentication (MFA) on GitHub and signing accounts. Official release binaries are built exclusively by automated GitHub Actions workflows from tagged commits on this repository and never uploaded manually from developer machines.

## Verifying Release Artifacts

Every official release includes:
1. `SHA256SUMS.txt` for integrity verification.
2. GitHub Build Provenance Attestations (SLSA / Sigstore), verifiable with the GitHub CLI:

```bash
gh attestation verify llamacpp-autotune-windows-x64.zip -R sajjadmosaheb/llamacpp-autotune
```
