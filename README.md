# llamacpp-autotune

[![CI](https://github.com/sajjadmosaheb/llamacpp-autotune/actions/workflows/ci.yml/badge.svg)](https://github.com/sajjadmosaheb/llamacpp-autotune/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Dependencies: none](https://img.shields.io/badge/dependencies-none-brightgreen.svg)](pyproject.toml)

**Automatically discover high-performing llama.cpp server settings for your hardware through measured, hardware-aware benchmarking.**

`llamacpp-autotune` scans your GGUF models, detects your llama.cpp/LM Studio runtimes, measures real generation speed, and generates a ready-to-run per-model server folder (`.bat` on Windows, `.sh` on Linux/macOS) plus an optional [OpenCode](https://opencode.ai) provider entry.

No dependencies. Python 3.9+ standard library only, on Windows, Linux and macOS.

```text
╭──────────────────────────────────────────────────────────────────╮
│  llama.cpp AUTOTUNE  v0.3.1                                      │
│  find the fastest local inference config for your hardware       │
╰──────────────────────────────────────────────────────────────────╯
```

---

## Contents

- [Why](#why)
- [Features](#features)
- [Requirements](#requirements)
- [Quick start (Windows)](#quick-start-windows)
- [Quick start (Linux / macOS)](#quick-start-linux--macos)
- [Output files](#output-files)
- [Image input](#image-input)
- [OpenCode integration](#opencode-integration)
- [Command line](#command-line)
- [How it works](#how-it-works)
- [Small-VRAM and MoE guidance](#small-vram-and-moe-guidance)
- [Safety](#safety)
- [Real-world example](#real-world-example)
- [Troubleshooting](#troubleshooting)
- [Code signing policy](#code-signing-policy)
- [Development](#development)
- [License](#license)

---

## Why

Local llama.cpp performance depends on flags that are specific to **your** model, VRAM, and context length:

- **MoE models** (Qwen-MoE, DeepSeek, gpt-oss, …) do not fit fully in consumer VRAM. `--n-cpu-moe N` moves the first `N` layers' experts to CPU RAM, but the sweet spot between speed and fit is different for every model and GPU. Guessing is slow; measuring every value by hand is slower.
- **Newer llama.cpp builds can cache CPU-resident experts in VRAM** (`--moe-cache-mib`). One huge cache can beat any static layer split — or crash with an out-of-memory error if it is 256 MiB too large. The right size depends on the free VRAM your exact model leaves behind.
- **Speculative decoding** can add 5–15% throughput on models with MTP/NextN heads, or win nothing depending on the model and draft depth (`--spec-draft-n-max 1` vs `3` vs `ngram-mod`).
- **Per-layer token embeddings (PLE)** in some MoE GGUFs can be kept on the CPU (`-ot per_layer_token_embd=CPU -lzm on`), but whether that helps depends on the model and build.
- **VRAM headroom** matters: a configuration that "just fits" can crash once a long prompt or another app needs memory.
- **Launchers** need the right backend, vendor DLL directory, flags, and quoting — easy to get wrong.
- **Image input** needs the matching `mmproj` projector; keeping it on CPU costs no VRAM and no text speed.

This tool automates the whole loop: detect → scan → fit → benchmark → pick the winner → generate a per-model server folder.

---

## Features

- **Double-click & standalone executable UX** — run the prebuilt standalone binary (`llamacpp-autotune-windows-x64.exe`, Linux, or macOS — no Python install needed) or `AUTOTUNE.bat` / `AUTOTUNE.sh` from source. Drag and drop a `.gguf` file or models folder directly onto the executable.
- **Zero-friction standalone runtime** — if no runtime is installed, offers to download either the latest **official `ggml-org/llama.cpp`** release or **`unslothai/llama.cpp`** (self-contained CUDA 12/13 portable builds with fused MoE kernels and Windows mmap working-set fixes) automatically, or pass `--download-runtime --runtime-source unsloth`.
- **Smart layered model discovery** — reads LM Studio configs (`~/.lmstudio/settings.json`, `%APPDATA%\LM Studio\settings.json`, `.lmstudio-home-pointer`), common LLM folders, and remembered user folders; falls back to a fast shallow drive scan (`AI/Models`, `GGUF`, `LLM`, …) and an interactive folder picker instead of exiting.
- **Hardware detection** — OS, CPU, RAM, NVIDIA GPU name/VRAM/driver, CUDA version.
- **Backend discovery** — finds `llama-server` from **Unsloth Desktop/Studio** (`.unsloth`), LM Studio runtimes, autotune-managed standalone downloads, and system installs; ranks CUDA 13 → CUDA 12 → Metal → generic CUDA → Vulkan → CPU (preferring Unsloth builds within the same tier); probes each binary with `--help`; wires up vendor library folders automatically.
- **GGUF scanner** — native metadata reader (does not load tensor data); lists architecture, quantization, layer/expert counts, trained context, MTP/NextN support, per-layer embedding (PLE) tables, chat-template reasoning efforts, and matching `mmproj` projectors; groups split shards; caches results.
- **VRAM fit search & native `--fit` comparison** — binary-searches the smallest fitting `--n-cpu-moe` (MoE) or largest fitting `-ngl` (dense) with `--fit off` so auto-fit never conflicts, then benchmarks native `--fit on --fit-target ...` separately when supported.
- **Measured MoE expert cache sweep** — tests a VRAM-sized `--moe-cache-mib` (down to 512 MiB on 8 GB cards), `--moe-cache-mib auto`, `--moe-cache-fit`, and hybrid CPU/GPU miss sharing (`--moe-cache-cpu-share`), retrying with a 256 MiB smaller cache if a profile ends up tight.
- **PLE offload autotuning with cache re-sizing** — when the GGUF contains per-layer embedding tensors, tests `-ot per_layer_token_embd=CPU -lzm on --load-mode mmap` and re-sizes `--moe-cache-mib` if offloading frees extra VRAM.
- **Speculative decoding sweep** — tests `none`, `draft-mtp` with draft limits `1`, `2`, and `3` (when `--spec-draft-n-max` exists), `ngram-mod`, and the combination — only for flags the backend really supports.
- **Real benchmark** — starts an isolated `llama-server`, sends a full-length warm-up request and then a measured `/v1/chat/completions` request, reads both generation (`tok/s`) and prompt-processing (`pp tok/s`) speeds from server timings, rejects samples below the requested post-benchmark free VRAM, and validates the winner across 3 repeated runs (reporting true median throughput, standard deviation, and explicit validation status) while keeping every log.
- **Optional thorough mode** — also tests KV cache type (`f16`), flash attention off, lower/higher thread counts, micro-batch size (`-ub 1024`), MTP probability cutoff (`--spec-draft-p-min 0.7`), and `--fit on --fit-target 2048` on 12+ GiB GPUs.
- **Per-model server folder with automatic warm-up** — `autotune-out/<alias>/model-server.bat` (+ `warmup.ps1` on Windows) or `model-server.sh` (executable on Linux/macOS), plus `README.txt` and `report.json`. On startup the launcher waits for `/health`, sends a real warm-up request (warming CUDA graphs, MoE cache, and lazy pages), enables `--cache-ram` / `--ctx-checkpoints` when supported and RAM allows, and prints a `[READY]` banner before you connect OpenCode. Set `AUTOTUNE_NO_WARMUP=1` to skip warm-up.
- **Image input on by default** — when an `mmproj*.gguf` sits next to the model, keeps the projector on CPU using `--no-mmproj-offload` (upstream/Unsloth) or `--mmproj-device none` (LM Studio): no extra VRAM and no text-speed penalty. Disable with `--no-mmproj`.
- **OpenCode integration** — adds or updates a V2 `providers.local` entry, model limits, tool support, and reasoning variants derived from the model's chat template; JSONC-aware with automatic backups.
- **Safety first** — never uses port 8080 for benchmarks, never kills processes, explains what to unload before testing, detects busy GPUs/servers, and supports a fully offline `--dry-run`.

---

## Requirements

| | |
| --- | --- |
| Python | 3.9 or newer when running from source (not required for the standalone release binaries) |
| OS | Windows 10/11, Linux, macOS |
| Runtime | Optional: uses [LM Studio](https://lmstudio.ai) or an existing [llama.cpp](https://github.com/ggml-org/llama.cpp) install if present, or downloads the latest official standalone `llama.cpp` release automatically |
| Models | One or more `.gguf` files (auto-discovered from LM Studio configs, common folders, quick drive scan, or picked interactively) |
| GPU | Optional but recommended: NVIDIA GPU with a working `nvidia-smi` (used to measure free VRAM) |

The tool is optimized for single-user NVIDIA desktop systems, from 8 GB cards (e.g. RTX 3060 Ti / 4060) up to 16 GB and 24 GB cards (RTX 5060 Ti, 3090, 4090). CPU-only inference works as a fallback, but is much slower. See [Small-VRAM and MoE guidance](#small-vram-and-moe-guidance) for 8 GB tips.

---

## Quick start (Windows)

**Option A — Portable standalone bundle (recommended — no Python or LM Studio required):**
1. Download `llamacpp-autotune-windows-x64.zip` from [GitHub Releases](https://github.com/sajjadmosaheb/llamacpp-autotune/releases) (or build it locally with `python packaging/build_exe.py --mode onedir --zip`).
2. Extract the zip and **double-click `llamacpp-autotune.exe`** — or drag and drop a `.gguf` file or models folder directly onto it.

**Option B — From source (or via `uvx` / `pipx`):**
1. Download or clone this repository.
2. **Double-click `AUTOTUNE.bat`** in the repository folder.

`AUTOTUNE.bat` finds Python 3.9+ (`py -3` or `python`), checks `autotune.py` is next to it, and keeps the window open for you. If Python is missing it prints the install link and a `winget` command.

## Quick start (Linux / macOS)

1. Download or clone this repository.
2. Run the launcher:

   ```bash
   chmod +x AUTOTUNE.sh
   ./AUTOTUNE.sh
   ```

`AUTOTUNE.sh` finds Python 3.9+ (`python3` or `python`), checks `autotune.py` is next to it, prints your hardware and models, and pauses at the end so errors stay readable. If Python is missing it prints the package-manager command for your distro. On Linux/macOS the generated server launcher is an executable `model-server.sh`.

### What the wizard asks

1. **System** — detected CPU, RAM, GPU, VRAM, CUDA (shown automatically).
2. **Models** — discovers llama.cpp runtimes and lists every GGUF model, numbered one per line:

   ```text
    1) BERT  ·  F16  ·  44 MiB  ·  23M  ·  dense  ·  ctx 512
    2) Gemma 4 E4B  ·  Q4_K_M  ·  5.0 GiB  ·  7.5B  ·  dense  ·  ctx 128K  ·  vision
    3) Gemma 4 12B  ·  Q4_0  ·  6.5 GiB  ·  11.9B  ·  dense  ·  ctx 256K  ·  vision
    4) Qwen4-35B-A3B  ·  Q4_K_M  ·  33.6 GiB  ·  56.4B  ·  MoE 256x8  ·  ctx 1.0M  ·  MTP  ·  PLE  ·  vision
   ```

3. **Which model?** — type its number.
4. **Model details** — path, architecture, layers, context, MTP/NextN, per-layer embeddings (PLE), projector.
5. **Context length** — choose 8K / 16K / 32K / 64K / 128K (within the model's trained limit) or a custom value. 32K is the default for MoE models.
6. **Before the benchmark** — the tool reminds you to:
   - eject/unload every model in LM Studio,
   - close games, renders, OBS, and other GPU-heavy apps,
   - leave the machine idle during the test.

   Then it asks for confirmation. It also warns if a GPU process, another `llama-server`, or low free VRAM is detected.
7. **Benchmark sweep** — fit search, static-split candidates, measured MoE expert-cache test, PLE offload (when the model has PLE tensors), speculative decoding modes, optional thorough mode, and final validation.
8. **OpenCode** — asks whether to add the model to `opencode.jsonc` as a local llama.cpp server model (`local/<alias>`). If the model already exists it is updated; otherwise it is added.
9. **Done** — prints the winning configuration and the path to the per-model server folder.

```text
  ◆ done · your fastest configuration
  ────────────────────────────────────────────────────────────────────
  Model          Qwen4-35B-A3B · Q4_K_M
  Best config    n-cpu-moe=41 + cache 11008 MiB · ngram-mod · kv q8_0
  Speed          79.3 tok/s
  Context        32,768 tokens
  Threads        10 / 16
  VRAM free      1388 MiB
  Image input    on (projector on CPU)
  Server folder  autotune-out\qwen4-35b-a3b-q4-k-m
  Launcher       autotune-out\qwen4-35b-a3b-q4-k-m\model-server.bat
  Report         autotune-out\qwen4-35b-a3b-q4-k-m\report.json

  Start the server by double-clicking model-server.bat.
  Then connect with:
    Base URL : http://127.0.0.1:8080/v1
    API key  : local (anything)
    Model    : qwen4-35b-a3b-q4-k-m

  ! Only one model can run at a time on port 8080.
  Stop the current server window before starting another model.
```

### Start the server

Open `autotune-out\<alias>\` and **double-click `model-server.bat`** (or run `./model-server.sh` on Linux/macOS). Keep that window open while OpenCode is using the model; close it or press `Ctrl+C` to stop the server.

`model-server.bat` prints the model, URL, config, and vision status, then refuses to start if port 8080 is already listening:

```text
[ERROR] Port 8080 is already in use.
Stop the other server first. Only one model can run at a time.
```

**Only one model can run at a time** because every generated server uses port **8080**. Stop the current server window before starting a different model's `model-server.bat` / `model-server.sh`.

---

## Output files

```text
autotune-out/
├── qwen4-35b-a3b/
│   ├── model-server.bat     # Windows: double-click to start this model
│   ├── README.txt           # quick connection + OpenCode reminder
│   └── report.json          # full benchmark report + final command
├── gemma-4-e4b/
│   ├── model-server.bat
│   ├── README.txt
│   └── report.json
└── logs/
    └── 20261218-153012-final.log
```

On Linux/macOS the launcher is `model-server.sh` (executable). Each model gets its own folder, so switching between models is just opening a different folder and running its server file.

The launcher sets the vendor library path, prints the model/ID/URL/config, and runs `llama-server` with the winning flags. Edit it freely or regenerate it after changing your setup.

---

## Image input

When a matching `mmproj*.gguf` file sits next to the model, vision input is **enabled by default**:

- The benchmark runs with `--mmproj <file> --mmproj-device none`.
- The generated launcher uses the same flags, so the projector stays on CPU: **no extra VRAM and no text-speed penalty**.
- If several `mmproj*.gguf` files exist, the scanner attaches the smallest one.
- To force a text-only server, pass `--no-mmproj` (the launcher then uses `--no-mmproj` when the backend supports it).
- If the backend does not advertise `--mmproj`, the wizard warns and disables image input instead of generating a broken launcher.

You can verify image input in the running server's web UI or by sending an image through the `/v1/chat/completions` endpoint.

---

## OpenCode integration

If you accept the OpenCode prompt (or pass `--add-opencode`), the tool updates the OpenCode config:

- `global`: `~/.config/opencode/opencode.jsonc` (or `opencode.json`)
- `project`: `./opencode.jsonc` in the current directory

It adds or updates:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "local": {
      "name": "Local llama.cpp",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "local"
      },
      "models": {
        "qwen4-35b-a3b": {
          "name": "Qwen4 35B A3B Q4_K_M",
          "limit": { "context": 32768, "output": 16384 },
          "capabilities": {
            "tools": true,
            "reasoning": {
              "supported": true,
              "effort": ["xhigh", "high", "low"],
              "toggle": true
            }
          }
        }
      }
    }
  }
}
```

Details:

- **New or existing model:** if `providers.local.models.<alias>` already exists it is updated in place; otherwise it is added. Other providers, models, headers, and unrelated settings are kept.
- **Reasoning variants come from the model's chat template.** OpenCode turns `capabilities.reasoning` into variants. For the Qwen4 template this produces `#xhigh`, `#high`, `#low`, and `#none` (toggle off). Templates that do not advertise `off`/`none` do not get a toggle.
- **Limits:** `limit.context` is the chosen context length; `limit.output` is `min(16384, max(1024, context / 2))`.
- **JSONC handling:** comments and trailing commas are normalized when saving, so a timestamped backup (`opencode.jsonc.bak-YYYYMMDD-HHMMSS`) is always created first when the file already exists.
- OpenCode V1 configs (`provider`, singular) are rejected with a message instead of being silently rewritten.
- OpenCode reloads the config live; no restart is needed.

Use it:

```bash
opencode run --model local/qwen4-35b-a3b "Refactor this module"
opencode run --model local/qwen4-35b-a3b#xhigh "Design the migration plan"
```

Or pick it in the TUI with `/models`. Start the matching `model-server.bat` (or `model-server.sh`) first; only one model is reachable on port 8080 at a time.

---

## Command line

The Python CLI works everywhere, and `AUTOTUNE.bat` / `AUTOTUNE.sh` pass any flag straight through:

```bash
python autotune.py
```

Or install it as a command:

```bash
pipx install .
llamacpp-autotune
```

or with pip:

```bash
python -m pip install .
python -m llamacpp_autotune
```

> Package name: `llamacpp-autotune` · import name: `llamacpp_autotune` · console command: `llamacpp-autotune`

On Windows use `AUTOTUNE.bat --check` or `AUTOTUNE.bat --list`; on Linux/macOS use `./AUTOTUNE.sh --check` or `./AUTOTUNE.sh --list`.

### Examples

```bash
# Show hardware and exit
python autotune.py --system

# Show backends, CUDA runtimes, and model folders, then exit
python autotune.py --check

# List every discovered GGUF model (numbered, one per line)
python autotune.py --list

# Benchmark a specific model and generate a per-model folder
python autotune.py --model qwen4 --ctx 32768 --alias qwen4-35b-a3b

# Fully non-interactive run + add the model to OpenCode (requires --model)
python autotune.py --yes --model 4 --ctx 32768 --alias qwen4-35b-a3b --add-opencode

# Faster benchmark, fewer runs (useful on small GPUs)
python autotune.py --model qwen4 --quick

# Wider sweep: KV cache type, flash attention, thread counts
python autotune.py --model qwen4 --thorough

# Generate an estimated config and launcher without starting a server
python autotune.py --model qwen4 --ctx 32768 --dry-run

# Text-only server (do not load the image/audio projector)
python autotune.py --model qwen4 --no-mmproj

# Scan an additional model folder
python autotune.py --models-dir "D:\Models\GGUF"

# Repeatable extra server tokens (added to benchmarks AND the launcher)
python autotune.py --model qwen4 \
  --extra-arg=--cpu-range --extra-arg=0-11 \
  --extra-arg=--cpu-range-batch --extra-arg=0-19
```

> When passing a flag as an `--extra-arg` value, use the `--extra-arg=--flag` form so argparse does not treat it as one of its own options. The examples use bash line continuations (`\`); in Windows cmd use `^`.

### Options

| Option | Default | Description |
| --- | --- | --- |
| `TARGET` (positional) | none | Optional `.gguf` file or models folder path (also supports Explorer drag-and-drop). |
| `--model TEXT` | interactive | Model path, name substring, or 1-based list index. Required with `--yes`. |
| `--models-dir PATH` | auto | Extra folder to scan for GGUF files (repeatable). |
| `--backend TEXT` | best detected | `llama-server` path or backend name substring. |
| `--download-runtime` | off | Download and install the latest standalone `llama.cpp` runtime (plus matching `cudart` DLLs when needed). |
| `--runtime-source {official,unsloth}` | `official` | Release source for `--download-runtime` (`ggml-org/llama.cpp` or `unslothai/llama.cpp` portable CUDA/MoE builds). |
| `--runtime-kind {auto,cuda,vulkan,cpu}` | `auto` | Preferred runtime flavor when downloading standalone `llama.cpp`. |
| `--ctx N` | ask (32768) | Context length for benchmark and launcher. |
| `--port N` | `8080` | Port written into the generated launcher (the wizard always uses 8080). |
| `--bench-port N` | `8091` | Preferred benchmark port. `8080` is always excluded and a busy port is skipped automatically. |
| `--alias TEXT` | derived | API model alias, folder name, and OpenCode model ID. |
| `--out DIR` | `autotune-out` | Output folder for per-model folders and logs. |
| `--headroom-mib N` | `512` | Free VRAM required after loading a probe and after benchmarking a candidate. |
| `--max-tokens N` | `160` | Generation tokens per benchmark request (also the warm-up length). |
| `--load-timeout SEC` | `600` | Seconds to wait for model load. |
| `--gpu N` | `0` | GPU index (`CUDA_VISIBLE_DEVICES`). |
| `--quick` | off | Fewer runs and speculative modes. |
| `--thorough` | off | Also test KV f16, flash attention off, thread counts (low & high), `-ub 1024`, `--spec-draft-p-min 0.7`, and `--fit-target 2048` (12+ GiB GPUs). |
| `--extra-arg ARG` | none | Extra server token for every benchmark and launcher (repeatable). |
| `--dry-run` | off | Do not start a server; generate an estimated launcher. |
| `--serve` | off | Start the generated server (with automatic startup warm-up) immediately after tuning. |
| `--force` | off | Benchmark even when the GPU looks busy. |
| `--yes` | off | Non-interactive; requires `--model`. |
| `--add-opencode` | off | Add/update the model in OpenCode without asking. |
| `--no-opencode` | off | Never touch OpenCode config. |
| `--opencode-scope {global,project}` | `global` | Which OpenCode config to edit. |
| `--no-mmproj` | off | Do not load the model's image/audio projector. |
| `--no-cache` | off | Re-read GGUF metadata instead of using the cache. |
| `--no-color` | off | Disable ANSI colors (`NO_COLOR` is also honored). |
| `--list` | off | List models and exit. |
| `--check` | off | Show system/backends/model folders and exit. |
| `--system` | off | Show system info and exit. |
| `--debug` | off | Print tracebacks on errors. |

---

## How it works

```text
 Hardware ──▶ Discover backends ──▶ Scan GGUF models ──▶ Fit N/ngl to VRAM
                                                               │
 Output ◀── OpenCode (optional) ◀── Per-model server folder ◀── Benchmark & validate
```

### 1. Hardware & runtime detection

- Reads GPU details from `nvidia-smi` and CPU/RAM from the OS.
- Searches `~/.lmstudio/extensions/backends` (Windows/Linux/macOS paths) and `PATH` for `llama-server`.
- Reads each LM Studio `backend-manifest.json` to locate the matching vendor library directory (e.g. `win-llama-cuda13-vendor-v1`), so CUDA runtime DLLs load without changing your system `PATH`.
- Probes each runtime family newest-first with `llama-server --help`; the first working build is used.
- Ranking: **CUDA 13 → CUDA 12 → generic CUDA → Vulkan → CPU**.

### 2. Model scan

- Walks LM Studio's model folders, common model folders, `GGUF_DIRS`, and `--models-dir`.
- Groups split files (`model-00001-of-00002.gguf`, …) into one model, sums their sizes and parameter counts.
- Finds a matching `mmproj-*.gguf` projector and ignores projector files as standalone models.
- Reads GGUF metadata and tensor descriptors only — never the tensor data — then caches the result under the user cache directory.
- Parses the chat template for reasoning efforts (e.g. `xhigh, high, low, off`), detects MTP/NextN layers from metadata and tensor names, and detects per-layer token embedding (PLE) tensors such as `per_layer_token_embd`.

### 3. VRAM fit search

For a **MoE model**:

1. Loads once with all experts on CPU as a sanity check and records the free VRAM left behind — that is the budget available for caching experts on the GPU later.
2. Binary-searches `--n-cpu-moe` from `0` to the layer count for the smallest value that loads and leaves at least `--headroom-mib` plus a 256 MiB runtime reserve (CUDA graphs and scratch buffers are allocated on the first requests, after the load-time measurement).
3. Benchmarks that value plus `+1`, `+2`, and `+4` as candidates, then keeps the fastest usable one.

For a **dense model**, it binary-searches the largest `-ngl` that fits and benchmarks it (and a couple of lower values).

VRAM is read from `nvidia-smi` after the model has fully loaded. Out-of-memory failures mean "does not fit" and the search continues; unexpected crashes abort with the server log path.

### 4. Auto-tuning advanced flags (only when supported)

Every advanced flag is emitted **only if the backend's `--help` advertises it** and the model actually has the matching structure:

- **MoE expert cache (`--moe-cache-mib`)** — when the model is MoE, `--n-cpu-moe` is needed (experts do not all fit), and the backend supports the flag, the cache budget is sized from the measured sanity free VRAM:

  ```text
  budget = floor((sanity_free - headroom - 640) / 256) * 256   (minimum 1024 MiB, capped at model size)
  ```

  The tool benchmarks `all experts on CPU + cache` against the static layer split and keeps the cache only if it is faster and still leaves `--headroom-mib` free after benchmarking. If a cache profile fails with OOM or ends up below the headroom (for example once speculative decoding adds its buffers), it retries with a 256 MiB smaller cache.
- **PLE offload (`-ot per_layer_token_embd=CPU -lzm on`)** — only when the GGUF contains PLE tensors and the backend has `--override-tensor` (and `--lazy-mode`); kept only if faster and within headroom.
- **Speculative decoding** — compares `none`, `draft-mtp` with `--spec-draft-n-max 1` and `3` (when the flag exists), `ngram-mod` (with `--spec-ngram-mod-n-match/min/max` only when advertised), and `draft-mtp,ngram-mod`. Models without MTP tensors skip the MTP modes.
- **Lazy mode (`-lzm auto`)** — added to every run when the backend supports it.

If any of these flags is unsupported, it is silently skipped — no error, no broken launcher.

### 5. Benchmarking

- Each run starts a fresh isolated `llama-server` on a free port starting at `--bench-port` (default 8091), waiting for `/health`.
- Sends a fixed coding prompt to `/v1/chat/completions` twice: a full `--max-tokens` warm-up request (so lazy caches, PLE tables and CUDA graphs are warm) and then the measured request (`temperature=0.2`, fixed seed).
- Reads `tok/s` from llama.cpp's `timings.predicted_per_second` (falling back to tokens / elapsed time).
- Measures free VRAM again after the measured request and rejects a candidate that leaves less than `--headroom-mib`.
- When the model has a projector, every run uses `--mmproj ... --mmproj-device none`, matching the generated launcher.
- `--thorough` additionally tests KV `f16`, flash attention off, lower thread count, and lower batch thread count.
- Final validation re-runs the winner twice (once with `--quick`) and reports the faster successful run.
- Every server stdout/stderr is saved to `<out>/logs/`.

### 6. Per-model server folder

```text
autotune-out/
└── qwen4-35b-a3b/
    ├── model-server.bat     # Windows (CRLF, UTF-8, port 8080 check, pauses on exit)
    ├── model-server.sh      # Linux/macOS (chmod +x), generated on those systems
    ├── README.txt           # connection details, one-model notice, OpenCode command
    └── report.json          # full benchmark report + final command
```

---

## Small-VRAM and MoE guidance

The sweep adapts to the GPU it finds; nothing assumes 16 GB.

- **8 GB cards (e.g. RTX 3060 Ti / 4060) with a 30B+ MoE model:** the static `--n-cpu-moe` search works as usual. The expert-cache budget is derived from the free VRAM measured on your card: if the all-CPU load leaves about 6 GiB free, the cache gets roughly 4.5 GiB; if it leaves less than ~2 GiB, the cache test is skipped automatically (the log says so) and the static split is kept.
- **Cache retries:** if speculative decoding buffers or CUDA graphs push a cache profile below `--headroom-mib`, the tool retries 256 MiB smaller and keeps only a profile that still fits.
- **Speculative modes are optional:** `draft-mtp`, `ngram-mod`, and the combination are only tried when the backend supports them and the model has MTP tensors; whichever is fastest and fits wins.
- **Keep context modest on small cards:** 16K–32K leaves far more room for experts or the cache than 128K. The wizard defaults MoE models to 32K for this reason.
- **Use `--quick`** for fewer runs on slow systems, and `--headroom-mib 768` (or more) if other desktop apps use the GPU while the server runs.
- **Non-MoE (dense) models** simply fill as many layers as fit (`-ngl`) and skip all MoE/PLE logic.
- **Unsupported flags never break a run:** every advanced flag is gated on `llama-server --help`, so older llama.cpp builds still work with the core options.

---

## Safety

- **Port 8080 is never used for benchmarks.** The benchmark starts at `--bench-port` (default 8091), skips busy ports, and explicitly avoids 8080. A server already running on 8080 is not touched.
- **Only one model at a time.** Every generated `model-server.bat` / `model-server.sh` uses port 8080 and refuses to start if 8080 is already listening, so two servers cannot silently fight over the same model ID or VRAM.
- **No process is ever killed.** The tool only stops the `llama-server` processes that it started itself.
- **Pre-benchmark checklist + confirmation.** The wizard reminds you to unload LM Studio and close heavy apps, and asks before starting. Busy-GPU, busy-port, and running-inference-process warnings are shown too.
- **Non-interactive mode is strict.** `--yes` aborts if the GPU looks busy unless `--force` is passed.
- **Dry runs are read-only.** `--dry-run` never starts a server and can be run while your GPU is busy or LM Studio is open.
- **Tight configurations are rejected.** Candidates that end below `--headroom-mib` after benchmarking (or OOM with a cache) are retried with more room or discarded.
- **Unknown failures abort.** OOM is treated as "does not fit"; any other server failure stops the search and prints the relevant log file.
- **No GPU?** Dense and MoE models run CPU-only without a VRAM search. It will be slow.

---

## Real-world example

Measured on a development machine with the default automatic sweep:

| Component | |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5060 Ti 16 GB |
| CPU | Intel Core i5-14600KF (14 cores / 20 threads) |
| RAM | 32 GB DDR5 |
| Model | Qwen4-35B-A3B Q4_K_M (33.6 GiB, 41 layers, 256 experts, 8 active, MTP, PLE) |
| Context | 32,768 tokens |
| Backend | LM Studio llama.cpp CUDA 13 (2.86.1) |

The sanity load (all experts on CPU) left 12,245 MiB free, so the expert-cache budget came out at 11,008 MiB. The sweep then measured:

| Stage | Configuration | tok/s | Free VRAM after bench |
| --- | --- | --- | --- |
| Static split | `n-cpu-moe=15` | 61.3 | 824 MiB |
| | `n-cpu-moe=16` | 61.5 | 1201 MiB |
| | `n-cpu-moe=17` | 60.1 | 1750 MiB |
| | `n-cpu-moe=19` | 57.6 | 2618 MiB |
| Expert cache | `n-cpu-moe=41` + `--moe-cache-mib 11008`, no spec | 76.0 | 1388 MiB |
| Speculative (on cache) | `draft-mtp` (`--spec-draft-n-max 1`) | 69.8 | 830 MiB |
| | `draft-mtp` (`--spec-draft-n-max 3`) | 59.1 | 818 MiB |
| | `ngram-mod` | 78.9 | 1388 MiB |
| | `draft-mtp,ngram-mod` (draft 1) | 70.1 | 830 MiB |
| Final validation | `ngram-mod` | 78.0 / 79.3 | 1388 MiB |

The winning configuration was `n-cpu-moe=41 + cache 11008 MiB · ngram-mod · kv q8_0`, about 29% faster than the best static layer split on the same machine. The PLE offload candidate was also tested automatically because the GGUF contains `per_layer_token_embd` tensors, but it did not beat the cache profile in this run.

In a second run on the same machine, the sanity load left 12,544 MiB free (11,264 MiB cache budget) and PLE offload won: `n-cpu-moe=41 + cache 11264 MiB · draft-mtp,ngram-mod (draft 1) · PLE→CPU · lazy on` validated at 85.9 and 89.8 tok/s with 521–576 MiB free VRAM. Both outcomes are valid — the sweep measures each candidate on your hardware instead of guessing.

Run-to-run variance on this desktop was around ±2–5 tok/s (and noticeably worse on cold first runs — which is why the benchmark warms up with a full-length request before measuring). Always benchmark on your own machine.

Extra flags are passed to every benchmark and to the launcher, so hardware-specific options (CPU pinning, reasoning format, etc.) can be pinned alongside the automatic sweep:

```bat
AUTOTUNE.bat --model qwen4 --ctx 32768 --alias qwen4-35b-a3b ^
  --extra-arg=--cpu-range --extra-arg=0-11 ^
  --extra-arg=--cpu-range-batch --extra-arg=0-19 ^
  --extra-arg=--reasoning-format --extra-arg=deepseek ^
  --extra-arg=--reasoning-effort --extra-arg=xhigh
```

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `Python 3.9 or newer was not found` | Install Python from python.org or run `winget install -e --id Python.Python.3.12` (Windows), or use your package manager (Linux/macOS), then run `AUTOTUNE.bat` / `./AUTOTUNE.sh` again. |
| `./AUTOTUNE.sh: Permission denied` | Run `chmod +x AUTOTUNE.sh` once, then `./AUTOTUNE.sh`. |
| `No llama-server found` | Accept the interactive prompt to auto-download standalone `llama.cpp`, re-run with `--download-runtime`, install LM Studio, or set `LLAMA_SERVER=/path/to/llama-server` / pass `--backend`. |
| Backends listed as `broken` | Run with `--download-runtime` for a self-contained official build, or open LM Studio once so its vendor runtime completes. Try `--backend cuda12`. |
| `Port 8080 is already in use` | Stop the other `model-server.bat` / `model-server.sh` window or any server using 8080. Only one model can run at a time. |
| `This llama-server build does not support --n-cpu-moe` | Use a newer llama.cpp or LM Studio runtime. |
| `Refusing to benchmark while the GPU is busy` | Stop the running server/GPU apps and retry, or pass `--force` (may OOM or skew results). |
| `nvidia-smi did not report free VRAM` | Make sure `nvidia-smi` works in the same terminal; update/reinstall the NVIDIA driver. |
| `No GGUF model folders found` | Pass `--models-dir PATH` or set `GGUF_DIRS="D:\Models;E:\More"` (`:`-separated on Linux/macOS). |
| `not enough free VRAM for a useful expert cache` | Normal on small GPUs; the tool keeps the static `--n-cpu-moe` split. Lower the context or close GPU apps to free more VRAM. |
| `No configuration produced a successful benchmark` | Something else is using VRAM or `--headroom-mib` is too strict. Unload LM Studio, close GPU apps, or try `--headroom-mib 256`. |
| `server failed while probing ...` with a log path | Read the log in `autotune-out/logs/`; it usually shows a missing runtime library or an unsupported flag. |
| Image input is off | Check that an `mmproj*.gguf` file is next to the model and that the backend advertises `--mmproj`. Run with `--no-mmproj` only when you genuinely want text-only. |
| OpenCode does not show the model | Check that the matching `model-server.bat` / `model-server.sh` is running, the provider/model ID matches (`local/<alias>`), and the port matches `baseURL` (8080). A `.bak-*` backup exists next to the config after edits. |
| Model chat fails after editing the template | Re-run without `--no-opencode` to re-read the GGUF template, or remove the model entry from `opencode.jsonc`. |

---

## Code signing policy

Free code signing provided by [SignPath.io](https://signpath.io), certificate by [SignPath Foundation](https://signpath.org).

### Team roles

- **Committers & Authors:** [@sajjadmosaheb](https://github.com/sajjadmosaheb)
- **Reviewers:** [@sajjadmosaheb](https://github.com/sajjadmosaheb)
- **Approvers:** [@sajjadmosaheb](https://github.com/sajjadmosaheb)

All release artifacts are built automatically from tagged commits by GitHub Actions (`.github/workflows/release.yml`) with MFA enforced on maintainer accounts. See [SECURITY.md](SECURITY.md) for the full security policy.

### Privacy policy

`llamacpp-autotune` runs locally and **never** collects telemetry, analytics, or private user data. Network requests only occur if you explicitly choose to download the official `llama.cpp` runtime from GitHub Releases (`--download-runtime` or interactive confirmation).

### Verifying downloads

Every GitHub Release ships with `SHA256SUMS.txt` and SLSA / Sigstore build provenance attestations. Verify any downloaded file with:

```bash
gh attestation verify llamacpp-autotune-windows-x64.zip -R sajjadmosaheb/llamacpp-autotune
```

---

## Development

```bash
# Run the test-suite (136 unit tests, no GPU/server required)
python -m unittest discover -s tests -t . -v

# Byte-compile everything
python -m compileall -q llamacpp_autotune tests packaging

# Build a portable Windows zip bundle (requires PyInstaller at build time)
pip install pyinstaller
python packaging/build_exe.py --mode onedir --zip

# Generate winget manifests for a GitHub Release
python packaging/generate_winget.py --version 0.3.1 --sha256 <SHA256>

# Smoke-test the full pipeline without starting a server
python autotune.py --model 1 --dry-run --yes --no-opencode --no-color
```

Project layout:

```text
llamacpp-autotune/
├── AUTOTUNE.bat          # Windows double-click entry point
├── AUTOTUNE.sh           # Linux/macOS entry point
├── autotune.py           # direct Python entry point
├── SECURITY.md           # security, privacy, and code signing policy
├── pyproject.toml
├── packaging/
│   ├── build_exe.py      # PyInstaller standalone / portable zip builder (with Windows VERSIONINFO)
│   └── generate_winget.py # winget manifest generator
├── llamacpp_autotune/
│   ├── cli.py            # argparse entry point, interactive flow, preflight, OpenCode prompt
│   ├── config.py         # persistent remembered model folders (config.json)
│   ├── runtime.py        # official llama.cpp + cudart standalone auto-downloader
│   ├── sysinfo.py        # CPU/GPU/RAM/CUDA detection
│   ├── discover.py       # llama-server backends, LM Studio configs, quick/deep model scan
│   ├── gguf.py           # dependency-free GGUF metadata reader (MTP, PLE detection)
│   ├── models.py         # model scanning, shard grouping, metadata cache
│   ├── args.py           # server flags, run configs, command construction
│   ├── bench.py          # fit search, expert-cache sizing, PLE/spec sweeps, benchmarking
│   ├── launcher.py       # per-model .bat / .sh, README.txt, report.json
│   ├── opencode.py       # JSONC parsing and OpenCode V2 config merge
│   ├── ui.py             # terminal colors, ASCII fallback, folder picker, tables, progress
│   └── util.py           # shared helpers
└── tests/
```

The test-suite uses synthetic GGUF files and temporary configs, so it runs without a GPU or model. GitHub Actions runs it on Ubuntu (Python 3.9 and 3.14), Windows, and macOS.

Pull requests and bug reports are welcome. Please include the output of `AUTOTUNE.bat --check` (or `./AUTOTUNE.sh --check`) and the relevant log from `autotune-out/logs/`.

---

## License

[MIT](LICENSE)

`llamacpp-autotune` is an independent project and is not affiliated with llama.cpp, LM Studio, Qwen, or OpenCode.
