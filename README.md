# llamacpp-autotune

**Find the fastest llama.cpp server settings for your hardware — automatically.**

`llamacpp-autotune` scans your GGUF models, detects your llama.cpp/LM Studio runtimes, measures real generation speed, and generates a ready-to-run per-model server folder (`.bat` on Windows, `.sh` on Linux/macOS) plus an optional [OpenCode](https://opencode.ai) provider entry.

No dependencies. Python 3.9+ standard library only.

```text
╭──────────────────────────────────────────────────────────────────╮
│  llama.cpp AUTOTUNE  v0.1.0                                      │
│  find the fastest local inference config for your hardware       │
╰──────────────────────────────────────────────────────────────────╯
```

---

## Why

Local llama.cpp performance depends on flags that are specific to **your** model, VRAM, and context length:

- **MoE models** (Qwen-MoE, DeepSeek, gpt-oss, …) do not fit fully in consumer VRAM. `--n-cpu-moe N` moves the first `N` layers' experts to CPU RAM, but the sweet spot between speed and fit is different for every model and GPU. Guessing is slow; measuring every value by hand is slower.
- **Speculative decoding** can add 5–15% throughput on models with MTP/NextN heads, or win nothing depending on the model.
- **VRAM headroom** matters: a configuration that "just fits" can crash once a long prompt or another app needs memory.
- **Launchers** need the right backend, vendor DLL directory, flags, and quoting — easy to get wrong.
- **Image input** needs the matching `mmproj` projector; keeping it on CPU costs no VRAM and no text speed.

This tool automates the whole loop: detect → scan → fit → benchmark → pick the winner → generate a per-model server folder.

---

## Features

- **Double-click UX (Windows)** — `AUTOTUNE.bat` checks Python, shows your hardware, lists GGUF models numbered one per line, asks which model to build a server for, confirms LM Studio is empty, benchmarks, and asks whether to add the model to OpenCode.
- **Hardware detection** — OS, CPU, RAM, NVIDIA GPU name/VRAM/driver, CUDA version.
- **Backend discovery** — finds `llama-server` from LM Studio runtimes and standalone installs; ranks CUDA 13 → CUDA 12 → generic CUDA → Vulkan → CPU; probes each binary with `--help`; wires up LM Studio's vendor DLL folders automatically.
- **GGUF scanner** — native metadata reader (does not load tensor data); lists architecture, quantization, layer/expert counts, trained context, MTP/NextN support, chat-template reasoning efforts, and matching `mmproj` projectors; groups split shards; caches results.
- **VRAM fit search** — binary-searches the smallest fitting `--n-cpu-moe` (MoE) or largest fitting `-ngl` (dense) while keeping configurable VRAM headroom.
- **Real benchmark** — starts an isolated `llama-server`, sends actual `/v1/chat/completions` requests, reads generation speed from server timings, validates the winner with repeated runs, and keeps every log.
- **Speculative decoding sweep** — tests `none`, `draft-mtp` (when MTP tensors exist), `ngram-mod`, and the combination when supported by the backend.
- **Optional thorough mode** — also tests KV cache type, flash attention, and thread counts.
- **Per-model server folder** — `autotune-out/<alias>/model-server.bat` (CRLF, UTF-8, pauses on exit, refuses to start if port 8080 is already in use), `README.txt`, and `report.json`.
- **Image input on by default** — when an `mmproj*.gguf` sits next to the model, the launcher loads it with `--mmproj-device none` (CPU): no extra VRAM and no text-speed penalty. Disable with `--no-mmproj`.
- **OpenCode integration** — adds or updates a V2 `providers.local` entry, model limits, tool support, and reasoning variants derived from the model's chat template; JSONC-aware with automatic backups.
- **Safety first** — never uses port 8080 for benchmarks, never kills processes, explains what to unload before testing, detects busy GPUs/servers, and supports a fully offline `--dry-run`.

---

## Requirements

| | |
| --- | --- |
| Python | 3.9 or newer (3.10+ recommended) |
| OS | Windows 10/11, Linux, macOS |
| Runtime | A `llama-server` binary: open/install [LM Studio](https://lmstudio.ai) once so it downloads a runtime, or install [llama.cpp](https://github.com/ggml-org/llama.cpp) |
| Models | One or more `.gguf` files (LM Studio's model folders are scanned automatically) |
| GPU | Optional but recommended: NVIDIA GPU with a working `nvidia-smi` (used to measure free VRAM) |

The tool is optimized for single-user NVIDIA desktop systems (e.g. RTX 3060/4060 Ti/5060 Ti 16 GB, RTX 3090/4090). CPU-only inference works as a fallback, but is much slower.

---

## Quick start (Windows)

1. Download or clone this repository.
2. **Double-click `AUTOTUNE.bat`** in the repository folder.

`AUTOTUNE.bat` finds Python 3.9+ (`py -3` or `python`), checks `autotune.py` is next to it, and keeps the window open for you. If Python is missing it prints the install link and a `winget` command.

### What the wizard asks

1. **System** — detected CPU, RAM, GPU, VRAM, CUDA (shown automatically).
2. **Models** — discovers llama.cpp runtimes and lists every GGUF model, numbered one per line:

   ```text
    1) BERT  ·  F16  ·  44 MiB  ·  23M  ·  dense  ·  ctx 512
    2) Gemma 4 E4B  ·  Q4_K_M  ·  5.0 GiB  ·  7.5B  ·  dense  ·  ctx 128K  ·  vision
    3) Gemma 4 12B  ·  Q4_0  ·  6.5 GiB  ·  11.9B  ·  dense  ·  ctx 256K  ·  vision
    4) Qwen4-35B-A3B  ·  Q4_K_M  ·  33.6 GiB  ·  56.4B  ·  MoE 256x8  ·  ctx 1.0M  ·  MTP  ·  vision
   ```

3. **Which model?** — type its number.
4. **Model details** — path, architecture, layers, context, MTP, projector.
5. **Context length** — choose 8K / 16K / 32K / 64K / 128K (within the model's trained limit) or a custom value. 32K is the default for MoE models.
6. **Before the benchmark** — the tool reminds you to:
   - eject/unload every model in LM Studio,
   - close games, renders, OBS, and other GPU-heavy apps,
   - leave the machine idle during the test.

   Then it asks for confirmation. It also warns if a GPU process, another `llama-server`, or low free VRAM is detected.
7. **Benchmark sweep** — fit search, candidate runs, speculative decoding modes, optional thorough mode, and final validation.
8. **OpenCode** — asks whether to add the model to `opencode.jsonc` as a local llama.cpp server model (`local/<alias>`). If the model already exists it is updated; otherwise it is added.
9. **Done** — prints the winning configuration and the path to the per-model server folder.

```text
  ◆ done · your fastest configuration
  ────────────────────────────────────────────────────────────────────
  Model          Qwen4-35B-A3B · Q4_K_M
  Best config    n-cpu-moe=17 · draft-mtp · kv q8_0
  Speed          61.6 tok/s
  Context        32,768 tokens
  Threads        10 / 16
  VRAM free      1306 MiB
  Image input    on (projector on CPU)
  Server folder  autotune-out\qwen4-35b-a3b
  Launcher       autotune-out\qwen4-35b-a3b\model-server.bat
  Report         autotune-out\qwen4-35b-a3b\report.json

  Start the server by double-clicking model-server.bat.
  Then connect with:
    Base URL : http://127.0.0.1:8080/v1
    API key  : local (anything)
    Model    : qwen4-35b-a3b

  ! Only one model can run at a time on port 8080.
  Stop the current server window before starting another model.
```

### Start the server

Open `autotune-out\<alias>\` and **double-click `model-server.bat`**. Keep that window open while OpenCode is using the model; close it or press `Ctrl+C` to stop the server.

`model-server.bat` prints the model, URL, config, and vision status, then refuses to start if port 8080 is already listening:

```text
[ERROR] Port 8080 is already in use.
Stop the other server first. Only one model can run at a time.
```

**Only one model can run at a time** because every generated server uses port **8080**. Stop the current server window before starting a different model's `model-server.bat`.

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

Or pick it in the TUI with `/models`. Start the matching `model-server.bat` first; only one model is reachable on port 8080 at a time.

---

## Command line

The Python CLI remains available for Linux/macOS and advanced users:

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

On Windows you can also run `AUTOTUNE.bat --check` or pass any flag through it (`AUTOTUNE.bat --list`).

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

# Faster benchmark, fewer runs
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
| `--model TEXT` | interactive | Model path, name substring, or 1-based list index. Required with `--yes`. |
| `--models-dir PATH` | auto | Extra folder to scan for GGUF files (repeatable). |
| `--backend TEXT` | best detected | `llama-server` path or backend name substring. |
| `--ctx N` | ask (32768) | Context length for benchmark and launcher. |
| `--port N` | `8080` | Port written into the generated launcher (the `.bat` wizard always uses 8080). |
| `--bench-port N` | `8091` | Preferred benchmark port. `8080` is always excluded and a busy port is skipped automatically. |
| `--alias TEXT` | derived | API model alias, folder name, and OpenCode model ID. |
| `--out DIR` | `autotune-out` | Output folder for per-model folders and logs. |
| `--headroom-mib N` | `512` | Free VRAM required after loading a probe. |
| `--max-tokens N` | `160` | Generation tokens per benchmark request. |
| `--load-timeout SEC` | `600` | Seconds to wait for model load. |
| `--gpu N` | `0` | GPU index (`CUDA_VISIBLE_DEVICES`). |
| `--quick` | off | Fewer runs and speculative modes. |
| `--thorough` | off | Also test KV f16, flash attention off, and lower thread counts. |
| `--extra-arg ARG` | none | Extra server token for every benchmark and launcher (repeatable). |
| `--dry-run` | off | Do not start a server; generate an estimated launcher. |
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
- Parses the chat template for reasoning efforts (e.g. `xhigh, high, low, off`) and detects MTP/NextN layers from metadata and tensor names.

### 3. VRAM fit search

For a **MoE model**:

1. Loads once with all experts on CPU as a sanity check.
2. Binary-searches `--n-cpu-moe` from `0` to the layer count for the smallest value that loads and leaves at least `--headroom-mib` free VRAM.
3. Benchmarks that value plus `+1`, `+2`, and `+4` as candidates, then keeps the fastest.

For a **dense model**, it binary-searches the largest `-ngl` that fits and benchmarks it (and a couple of lower values).

VRAM is read from `nvidia-smi` after the model has fully loaded. Out-of-memory failures mean "does not fit" and the search continues; unexpected crashes abort with the server log path.

### 4. Benchmarking

- Each run starts a fresh isolated `llama-server` on a free port starting at `--bench-port` (default 8091), waiting for `/health`.
- Sends a fixed coding prompt to `/v1/chat/completions` (8-token warm-up, then `--max-tokens` tokens, `temperature=0.2`, fixed seed).
- Reads `tok/s` from llama.cpp's `timings.predicted_per_second` (falling back to tokens / elapsed time).
- When the model has a projector, every run uses `--mmproj ... --mmproj-device none`, matching the generated launcher.
- Compares speculative modes: no spec, `draft-mtp` (adds `--spec-draft-n-max 3`), `ngram-mod`, and `draft-mtp,ngram-mod` — only for flags the backend actually advertises.
- `--thorough` additionally tests KV `f16`, flash attention off, lower thread count, and lower batch thread count.
- Final validation re-runs the winner twice (once with `--quick`) and reports the faster successful run.
- Every server stdout/stderr is saved to `<out>/logs/`.

### 5. Per-model server folder

```text
autotune-out/
└── qwen4-35b-a3b/
    ├── model-server.bat     # Windows (CRLF, UTF-8, port 8080 check, pauses on exit)
    ├── model-server.sh      # Linux/macOS (chmod +x), generated on those systems
    ├── README.txt           # connection details, one-model notice, OpenCode command
    └── report.json          # full benchmark report + final command
```

---

## Safety

- **Port 8080 is never used for benchmarks.** The benchmark starts at `--bench-port` (default 8091), skips busy ports, and explicitly avoids 8080. A server already running on 8080 is not touched.
- **Only one model at a time.** Every generated `model-server.bat` uses port 8080 and refuses to start if 8080 is already listening, so two servers cannot silently fight over the same model ID or VRAM.
- **No process is ever killed.** The tool only stops the `llama-server` processes that it started itself.
- **Pre-benchmark checklist + confirmation.** The wizard reminds you to unload LM Studio and close heavy apps, and asks before starting. Busy-GPU, busy-port, and running-inference-process warnings are shown too.
- **Non-interactive mode is strict.** `--yes` aborts if the GPU looks busy unless `--force` is passed.
- **Dry runs are read-only.** `--dry-run` never starts a server and can be run while your GPU is busy or LM Studio is open.
- **Unknown failures abort.** OOM is treated as "does not fit"; any other server failure stops the search and prints the relevant log file.
- **No GPU?** Dense and MoE models run CPU-only without a VRAM search. It will be slow.

---

## Real-world example

Measured on a development machine:

| Component | |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5060 Ti 16 GB |
| CPU | Intel Core i5-14600KF (14 cores / 20 threads) |
| RAM | 32 GB DDR5 |
| Model | Qwen4-35B-A3B Q4_K_M (33.6 GiB, 41 layers, 256 experts, 8 active, MTP) |
| Context | 32,768 tokens |
| Backend | LM Studio llama.cpp CUDA 13 (2.86.1) |

An early `--n-cpu-moe` sweep (draft-mtp, q8_0 KV, representative points):

| `--n-cpu-moe` | Generation speed |
| --- | --- |
| 8 | 10.5 tok/s |
| 12 | 27.9 tok/s |
| 14 | 53.1 tok/s |
| 15 | 62.9 tok/s |
| 16 | 61.9 tok/s |
| 17 | 61.6 tok/s |
| 18 | 58.5 tok/s |
| 20 | 48.6 tok/s |
| 41 | 39.3 tok/s |

Speculative mode comparison at `n-cpu-moe=16`:

| Mode | Speed |
| --- | --- |
| none | 62.1 tok/s |
| `draft-mtp` | 65.7 tok/s |
| `ngram-mod` | 61.6 tok/s |
| `draft-mtp,ngram-mod` | 63.0 tok/s |

The tool picks the fastest tested candidate and validates it twice. Extra flags are passed to every benchmark and to the launcher, so hardware-specific options (CPU pinning, reasoning format, advanced MoE flags) can be pinned alongside the automatic sweep:

```bat
AUTOTUNE.bat --model qwen4 --ctx 32768 --alias qwen4-35b-a3b ^
  --extra-arg=--cpu-range --extra-arg=0-11 ^
  --extra-arg=--cpu-range-batch --extra-arg=0-19 ^
  --extra-arg=--reasoning-format --extra-arg=deepseek ^
  --extra-arg=--reasoning-effort --extra-arg=xhigh
```

Later manual tuning on the same machine with a large MoE cache, PLE offload, and `--spec-draft-n-max 1` reached roughly 83–87 tok/s; edit the generated `model-server.bat` or pass those flags with `--extra-arg` if you want to experiment beyond the default sweep.

Expect ±2 tok/s run-to-run variance from background activity and thermals. Always benchmark on your own machine.

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `Python 3.9 or newer was not found` | Install Python from python.org or run `winget install -e --id Python.Python.3.12`, then double-click `AUTOTUNE.bat` again. |
| `No llama-server found` | Open LM Studio once so it downloads a runtime, install llama.cpp, or set `LLAMA_SERVER=/path/to/llama-server` / pass `--backend`. |
| Backends listed as `broken` | Open LM Studio once so the vendor runtime completes. Inspect the error in parentheses. Try `--backend cuda12`. |
| `Port 8080 is already in use` | Stop the other `model-server.bat` window or any server using 8080. Only one model can run at a time. |
| `This llama-server build does not support --n-cpu-moe` | Use a newer llama.cpp or LM Studio runtime. |
| `Refusing to benchmark while the GPU is busy` | Stop the running server/GPU apps and retry, or pass `--force` (may OOM or skew results). |
| `nvidia-smi did not report free VRAM` | Make sure `nvidia-smi` works in the same terminal; update/reinstall the NVIDIA driver. |
| `No GGUF model folders found` | Pass `--models-dir PATH` or set `GGUF_DIRS="D:\Models;E:\More"`. |
| Image input is off | Check that an `mmproj*.gguf` file is next to the model and that the backend advertises `--mmproj`. Run with `--no-mmproj` only when you genuinely want text-only. |
| OpenCode does not show the model | Check that the matching `model-server.bat` is running, the provider/model ID matches (`local/<alias>`), and the port matches `baseURL` (8080). A `.bak-*` backup exists next to the config after edits. |
| Model chat fails after editing the template | Re-run without `--no-opencode` to re-read the GGUF template, or remove the model entry from `opencode.jsonc`. |

---

## Development

```bash
# Run the test-suite (72 unit tests, no GPU/server required)
python -m unittest discover -s tests -t . -v

# Byte-compile everything
python -m compileall -q llamacpp_autotune tests
```

Project layout:

```text
llamacpp-autotune/
├── AUTOTUNE.bat          # Windows double-click entry point
├── autotune.py           # direct Python entry point
├── pyproject.toml
├── llamacpp_autotune/
│   ├── cli.py            # argparse entry point, interactive flow, preflight, OpenCode prompt
│   ├── sysinfo.py        # CPU/GPU/RAM/CUDA detection
│   ├── discover.py       # llama-server backends, vendor libs, model folders
│   ├── gguf.py           # dependency-free GGUF metadata reader
│   ├── models.py         # model scanning, shard grouping, metadata cache
│   ├── args.py           # server flags, run configs, command construction
│   ├── bench.py          # fit search, server session, benchmark orchestration
│   ├── launcher.py       # per-model .bat / .sh, README.txt, report.json
│   ├── opencode.py       # JSONC parsing and OpenCode V2 config merge
│   ├── ui.py             # terminal colors, tables, menus, progress
│   └── util.py           # shared helpers
└── tests/
```

The test-suite uses synthetic GGUF files and temporary configs, so it runs without a GPU or model. GitHub Actions runs it on Ubuntu, Windows, and macOS.

Pull requests and bug reports are welcome. Please include the output of `AUTOTUNE.bat --check` (or `python autotune.py --check`) and the relevant log from `autotune-out/logs/`.

---

## License

[MIT](LICENSE)

`llamacpp-autotune` is an independent project and is not affiliated with llama.cpp, LM Studio, Qwen, or OpenCode.
