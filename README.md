# llamacpp-autotune

**Find the fastest llama.cpp server settings for your hardware — automatically.**

`llamacpp-autotune` scans your GGUF models, detects your llama.cpp/LM Studio runtimes, measures real generation speed, and generates a ready-to-run launcher (`.bat` on Windows, `.sh` on Linux/macOS) plus an optional [OpenCode](https://opencode.ai) provider entry.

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

This tool automates the whole loop: detect → scan → fit → benchmark → pick the winner → generate launchers.

---

## Features

- **Hardware detection** — OS, CPU, RAM, NVIDIA GPU name/VRAM/driver, CUDA version.
- **Backend discovery** — finds `llama-server` from LM Studio runtimes and standalone installs; ranks CUDA 13 → CUDA 12 → generic CUDA → Vulkan → CPU; probes each binary with `--help`; wires up LM Studio's vendor DLL folders automatically.
- **GGUF scanner** — native metadata reader (does not load tensor data); lists architecture, quantization, layer/expert counts, trained context, MTP/NextN support, and chat-template reasoning efforts; groups split shards; attaches matching `mmproj` projectors; caches results.
- **VRAM fit search** — binary-searches the smallest fitting `--n-cpu-moe` (MoE) or largest fitting `-ngl` (dense) while keeping a configurable VRAM headroom.
- **Real benchmark** — starts an isolated `llama-server`, sends actual `/v1/chat/completions` requests, reads generation speed from server timings, validates the winner with repeated runs, and keeps every log.
- **Speculative decoding sweep** — tests `none`, `draft-mtp` (when MTP tensors exist), `ngram-mod`, and the combination when supported by the backend.
- **Optional thorough mode** — also tests KV cache type, flash attention, and thread counts.
- **Launcher generation** — `.bat` (CRLF, `chcp 65001`, pauses on exit) or `.sh` (executable, POSIX-safe), with backend path, vendor library path, escaped arguments, and a JSON report.
- **OpenCode integration** — adds a V2 `providers.local` entry, model limits, tool support, and reasoning variants derived from the model's chat template; JSONC-aware with automatic backups.
- **Safety first** — never uses port 8080 for benchmarks, never kills processes, detects busy GPUs/servers and refuses to benchmark unless you confirm or pass `--force`, and supports a fully offline `--dry-run`.

---

## Requirements

| | |
| --- | --- |
| Python | 3.9 or newer (3.10+ recommended) |
| OS | Windows 10/11, Linux, macOS |
| Runtime | A `llama-server` binary: install/run [LM Studio](https://lmstudio.ai) once so it downloads a runtime, or install [llama.cpp](https://github.com/ggml-org/llama.cpp) |
| Models | One or more `.gguf` files |
| GPU | Optional but recommended: NVIDIA GPU with a working `nvidia-smi` (used to measure free VRAM) |

The tool is optimized for single-user NVIDIA desktop systems (e.g. RTX 3060/4060 Ti/5060 Ti 16 GB, RTX 3090/4090). CPU-only inference works as a fallback, but is much slower.

---

## Installation

### Run from source (no install)

```bash
git clone https://github.com/YOUR_NAME/llamacpp-autotune.git
cd llamacpp-autotune
python autotune.py
```

### Install as a command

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

---

## Quick start

> **Stop any running llama-server (for example on port 8080) before a real benchmark.** The benchmark needs the whole GPU. `llamacpp-autotune` will detect a busy GPU and ask for confirmation; with `--yes` it aborts safely.

```bash
python autotune.py
```

The terminal menu walks through:

1. **System** — detected CPU, RAM, GPU, VRAM, CUDA.
2. **llama.cpp & models** — discovered backends and all GGUF models in your model folders.
3. **Select a model** — numbered list (paginated with `n` / `p`).
4. **Context length** — 8K / 16K / 32K / 64K (up to the model's trained limit) or a custom value.
5. **Benchmark** — fit search, candidates, speculative modes, final validation.
6. **Output** — launcher, JSON report, optional OpenCode setup.

Example model list:

```text
  #  Model                         Quant       Size  Params  Layers  MoE     Ctx  MTP
  ─  ────────────────────────────  ──────  ────────  ──────  ──────  ─────  ────  ───
  1  Gemma 4 E4B                   Q4_K_M   5.0 GiB    7.5B      42  -      128K  -
  2  Qwen4-35B-A3B                 Q4_K_M  33.6 GiB   56.4B      41  256x8  1.0M  yes
```

After the benchmark finishes:

```text
  ◆ done · your fastest configuration
  ────────────────────────────────────────────────────────────────────
  Model        Qwen4-35B-A3B · Q4_K_M
  Best config  n-cpu-moe=17 · draft-mtp · kv q8_0
  Speed        61.6 tok/s
  Context      32,768 tokens
  Threads      10 / 16
  VRAM free    1306 MiB
  Launcher     autotune-out\launchers\run-qwen4-35b-a3b.bat
  Report       autotune-out\configs\qwen4-35b-a3b.json
```

Then double-click the `.bat` (or run the `.sh`) and point your client at:

```text
Base URL : http://127.0.0.1:8080/v1
API key  : local (anything)
Model    : qwen4-35b-a3b
```

---

## Usage examples

```bash
# Show hardware and exit
python autotune.py --system

# Show backends, CUDA runtimes, and model folders, then exit
python autotune.py --check

# List every discovered GGUF model (grouped shards, projector files skipped)
python autotune.py --list

# Benchmark a specific model and generate a launcher with a custom alias
python autotune.py --model qwen4 --ctx 32768 --alias qwen4-35b-a3b

# Fully non-interactive run + add the model to OpenCode (requires --model)
python autotune.py --yes --model 4 --ctx 32768 --alias qwen4-35b-a3b --add-opencode

# Faster benchmark, fewer runs
python autotune.py --model qwen4 --quick

# Wider sweep: KV cache type, flash attention, thread counts
python autotune.py --model qwen4 --thorough

# Generate an estimated config and launcher without starting a server
python autotune.py --model qwen4 --ctx 32768 --dry-run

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
| `--port N` | `8080` | Port written into the generated launcher. |
| `--bench-port N` | `8091` | Preferred benchmark port. `8080` is always excluded. |
| `--alias TEXT` | derived | API model alias and OpenCode model ID. |
| `--out DIR` | `autotune-out` | Output folder for launchers, configs, and logs. |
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
 Output ◀── OpenCode (optional) ◀── Launchers + JSON ◀── Benchmark & validate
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

- Each run starts a fresh isolated `llama-server` on a free port starting at `--bench-port`, waiting for `/health`.
- Sends a fixed coding prompt to `/v1/chat/completions` (8-token warm-up, then `--max-tokens` tokens, `temperature=0.2`, fixed seed).
- Reads `tok/s` from llama.cpp's `timings.predicted_per_second` (falling back to tokens / elapsed time).
- Compares speculative modes: no spec, `draft-mtp` (adds `--spec-draft-n-max 3`), `ngram-mod`, and `draft-mtp,ngram-mod` — only for flags the backend actually advertises.
- `--thorough` additionally tests KV `f16`, flash attention off, lower thread count, and lower batch thread count.
- Final validation re-runs the winner twice (once with `--quick`) and reports the faster successful run.
- Every server stdout/stderr is saved to `<out>/logs/`.

### 5. Output files

```text
autotune-out/
├── launchers/
│   ├── run-qwen4-35b-a3b.bat     # Windows (CRLF, pauses on exit)
│   └── run-qwen4-35b-a3b.sh      # Linux/macOS (chmod +x)
├── configs/
│   └── qwen4-35b-a3b.json        # full benchmark report + final command
└── logs/
    └── 20261217-153012-final.log
```

The launcher sets the vendor library path, prints the model/URL/config, and `exec`s `llama-server` with the winning flags. Edit it freely or regenerate it after changing your setup.

Only the launcher for the current OS is generated by default; code for both formats is included and unit-tested.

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
          "name": "Qwen4-35B-A3B Q4_K_M",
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

- **Reasoning variants come from the model's chat template.** OpenCode turns `capabilities.reasoning` into variants. For the Qwen4 template this produces `#xhigh`, `#high`, `#low`, and `#none` (toggle off). The template does **not** support `max`; llama-server rejects it with `Unexpected reasoning effort`.
- Existing providers, models, headers, and unrelated settings are kept. An existing `local` provider is reused; if its `baseURL` points somewhere else, the tool keeps it and prints a warning.
- **JSONC handling:** comments and trailing commas are stripped when saving, so a timestamped backup (`opencode.jsonc.bak-YYYYMMDD-HHMMSS`) is always created first when the file already exists.
- OpenCode V1 configs (`provider`, singular) are rejected with a message instead of being silently rewritten.

Use it:

```bash
opencode run --model local/qwen4-35b-a3b "Refactor this module"
opencode run --model local/qwen4-35b-a3b#xhigh "Design the migration plan"
```

Or pick it in the TUI with `/models`.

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

`--n-cpu-moe` sweep (draft-mtp, q8_0 KV, representative points):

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

The final default is **`n-cpu-moe=17`, `draft-mtp`, q8_0 KV, flash attention on, 10/16 threads**, with the tuned pinning passed as extra args:

```bat
python autotune.py --model qwen4 --ctx 32768 --alias qwen4-35b-a3b ^
  --extra-arg=--cpu-range --extra-arg=0-11 ^
  --extra-arg=--cpu-range-batch --extra-arg=0-19 ^
  --extra-arg=--reasoning-format --extra-arg=deepseek ^
  --extra-arg=--reasoning-effort --extra-arg=high
```

Why 17 instead of 16 when speeds are within noise? `n-cpu-moe=17` leaves roughly **1.3 GiB** of free VRAM versus **0.8 GiB** at 16, giving long agentic sessions and desktop apps more breathing room.

Expect ±2 tok/s run-to-run variance from background activity and thermals. Always benchmark on your own machine.

---

## Safety

- **Port 8080 is never used for benchmarks.** The benchmark starts at `--bench-port` (default 8091) and picks a free port while explicitly avoiding 8080. Your existing server on 8080 is not touched.
- **No process is ever killed.** The tool only stops the `llama-server` processes that it started itself.
- **Busy environment check.** If free VRAM is low, another `llama-server`/`llama-cli`/`ollama`/`koboldcpp`/`vllm` process is found, a GPU compute app is using memory, or port 8080 is occupied, the tool warns and asks before benchmarking. Non-interactive mode (`--yes`) aborts unless `--force` is passed.
- **Dry runs are read-only.** `--dry-run` never starts a server and can be run while your GPU is busy.
- **Unknown failures abort.** OOM is treated as "does not fit"; any other server failure stops the search and prints the relevant log file.
- **No GPU?** Dense and MoE models run CPU-only without a VRAM search. It will be slow.

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `No llama-server found` | Open LM Studio once so it downloads a runtime, install llama.cpp, or set `LLAMA_SERVER=/path/to/llama-server` / pass `--backend`. |
| Backends listed as `broken` | Open LM Studio once so the vendor runtime completes. Inspect the error in parentheses. Try `--backend cuda12`. |
| `This llama-server build does not support --n-cpu-moe` | Use a newer llama.cpp or LM Studio runtime. |
| `Refusing to benchmark while the GPU is busy` | Stop the running server/other GPU apps and retry, or pass `--force` (may OOM or skew results). |
| `nvidia-smi did not report free VRAM` | Make sure `nvidia-smi` works in the same terminal; update/reinstall the NVIDIA driver. |
| `No GGUF model folders found` | Pass `--models-dir PATH` or set `GGUF_DIRS="D:\Models;E:\More"`. |
| OpenCode does not show the model | Check that the launcher is running, the provider/model ID matches (`local/<alias>`), and the port matches `baseURL`. After editing JSONC, a `.bak-*` backup exists next to the config. |
| Model chat fails after editing the template | Run without `--no-opencode` to re-read the GGUF template, or remove the model entry from `opencode.jsonc`. |

---

## Development

```bash
# Run the test-suite (70 unit tests, no GPU/server required)
python -m unittest discover -s tests -t . -v

# Byte-compile everything
python -m compileall -q llamacpp_autotune tests
```

Project layout:

```text
llamacpp_autotune/
├── cli.py        # argparse entry point, interactive flow, safety checks
├── sysinfo.py    # CPU/GPU/RAM/CUDA detection
├── discover.py   # llama-server backends, vendor libs, model folders
├── gguf.py       # dependency-free GGUF metadata reader
├── models.py     # model scanning, shard grouping, metadata cache
├── args.py       # server flags, run configs, command construction
├── bench.py      # fit search, server session, benchmark orchestration
├── launcher.py   # .bat / .sh + JSON generation
├── opencode.py   # JSONC parsing and OpenCode V2 config merge
├── ui.py         # terminal colors, tables, menus, progress
└── util.py       # shared helpers
```

The test-suite uses synthetic GGUF files and temporary configs, so it runs without a GPU or model. GitHub Actions runs it on Ubuntu, Windows, and macOS.

Pull requests and bug reports are welcome. Please include the output of `python autotune.py --check` and the relevant log from `autotune-out/logs/`.

---

## License

[MIT](LICENSE)

`llamacpp-autotune` is an independent project and is not affiliated with llama.cpp, LM Studio, Qwen, or OpenCode.
