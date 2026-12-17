#!/usr/bin/env python3
"""Run llamacpp-autotune directly from a source checkout.

Examples:
    python autotune.py
    python autotune.py --list
    python autotune.py --model qwen --dry-run
"""

from llamacpp_autotune.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
