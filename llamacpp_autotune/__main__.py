"""Allow running the tool with ``python -m llamacpp_autotune``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
