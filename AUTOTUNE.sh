#!/usr/bin/env bash
# llamacpp-autotune launcher for Linux and macOS.
# Run ./AUTOTUNE.sh [options]  or double-click it where your file manager allows it.
set -u

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
cd "$SCRIPT_DIR" || exit 1

echo
echo " ============================================================"
echo "   llamacpp-autotune"
echo "   find the fastest llama.cpp server for your hardware"
echo " ============================================================"
echo

if [ ! -f "autotune.py" ]; then
  echo " [ERROR] autotune.py was not found next to this file."
  echo " Keep this script inside the llamacpp-autotune folder."
  echo
  exit 1
fi

PY=""
for candidate in python3 python; do
  if command -v "$candidate" >/dev/null 2>&1 && \
     "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)' >/dev/null 2>&1; then
    PY="$candidate"
    break
  fi
done

if [ -z "$PY" ]; then
  echo " [ERROR] Python 3.9 or newer was not found."
  echo
  echo " Install it with your package manager, for example:"
  echo "   Debian/Ubuntu : sudo apt install python3"
  echo "   Fedora        : sudo dnf install python3"
  echo "   Arch          : sudo pacman -S python"
  echo "   macOS         : brew install python"
  echo " Then run ./AUTOTUNE.sh again."
  echo
  exit 1
fi

export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

echo " Python:"
"$PY" --version
echo
"$PY" autotune.py "$@"
rc=$?
echo
if [ "$rc" -ne 0 ]; then
  echo " [ERROR] autotune exited with code $rc."
  echo
fi
if [ -z "${AUTOTUNE_NO_PAUSE:-}" ] && [ -t 0 ] && [ -t 1 ]; then
  read -r -p " Press Enter to close..." _ || true
fi
exit "$rc"
