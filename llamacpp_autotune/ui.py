"""Terminal UI: colors, tables, menus and status lines."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

from .util import IS_WINDOWS, human_bytes, strip_ansi, truncate


class C:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[97m"
    GRAY = "\033[90m"


_ASCII_MAP = str.maketrans(
    {
        "·": "|",
        "—": "-",
        "–": "-",
        "×": "x",
        "✓": "+",
        "✗": "x",
        "›": ">",
        "◆": "*",
        "╭": "+",
        "╮": "+",
        "╰": "+",
        "╯": "+",
        "─": "-",
        "│": "|",
        "█": "#",
        "░": ".",
    }
)


def _to_ascii(text: str) -> str:
    text = text.replace("…", "...").replace("±", "+/-").replace("≥", ">=").replace("≤", "<=")
    return text.translate(_ASCII_MAP)


def init_console() -> None:
    if IS_WINDOWS:
        try:
            os.system("")
        except Exception:
            pass
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetStdHandle(-11)
            mode = ctypes.c_uint32()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(handle, mode.value | 0x0004)
        except Exception:
            pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _windows_modern_terminal() -> bool:
    if os.environ.get("WT_SESSION"):
        return True
    if os.environ.get("TERM_PROGRAM"):
        return True
    if os.environ.get("ConEmuPID") or os.environ.get("ANSICON"):
        return True
    term = os.environ.get("TERM", "").lower()
    return term.startswith(("xterm", "vt", "screen", "tmux", "alacritty", "wezterm", "kitty"))


def _unicode_ok() -> bool:
    if _env_truthy("AUTOTUNE_ASCII"):
        return False
    if _env_truthy("AUTOTUNE_UNICODE"):
        return True
    if IS_WINDOWS:
        return _windows_modern_terminal()
    enc = (getattr(sys.stdout, "encoding", "") or "").lower().replace("-", "")
    return "utf" in enc


def _color_ok() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM") == "dumb":
        return False
    return bool(getattr(sys.stdout, "isatty", lambda: False)())


def pick_folder_dialog(title: str = "Select GGUF models folder") -> Tuple[Optional[Path], bool]:
    """Open a native OS folder picker dialog using stdlib tkinter.

    Returns (selected_path_or_none, dialog_available).
    """
    if not IS_WINDOWS and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY") and sys.platform != "darwin":
        return None, False
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return None, False

    root = None
    try:
        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        chosen = filedialog.askdirectory(title=title, mustexist=True)
    except Exception:
        return None, False
    finally:
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass
    if not chosen:
        return None, True
    return Path(chosen), True


class UI:
    def __init__(self, color: bool = True, unicode: bool = True):
        self.color = bool(color and _color_ok())
        self.unicode = bool(unicode and _unicode_ok())
        self._last_progress_len = 0

    def clean(self, text: str) -> str:
        return text if self.unicode else _to_ascii(text)

    # ------------------------------------------------------------------ paint
    def paint(self, text: str, *codes: str) -> str:
        text = self.clean(text)
        if not self.color or not codes:
            return text
        return "".join(codes) + text + C.RESET

    def bold(self, text: str) -> str:
        return self.paint(text, C.BOLD)

    def dim(self, text: str) -> str:
        return self.paint(text, C.DIM)

    def green(self, text: str) -> str:
        return self.paint(text, C.GREEN)

    def yellow(self, text: str) -> str:
        return self.paint(text, C.YELLOW)

    def red(self, text: str) -> str:
        return self.paint(text, C.RED)

    def cyan(self, text: str) -> str:
        return self.paint(text, C.CYAN)

    def magenta(self, text: str) -> str:
        return self.paint(text, C.MAGENTA)

    def line(self, text: str = "") -> None:
        print(self.clean(text))

    # ----------------------------------------------------------------- banner
    def banner(self, version: str) -> None:
        width = 66
        title = f"llama.cpp AUTOTUNE  v{version}"
        tagline = "find the fastest local inference config for your hardware"
        if self.unicode:
            top = "╭" + "─" * width + "╮"
            bottom = "╰" + "─" * width + "╯"
            bar = "│"
        else:
            top = "+" + "-" * width + "+"
            bottom = "+" + "-" * width + "+"
            bar = "|"
        print()
        print("  " + self.paint(top, C.CYAN, C.DIM))
        print("  " + self.paint(bar, C.CYAN, C.DIM) + "  " + self.paint(title.ljust(width - 2), C.BOLD, C.CYAN) + self.paint(bar, C.CYAN, C.DIM))
        print("  " + self.paint(bar, C.CYAN, C.DIM) + "  " + self.paint(tagline.ljust(width - 2), C.DIM) + self.paint(bar, C.CYAN, C.DIM))
        print("  " + self.paint(bottom, C.CYAN, C.DIM))
        print()

    # ---------------------------------------------------------------- section
    def section(self, number: object, title: str) -> None:
        mark = "◆" if self.unicode else "*"
        sep = "·" if self.unicode else "-"
        line = "─" if self.unicode else "-"
        print()
        print("  " + self.paint(f"{mark} {number} {sep} {title}", C.BOLD, C.CYAN))
        print("  " + self.paint(line * 68, C.DIM))

    def rule(self) -> None:
        line = "─" if self.unicode else "-"
        print("  " + self.paint(line * 68, C.DIM))

    # -------------------------------------------------------------------- kv
    def kv(self, rows: Sequence[Tuple[str, str]]) -> None:
        if not rows:
            return
        width = max(len(k) for k, _ in rows)
        for key, value in rows:
            print(f"  {self.paint(key.ljust(width), C.DIM)}  {self.clean(value)}")

    # ----------------------------------------------------------------- table
    def table(
        self,
        headers: Sequence[str],
        rows: Sequence[Sequence[object]],
        aligns: Optional[Sequence[str]] = None,
    ) -> None:
        if not rows:
            return
        cols = len(headers)
        aligns = list(aligns or ["l"] * cols)
        cleaned_headers = [self.clean(h) for h in headers]
        cleaned_rows = [[self.clean(str(c)) for c in row] for row in rows]
        plain = [[strip_ansi(c) for c in row] for row in cleaned_rows]
        widths = []
        for i in range(cols):
            widths.append(max([len(strip_ansi(cleaned_headers[i]))] + [len(r[i]) for r in plain]))

        header = "  ".join(
            (h.rjust(widths[i]) if aligns[i] == "r" else h.ljust(widths[i]))
            for i, h in enumerate(cleaned_headers)
        )
        print("  " + self.paint(header, C.BOLD, C.CYAN))
        line = "─" if self.unicode else "-"
        print("  " + self.paint("  ".join(line * w for w in widths), C.DIM))
        for raw, plain_row in zip(cleaned_rows, plain):
            cells = []
            for i, text in enumerate(raw):
                pad = widths[i] - len(plain_row[i])
                if aligns[i] == "r":
                    cells.append(" " * pad + text)
                else:
                    cells.append(text + " " * pad)
            print("  " + "  ".join(cells))

    # ------------------------------------------------------------------ menu
    def menu(
        self,
        title: str,
        items: Sequence[str],
        default: Optional[int] = None,
        page_size: int = 15,
        allow_quit: bool = True,
    ) -> Optional[int]:
        if not items:
            return None
        print()
        print("  " + self.paint(title, C.BOLD))
        total = len(items)
        page = 0
        pages = max(1, (total + page_size - 1) // page_size)

        def render() -> None:
            nonlocal page
            start = page * page_size
            end = min(total, start + page_size)
            if pages > 1:
                print("  " + self.dim(f"page {page + 1}/{pages}   (n = next, p = prev)"))
            for idx in range(start, end):
                number = str(idx + 1).rjust(len(str(total)))
                print(f"  {self.paint(number, C.BOLD, C.CYAN)}) {self.clean(items[idx])}")

        render()
        while True:
            hint = f"1-{total}"
            if pages > 1:
                hint += ", n/p"
            if allow_quit:
                hint += ", q"
            if default is not None:
                hint += f"  [default {default + 1}]"
            try:
                raw = input(f"  {self.paint('Select', C.BOLD)} [{hint}]: ").strip()
            except EOFError:
                return default
            if not raw:
                if default is not None:
                    return default
                continue
            low = raw.lower()
            if allow_quit and low in ("q", "quit", "exit"):
                return None
            if pages > 1 and low == "n":
                page = min(pages - 1, page + 1)
                render()
                continue
            if pages > 1 and low == "p":
                page = max(0, page - 1)
                render()
                continue
            try:
                choice = int(raw)
            except ValueError:
                self.warn("Enter a number from the list.")
                continue
            if 1 <= choice <= total:
                return choice - 1
            self.warn(f"Number must be between 1 and {total}.")

    # ---------------------------------------------------------------- prompts
    def confirm(self, question: str, default: bool = False) -> bool:
        suffix = "[Y/n]" if default else "[y/N]"
        try:
            raw = input(f"  {self.clean(question)} {self.dim(suffix)} ").strip().lower()
        except EOFError:
            return default
        if not raw:
            return default
        return raw in ("y", "yes", "1", "true")

    def ask(self, question: str, default: str = "") -> str:
        suffix = f" [{default}]" if default else ""
        try:
            raw = input(f"  {self.clean(question)}{self.dim(suffix)}: ").strip()
        except EOFError:
            return default
        return raw or default

    # ---------------------------------------------------------------- status
    def status(self, text: str) -> None:
        mark = "›" if self.unicode else ">"
        print(f"  {self.paint(mark, C.CYAN)} {self.clean(text)}")

    def ok(self, text: str) -> None:
        mark = "✓" if self.unicode else "+"
        print(f"  {self.paint(mark, C.GREEN)} {self.clean(text)}")

    def warn(self, text: str) -> None:
        mark = "!"
        print(f"  {self.paint(mark, C.YELLOW)} {self.yellow(text)}")

    def error(self, text: str) -> None:
        mark = "✗" if self.unicode else "x"
        print(f"  {self.paint(mark, C.RED)} {self.red(text)}")

    def info(self, text: str) -> None:
        mark = "·" if self.unicode else "-"
        print(f"  {self.paint(mark, C.DIM)} {self.dim(text)}")

    def hint(self, text: str) -> None:
        print("  " + self.dim(text))

    def log_tail(self, tail: str, max_lines: int = 8) -> None:
        lines = [line for line in tail.splitlines() if line.strip()][-max_lines:]
        for line in lines:
            print("    " + self.dim(truncate(line, 140)))

    def _emit_progress_line(self, bar: str, suffix: str, finished: bool) -> None:
        cols = shutil.get_terminal_size((80, 24)).columns
        max_len = max(20, cols - 2)
        plain_prefix = f"  {bar} "
        avail = max(8, max_len - len(plain_prefix))
        trimmed = suffix[:avail]
        visible_len = len(plain_prefix) + len(trimmed)
        pad = " " * max(0, self._last_progress_len - visible_len)
        print(f"\r  {self.paint(bar, C.CYAN)} {trimmed}{pad}", end="", flush=True)
        if finished:
            self._last_progress_len = 0
            print()
        else:
            self._last_progress_len = visible_len

    def progress(self, done: int, total: int, label: str) -> None:
        total = max(1, total)
        clean_label = self.clean(label)
        if getattr(sys.stdout, "isatty", lambda: False)():
            width = 24
            filled = int(width * min(done, total) / total)
            bar = "█" * filled + "░" * (width - filled) if self.unicode else "#" * filled + "." * (width - filled)
            self._emit_progress_line(bar, f"{done}/{total} {clean_label}", done >= total)
        elif done == total or done == 1 or done % 10 == 0:
            print(f"  {done}/{total} {clean_label}")

    def download_progress(self, done_bytes: int, total_bytes: int, label: str) -> None:
        total = max(1, total_bytes)
        pct = min(100, int(100 * done_bytes / total))
        clean_label = self.clean(label)
        if getattr(sys.stdout, "isatty", lambda: False)():
            width = 24
            filled = int(width * min(done_bytes, total) / total)
            bar = "█" * filled + "░" * (width - filled) if self.unicode else "#" * filled + "." * (width - filled)
            suffix = f"{pct:>3}% ({human_bytes(done_bytes)}/{human_bytes(total)}) {clean_label}"
            self._emit_progress_line(bar, suffix, done_bytes >= total)
        elif done_bytes >= total or done_bytes == 0:
            print(f"  {pct}% ({human_bytes(done_bytes)}/{human_bytes(total)}) {clean_label}")
