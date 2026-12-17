"""Terminal UI: colors, tables, menus and status lines."""

from __future__ import annotations

import os
import shutil
import sys
from typing import Iterable, List, Optional, Sequence, Tuple

from .util import IS_WINDOWS, strip_ansi, truncate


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


def _unicode_ok() -> bool:
    if os.environ.get("AUTOTUNE_ASCII"):
        return False
    enc = (getattr(sys.stdout, "encoding", "") or "").lower().replace("-", "")
    return "utf" in enc


def _color_ok() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM") == "dumb":
        return False
    return bool(getattr(sys.stdout, "isatty", lambda: False)())


class UI:
    def __init__(self, color: bool = True, unicode: bool = True):
        self.color = bool(color and _color_ok())
        self.unicode = bool(unicode and _unicode_ok())

    # ------------------------------------------------------------------ paint
    def paint(self, text: str, *codes: str) -> str:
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
        line = "─" if self.unicode else "-"
        print()
        print("  " + self.paint(f"{mark} {number} · {title}", C.BOLD, C.CYAN))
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
            print(f"  {self.paint(key.ljust(width), C.DIM)}  {value}")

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
        plain = [[strip_ansi(str(c)) for c in row] for row in rows]
        widths = []
        for i in range(cols):
            widths.append(max([len(strip_ansi(headers[i]))] + [len(r[i]) for r in plain]))

        header = "  ".join(
            (h.rjust(widths[i]) if aligns[i] == "r" else h.ljust(widths[i]))
            for i, h in enumerate(headers)
        )
        print("  " + self.paint(header, C.BOLD, C.CYAN))
        line = "─" if self.unicode else "-"
        print("  " + self.paint("  ".join(line * w for w in widths), C.DIM))
        for raw, plain_row in zip(rows, plain):
            cells = []
            for i, cell in enumerate(raw):
                text = str(cell)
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
                print(f"  {self.paint(number, C.BOLD, C.CYAN)}) {items[idx]}")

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
            raw = input(f"  {question} {self.dim(suffix)} ").strip().lower()
        except EOFError:
            return default
        if not raw:
            return default
        return raw in ("y", "yes", "1", "true")

    def ask(self, question: str, default: str = "") -> str:
        suffix = f" [{default}]" if default else ""
        try:
            raw = input(f"  {question}{self.dim(suffix)}: ").strip()
        except EOFError:
            return default
        return raw or default

    # ---------------------------------------------------------------- status
    def status(self, text: str) -> None:
        mark = "›" if self.unicode else ">"
        print(f"  {self.paint(mark, C.CYAN)} {text}")

    def ok(self, text: str) -> None:
        mark = "✓" if self.unicode else "+"
        print(f"  {self.paint(mark, C.GREEN)} {text}")

    def warn(self, text: str) -> None:
        mark = "!" if self.unicode else "!"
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

    def progress(self, done: int, total: int, label: str) -> None:
        total = max(1, total)
        if getattr(sys.stdout, "isatty", lambda: False)():
            width = 24
            filled = int(width * done / total)
            bar = "█" * filled + "░" * (width - filled) if self.unicode else "#" * filled + "." * (width - filled)
            print(f"\r  {self.paint(bar, C.CYAN)} {done}/{total} {label[:50]}", end="", flush=True)
            if done >= total:
                print()
        elif done == total or done == 1 or done % 10 == 0:
            print(f"  {done}/{total} {label}")
