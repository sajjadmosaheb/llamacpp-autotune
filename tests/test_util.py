"""Tests for small helpers."""

from __future__ import annotations

import socket
import unittest

from llamacpp_autotune.util import (
    MIB,
    find_free_port,
    human_bytes,
    human_duration,
    human_params,
    port_in_use,
    slugify,
    strip_ansi,
    truncate,
)


class FormatTests(unittest.TestCase):
    def test_human_bytes(self) -> None:
        self.assertEqual(human_bytes(None), "?")
        self.assertEqual(human_bytes(512), "512 B")
        self.assertEqual(human_bytes(1536 * MIB), "1.5 GiB")

    def test_human_params(self) -> None:
        self.assertEqual(human_params(None), "?")
        self.assertEqual(human_params(35_000_000_000), "35.0B")
        self.assertEqual(human_params(1_200_000), "1M")
        self.assertEqual(human_params(512), "512")

    def test_human_duration(self) -> None:
        self.assertEqual(human_duration(45), "45s")
        self.assertEqual(human_duration(90), "1m 30s")
        self.assertEqual(human_duration(3660), "1h 01m")

    def test_slugify(self) -> None:
        self.assertEqual(slugify("Qwen 4 / 35B-A3B"), "qwen-4-35b-a3b")
        self.assertEqual(slugify("!!!"), "model")
        self.assertEqual(slugify("!!", fallback="x"), "x")

    def test_truncate(self) -> None:
        self.assertEqual(truncate("abc", 5), "abc")
        self.assertEqual(truncate("abcdef", 4), "abc…")
        self.assertEqual(truncate("abcdef", 0), "")
        self.assertEqual(truncate("abcdef", 1), "a")

    def test_strip_ansi(self) -> None:
        self.assertEqual(strip_ansi("\x1b[31mred\x1b[0m"), "red")


class PortTests(unittest.TestCase):
    def test_port_in_use(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            port = sock.getsockname()[1]
            self.assertTrue(port_in_use(port))
            other = find_free_port(port, avoid={8080})
            self.assertNotEqual(other, port)
            self.assertNotEqual(other, 8080)

    def test_never_returns_8080(self) -> None:
        self.assertNotEqual(find_free_port(8080), 8080)


if __name__ == "__main__":
    unittest.main()
