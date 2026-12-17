"""A tiny GGUF writer used only by the test-suite.

It writes real GGUF v3 headers, metadata and tensor descriptors (no tensor
data), which is enough to exercise the metadata reader and model scanner.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Iterable, List, Sequence, Tuple

TYPE_IDS = {
    "u8": 0,
    "i8": 1,
    "u16": 2,
    "i16": 3,
    "u32": 4,
    "i32": 5,
    "f32": 6,
    "bool": 7,
    "str": 8,
    "array": 9,
    "u64": 10,
    "i64": 11,
    "f64": 12,
}

_PACK = {
    "u8": "<B",
    "i8": "<b",
    "u16": "<H",
    "i16": "<h",
    "u32": "<I",
    "i32": "<i",
    "f32": "<f",
    "bool": "<B",
    "u64": "<Q",
    "i64": "<q",
    "f64": "<d",
}


def _string(value: str) -> bytes:
    data = str(value).encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _encode(type_name: str, value: Any) -> bytes:
    if type_name == "str":
        return _string(value)
    if type_name == "array":
        element_type, items = value
        out = [struct.pack("<I", TYPE_IDS[element_type]), struct.pack("<Q", len(items))]
        for item in items:
            out.append(_encode(element_type, item))
        return b"".join(out)
    if type_name not in _PACK:
        raise ValueError(f"unsupported test type: {type_name}")
    return struct.pack(_PACK[type_name], value)


def write_gguf(
    path: Path,
    metadata: Sequence[Tuple[str, str, Any]],
    tensors: Iterable[Tuple[str, Sequence[int], int]] = (),
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor_list = list(tensors)
    parts: List[bytes] = [
        b"GGUF",
        struct.pack("<I", 3),
        struct.pack("<Q", len(tensor_list)),
        struct.pack("<Q", len(metadata)),
    ]
    for key, type_name, value in metadata:
        parts.append(_string(key))
        parts.append(struct.pack("<I", TYPE_IDS[type_name]))
        parts.append(_encode(type_name, value))
    for name, dims, type_id in tensor_list:
        parts.append(_string(name))
        parts.append(struct.pack("<I", len(dims)))
        for dim in dims:
            parts.append(struct.pack("<Q", int(dim)))
        parts.append(struct.pack("<I", int(type_id)))
        parts.append(struct.pack("<Q", 0))
    parts.append(b"\0" * 64)
    path.write_bytes(b"".join(parts))
    return path


def moe_metadata(
    name: str = "Tiny MoE",
    template: str = "Supported efforts are xhigh, high, low, off.",
) -> List[Tuple[str, str, Any]]:
    return [
        ("general.architecture", "str", "llama"),
        ("general.name", "str", name),
        ("general.file_type", "u32", 15),
        ("llama.block_count", "u32", 4),
        ("llama.expert_count", "u32", 8),
        ("llama.expert_used_count", "u32", 2),
        ("llama.context_length", "u32", 8192),
        ("llama.embedding_length", "u32", 256),
        ("llama.attention.head_count", "u32", 8),
        ("llama.attention.head_count_kv", "u32", 2),
        ("llama.attention.key_length", "u32", 32),
        ("llama.attention.value_length", "u32", 32),
        ("tokenizer.chat_template", "str", template),
    ]


def moe_tensors(prefix: str = "blk.0") -> List[Tuple[str, Sequence[int], int]]:
    return [
        (f"{prefix}.attn_q.weight", (64, 64), 1),
        (f"{prefix}.ffn_gate_exps.weight", (64, 64), 1),
    ]
