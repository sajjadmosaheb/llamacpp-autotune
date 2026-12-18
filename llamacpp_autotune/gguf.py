"""A small, dependency-free GGUF metadata reader.

Only the header, metadata and tensor descriptors are read. Tensor data is
never touched, so this stays fast even for 30+ GiB models.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

GGUF_MAGIC = b"GGUF"
MAX_STRING = 64 * 1024 * 1024
MAX_ARRAY = 50_000_000
MAX_KV = 1_000_000
MAX_TENSORS = 1_000_000

TYPE_NAMES = {
    0: "u8",
    1: "i8",
    2: "u16",
    3: "i16",
    4: "u32",
    5: "i32",
    6: "f32",
    7: "bool",
    8: "str",
    9: "array",
    10: "u64",
    11: "i64",
    12: "f64",
}

FIXED = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<B", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}

QUANT_NAMES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    31: "IQ1_M",
    32: "BF16",
    33: "Q4_0_4_4",
    34: "Q4_0_4_8",
    35: "Q4_0_8_8",
    36: "TQ1_0",
    37: "TQ2_0",
    38: "IQ4_NL_4_4",
    39: "IQ4_NL_4_8",
    40: "IQ4_NL_8_8",
    41: "MXFP4",
}

_QUANT_PATTERNS = [
    r"(IQ\d+_[A-Z0-9_]+)",
    r"(Q\d+_K_[SML])",
    r"(Q\d+_K)",
    r"(MXFP4)",
    r"(BF16)",
    r"(F16)",
    r"(F32)",
    r"(Q\d+_\d)",
    r"(TQ\d+_\d)",
]


class GGUFError(Exception):
    pass


@dataclass
class ArrayInfo:
    element_type: str
    count: int
    sample: List[Any] = field(default_factory=list)
    truncated: bool = True


@dataclass
class TensorInfo:
    name: str
    dims: Tuple[int, ...]
    type_id: int

    @property
    def params(self) -> int:
        count = 1
        for dim in self.dims:
            count *= int(dim)
        return count


class _Reader:
    def __init__(self, handle, version: int):
        self.f = handle
        self.version = version
        self.len_fmt = "<I" if version == 1 else "<Q"
        self.len_size = 4 if version == 1 else 8

    def take(self, size: int) -> bytes:
        data = self.f.read(size)
        if len(data) != size:
            raise GGUFError("unexpected end of file")
        return data

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def length(self) -> int:
        return struct.unpack(self.len_fmt, self.take(self.len_size))[0]

    def string(self) -> str:
        size = self.length()
        if size > MAX_STRING:
            raise GGUFError(f"string is too large ({size} bytes)")
        return self.take(size).decode("utf-8", "replace")

    def value(self, type_id: int, key: str = "", depth: int = 0) -> Any:
        if type_id in FIXED:
            fmt, size = FIXED[type_id]
            return struct.unpack(fmt, self.take(size))[0]
        if type_id == 8:
            return self.string()
        if type_id == 9:
            return self.array(key, depth)
        raise GGUFError(f"unknown metadata value type {type_id}")

    def array(self, key: str, depth: int) -> Any:
        if depth > 2:
            raise GGUFError("nested array is too deep")
        element_type = self.u32()
        count = self.length()
        if count > MAX_ARRAY:
            raise GGUFError(f"array is too large ({count} items)")
        skip = key.startswith("tokenizer.ggml.")
        keep = (not skip) and count <= 256
        values: List[Any] = []
        for index in range(count):
            if keep:
                values.append(self.value(element_type, key, depth + 1))
            else:
                self.skip(element_type, depth + 1)
        if keep:
            return values
        return ArrayInfo(
            element_type=TYPE_NAMES.get(element_type, str(element_type)),
            count=count,
            sample=[],
            truncated=True,
        )

    def skip(self, type_id: int, depth: int = 0) -> None:
        if type_id in FIXED:
            self.f.seek(FIXED[type_id][1], 1)
            return
        if type_id == 8:
            size = self.length()
            self.f.seek(size, 1)
            return
        if type_id == 9:
            element_type = self.u32()
            count = self.length()
            if element_type in FIXED:
                self.f.seek(FIXED[element_type][1] * count, 1)
            elif element_type == 8:
                for _ in range(count):
                    size = self.length()
                    self.f.seek(size, 1)
            elif element_type == 9:
                for _ in range(count):
                    self.skip(9, depth + 1)
            else:
                raise GGUFError(f"unknown array element type {element_type}")
            return
        raise GGUFError(f"unknown metadata value type {type_id}")


@dataclass
class GGUFInfo:
    path: Path
    version: int
    tensor_count: int
    kv_count: int
    size_bytes: int
    metadata: Dict[str, Any]
    tensors: List[TensorInfo]
    param_count: int

    @property
    def arch(self) -> str:
        return str(self.metadata.get("general.architecture") or "")

    @property
    def name(self) -> str:
        return str(self.metadata.get("general.name") or self.path.stem)

    @property
    def block_count(self) -> Optional[int]:
        return _as_int(_lookup(self.metadata, self.arch, "block_count", "n_layers"))

    @property
    def expert_count(self) -> Optional[int]:
        return _as_int(_lookup(self.metadata, self.arch, "expert_count", "moe.expert_count", "n_expert"))

    @property
    def expert_used(self) -> Optional[int]:
        return _as_int(
            _lookup(self.metadata, self.arch, "expert_used_count", "moe.expert_used_count", "n_expert_used")
        )

    @property
    def context_length(self) -> Optional[int]:
        return _as_int(_lookup(self.metadata, self.arch, "context_length", "n_ctx_train"))

    @property
    def embedding_length(self) -> Optional[int]:
        return _as_int(_lookup(self.metadata, self.arch, "embedding_length", "n_embd"))

    @property
    def nextn_layers(self) -> int:
        value = _as_int(
            _lookup(
                self.metadata,
                self.arch,
                "nextn_predict_layers",
                "mtp_layers",
                "num_nextn_predict_layers",
            )
        )
        return int(value or 0)

    @property
    def has_mtp(self) -> bool:
        if self.nextn_layers > 0:
            return True
        for tensor in self.tensors:
            lowered = tensor.name.lower()
            if ".nextn." in lowered or lowered.startswith("nextn.") or ".mtp." in lowered:
                return True
        return False

    @property
    def has_ple(self) -> bool:
        """Per-layer token embeddings (huge lookup tables in Gemma 4 / Qwen4)."""
        return any("per_layer_token_embd" in tensor.name.lower() for tensor in self.tensors)

    @property
    def efforts(self) -> List[str]:
        return parse_efforts(str(self.metadata.get("tokenizer.chat_template") or ""))

    @property
    def file_type(self) -> Optional[int]:
        return _as_int(self.metadata.get("general.file_type"))

    @property
    def quant(self) -> str:
        from_name = quant_from_name(self.path.name)
        if from_name:
            return from_name
        if self.file_type is not None:
            return QUANT_NAMES.get(self.file_type, f"type {self.file_type}")
        return "?"

    @property
    def attention_layer_count(self) -> Optional[int]:
        recurrent = _lookup(self.metadata, self.arch, "attention.recurrent_layers")
        if isinstance(recurrent, list):
            return sum(1 for value in recurrent if not bool(value))
        return self.block_count

    @property
    def kv_bytes_per_token_f16(self) -> Optional[int]:
        layers = self.attention_layer_count
        head_count = _as_int(_lookup(self.metadata, self.arch, "attention.head_count"))
        head_count_kv = _as_int(_lookup(self.metadata, self.arch, "attention.head_count_kv"))
        key_length = _as_int(_lookup(self.metadata, self.arch, "attention.key_length"))
        value_length = _as_int(_lookup(self.metadata, self.arch, "attention.value_length"))
        if not layers or not (head_count or head_count_kv):
            return None
        kv_heads = head_count_kv or head_count or 0
        if not key_length and self.embedding_length and head_count:
            key_length = self.embedding_length // head_count
        if not value_length:
            value_length = key_length
        if not kv_heads or not key_length:
            return None
        return int(layers * kv_heads * (key_length + value_length) * 2)

    def kv_bytes_for(self, ctx: int, kv_type: str = "q8_0") -> Optional[int]:
        base = self.kv_bytes_per_token_f16
        if not base:
            return None
        factor = {
            "f16": 1.0,
            "bf16": 1.0,
            "f32": 2.0,
            "q8_0": 0.54,
            "q5_0": 0.34,
            "q5_1": 0.36,
            "q4_0": 0.28,
            "q4_1": 0.30,
        }.get(kv_type, 0.54)
        return int(base * ctx * factor)

    def summary(self) -> str:
        parts = [self.arch or "?", self.quant]
        if self.param_count:
            parts.append(f"{self.param_count / 1e9:.1f}B")
        if self.block_count:
            parts.append(f"{self.block_count}L")
        if self.expert_count:
            parts.append(f"MoE {self.expert_count}x{self.expert_used or '?'}")
        if self.has_mtp:
            parts.append("MTP")
        return " · ".join(parts)


def _lookup(meta: Dict[str, Any], arch: str, *keys: str) -> Any:
    for key in keys:
        for candidate in (f"{arch}.{key}" if arch else key, key):
            if candidate in meta:
                return meta[candidate]
    return None


def _as_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, (dict, list)):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def quant_from_name(filename: str) -> str:
    for pattern in _QUANT_PATTERNS:
        match = re.search(pattern, filename, re.IGNORECASE)
        if match:
            return match.group(1).upper()
    return ""


def parse_efforts(template: str) -> List[str]:
    if not template:
        return []
    known = ("minimal", "low", "medium", "high", "xhigh", "max", "off", "none")
    values: List[str] = []
    match = re.search(r"Supported efforts are\s+([^.\n]+)", template, re.IGNORECASE)
    if match:
        for part in re.split(r",|\band\b", match.group(1)):
            token = part.strip().strip("'\" .")
            if token.lower() in known and token.lower() not in values:
                values.append(token.lower())
    if not values:
        match = re.search(r"effort\s+not\s+in\s*\(([^)]+)\)", template, re.IGNORECASE)
        if match:
            for token in re.findall(r"['\"]([a-zA-Z]+)['\"]", match.group(1)):
                token = token.lower()
                if token in known and token not in values:
                    values.append(token)
    return values


def read_gguf(path: Path, read_tensors: bool = True) -> GGUFInfo:
    path = Path(path)
    size_bytes = path.stat().st_size
    try:
        with open(path, "rb", buffering=1024 * 1024) as handle:
            magic = handle.read(4)
            if magic != GGUF_MAGIC:
                raise GGUFError(f"not a GGUF file (magic={magic!r})")
            version = struct.unpack("<I", handle.read(4))[0]
            if version not in (1, 2, 3):
                raise GGUFError(f"unsupported GGUF version {version}")
            tensor_count = struct.unpack("<Q", handle.read(8))[0]
            kv_count = struct.unpack("<Q", handle.read(8))[0]
            if kv_count > MAX_KV:
                raise GGUFError(f"too many metadata entries ({kv_count})")
            if tensor_count > MAX_TENSORS:
                raise GGUFError(f"too many tensors ({tensor_count})")

            reader = _Reader(handle, version)
            metadata: Dict[str, Any] = {}
            for _ in range(kv_count):
                key = reader.string()
                type_id = reader.u32()
                if key.startswith("tokenizer.ggml.") and key not in ("tokenizer.ggml.model", "tokenizer.ggml.pre"):
                    reader.skip(type_id)
                    metadata[key] = "<skipped>"
                else:
                    metadata[key] = reader.value(type_id, key)

            tensors: List[TensorInfo] = []
            param_count = 0
            if read_tensors:
                for _ in range(tensor_count):
                    name = reader.string()
                    n_dims = reader.u32()
                    if n_dims > 8:
                        raise GGUFError(f"tensor {name!r} has {n_dims} dimensions")
                    dims = tuple(
                        reader.u64() if version >= 2 else reader.u32() for _ in range(n_dims)
                    )
                    type_id = reader.u32()
                    reader.u64()  # data offset
                    tensor = TensorInfo(name=name, dims=dims, type_id=type_id)
                    tensors.append(tensor)
                    param_count += tensor.params

            declared = _as_int(metadata.get("general.parameter_count"))
            if declared and declared > param_count:
                param_count = declared

            return GGUFInfo(
                path=path,
                version=version,
                tensor_count=tensor_count,
                kv_count=kv_count,
                size_bytes=size_bytes,
                metadata=metadata,
                tensors=tensors,
                param_count=param_count,
            )
    except GGUFError:
        raise
    except (OSError, struct.error, ValueError) as exc:
        raise GGUFError(f"cannot read {path.name}: {exc}") from exc
