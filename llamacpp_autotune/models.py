"""GGUF model discovery, shard grouping and a small metadata cache."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .gguf import GGUFError, GGUFInfo, quant_from_name, read_gguf
from .util import cache_dir, file_signature, human_bytes, human_params, slugify

SHARD_RE = re.compile(r"^(?P<base>.+?)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)
_MTP_SIDECAR_RE = re.compile(r"(?:^|[-_.])mtp(?:[-_.]|$)", re.IGNORECASE)
CACHE_VERSION = 3


@dataclass
class Model:
    path: Path
    shards: List[Path]
    size_bytes: int
    name: str
    arch: str
    quant: str
    block_count: Optional[int]
    expert_count: Optional[int]
    expert_used: Optional[int]
    context_length: Optional[int]
    param_count: Optional[int]
    has_mtp: bool
    efforts: List[str]
    kv_bytes_per_token_f16: Optional[int]
    mmproj: Optional[Path] = None
    has_ple: bool = False
    error: str = ""
    mtp_model: Optional[Path] = None
    reasoning_toggle: bool = False
    repo_url: str = ""

    @property
    def is_moe(self) -> bool:
        return bool(self.expert_count and self.expert_count > 1)

    @property
    def is_split(self) -> bool:
        return len(self.shards) > 1

    @property
    def size_gib(self) -> float:
        return self.size_bytes / (1024 ** 3)

    @property
    def alias(self) -> str:
        base = f"{self.name}-{self.quant}" if self.quant and self.quant != "?" else self.name
        return slugify(base)

    @property
    def display(self) -> str:
        bits = [self.name]
        if self.quant:
            bits.append(self.quant)
        return " · ".join(bits)

    def kv_bytes(self, ctx: int, kv_type: str = "q8_0") -> Optional[int]:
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

    def summary_rows(self, ctx: Optional[int] = None) -> List[Tuple[str, str]]:
        rows = [
            ("File", str(self.path)),
            ("Format", f"GGUF · {self.quant or '?'} · {human_bytes(self.size_bytes)}"),
            ("Architecture", f"{self.arch or '?'} · {human_params(self.param_count)} params"),
        ]
        if self.block_count:
            layers = f"{self.block_count} layers"
            if self.expert_count:
                layers += f" · MoE {self.expert_count} experts ({self.expert_used or '?'} active)"
            rows.append(("Structure", layers))
        if self.context_length:
            rows.append(("Trained context", f"{self.context_length:,} tokens"))
        if self.mtp_model:
            rows.append(("MTP / NextN", f"yes (draft sidecar: {self.mtp_model.name})"))
        else:
            rows.append(("MTP / NextN", "yes" if self.has_mtp else "no"))
        if self.has_ple:
            rows.append(("Per-layer embeddings", "yes (large lazy table)"))
        if self.efforts:
            rows.append(("Reasoning efforts", ", ".join(self.efforts)))
        elif self.reasoning_toggle:
            rows.append(("Reasoning", "toggleable (on/off)"))
        if ctx:
            kv = self.kv_bytes(ctx, "q8_0")
            if kv:
                rows.append(("KV cache @ ctx", f"~{human_bytes(kv)} (q8_0)"))
        if self.is_split:
            rows.append(("Shards", f"{len(self.shards)} files"))
        if self.mmproj:
            rows.append(("Projector", str(self.mmproj)))
        return rows

    def to_cache(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "arch": self.arch,
            "quant": self.quant,
            "block_count": self.block_count,
            "expert_count": self.expert_count,
            "expert_used": self.expert_used,
            "context_length": self.context_length,
            "param_count": self.param_count,
            "has_mtp": self.has_mtp,
            "efforts": self.efforts,
            "kv_bytes_per_token_f16": self.kv_bytes_per_token_f16,
            "mmproj": str(self.mmproj) if self.mmproj else None,
            "has_ple": self.has_ple,
            "mtp_model": str(self.mtp_model) if self.mtp_model else None,
            "reasoning_toggle": self.reasoning_toggle,
            "repo_url": self.repo_url,
        }

    @classmethod
    def from_cache(
        cls,
        path: Path,
        shards: List[Path],
        size_bytes: int,
        data: Dict[str, Any],
    ) -> "Model":
        mmproj = data.get("mmproj")
        mtp_model = data.get("mtp_model")
        return cls(
            path=path,
            shards=shards,
            size_bytes=size_bytes,
            name=str(data.get("name") or path.stem),
            arch=str(data.get("arch") or ""),
            quant=str(data.get("quant") or "?"),
            block_count=data.get("block_count"),
            expert_count=data.get("expert_count"),
            expert_used=data.get("expert_used"),
            context_length=data.get("context_length"),
            param_count=data.get("param_count"),
            has_mtp=bool(data.get("has_mtp")),
            efforts=list(data.get("efforts") or []),
            kv_bytes_per_token_f16=data.get("kv_bytes_per_token_f16"),
            mmproj=Path(mmproj) if mmproj else None,
            has_ple=bool(data.get("has_ple")),
            mtp_model=Path(mtp_model) if mtp_model else None,
            reasoning_toggle=bool(data.get("reasoning_toggle")),
            repo_url=str(data.get("repo_url") or ""),
        )


@dataclass
class ScanResult:
    models: List[Model] = field(default_factory=list)
    skipped: List[Tuple[Path, str]] = field(default_factory=list)
    dirs: List[Path] = field(default_factory=list)
    from_cache: int = 0
    parsed: int = 0


def _cache_path() -> Path:
    return cache_dir() / "models.json"


def _load_cache(use_cache: bool) -> Dict[str, Any]:
    if not use_cache:
        return {}
    path = _cache_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != CACHE_VERSION:
            return {}
        entries = data.get("entries")
        return entries if isinstance(entries, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_cache(entries: Dict[str, Any]) -> None:
    path = _cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(
            json.dumps({"version": CACHE_VERSION, "entries": entries}, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp.replace(path)
    except OSError:
        pass


def _signatures(shards: Sequence[Path]) -> List[List[int]]:
    result = []
    for shard in shards:
        try:
            mtime, size = file_signature(shard)
        except OSError:
            mtime, size = 0, 0
        result.append([mtime, size])
    return result


def _is_mtp_gguf(path: Path) -> bool:
    """True for separate MTP draft sidecars such as mtp-<Model>-Q8_0.gguf."""
    return bool(_MTP_SIDECAR_RE.search(path.stem))


def _is_sidecar_gguf(path: Path) -> bool:
    """True for auxiliary GGUF files (mmproj, separate MTP draft) that are not standalone models."""
    lower = path.name.lower()
    if "mmproj" in lower:
        return True
    return _is_mtp_gguf(path)


def _find_mtp_model(first: Path) -> Optional[Path]:
    try:
        candidates = [
            p
            for p in first.parent.iterdir()
            if p.is_file()
            and p.suffix.lower() == ".gguf"
            and p != first
            and "mmproj" not in p.name.lower()
            and _is_mtp_gguf(p)
        ]
    except OSError:
        return None
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    base = first.stem.lower()
    scored = []
    for candidate in candidates:
        # Strip leading "mtp-" / "mtp_" so "mtp-NemoChonk-..." aligns with "NemoChonk-...".
        stem = re.sub(r"^mtp[-_.]", "", candidate.stem.lower())
        score = 0
        if base in stem or stem in base:
            score += 10
        common = 0
        for a, b in zip(base, stem):
            if a != b:
                break
            common += 1
        scored.append((score + common, candidate))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1] if scored else None


def _find_mmproj(first: Path) -> Optional[Path]:
    try:
        candidates = [
            p
            for p in first.parent.iterdir()
            if p.is_file() and p.suffix.lower() == ".gguf" and "mmproj" in p.name.lower()
        ]
    except OSError:
        return None
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    base = first.stem.lower()
    scored = []
    for candidate in candidates:
        stem = candidate.stem.lower()
        score = 0
        if base in stem or stem in base:
            score += 10
        common = 0
        for a, b in zip(base, stem):
            if a != b:
                break
            common += 1
        scored.append((score + common, candidate))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1] if scored else None


def _group_files(files: Sequence[Path]) -> Tuple[List[List[Path]], List[Path]]:
    groups: Dict[str, List[Path]] = {}
    singles: List[Path] = []
    for path in files:
        match = SHARD_RE.match(path.name)
        if match:
            key = str(path.parent / match.group("base")).lower()
            groups.setdefault(key, []).append(path)
        else:
            singles.append(path)
    grouped: List[List[Path]] = []
    for key in sorted(groups):
        shards = sorted(groups[key], key=lambda p: SHARD_RE.match(p.name).group("idx"))  # type: ignore[union-attr]
        grouped.append(shards)
    return grouped, singles


def scan_models(
    dirs: Sequence[Path],
    use_cache: bool = True,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> ScanResult:
    result = ScanResult(dirs=[Path(d) for d in dirs])
    cache = _load_cache(use_cache)
    new_cache: Dict[str, Any] = {}

    files: List[Path] = []
    seen_files = set()
    for root in result.dirs:
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            for filename in filenames:
                if not filename.lower().endswith(".gguf"):
                    continue
                path = Path(dirpath) / filename
                key = str(path.resolve()).lower()
                if key in seen_files:
                    continue
                seen_files.add(key)
                files.append(path)
    files.sort(key=lambda p: str(p).lower())

    grouped, singles = _group_files(files)
    units: List[List[Path]] = grouped + [[p] for p in singles]
    total = len(units)

    for index, shards in enumerate(units, start=1):
        first = shards[0]
        if _is_sidecar_gguf(first):
            continue
        if progress:
            progress(index, total, first.name)

        size_bytes = 0
        for shard in shards:
            try:
                size_bytes += shard.stat().st_size
            except OSError:
                pass

        cache_key = str(first.resolve()).lower()
        signatures = _signatures(shards)
        cached = cache.get(cache_key)
        if cached and cached.get("signatures") == signatures and isinstance(cached.get("data"), dict):
            result.models.append(Model.from_cache(first, shards, size_bytes, cached["data"]))
            new_cache[cache_key] = cached
            result.from_cache += 1
            continue

        try:
            info = read_gguf(first)
            param_count = info.param_count
            has_ple = info.has_ple
            if len(shards) > 1:
                # Each shard repeats general.parameter_count (the total), so sum
                # the actual tensor sizes instead of the declared metadata value.
                param_count = sum(tensor.params for tensor in info.tensors)
                for shard in shards[1:]:
                    try:
                        shard_info = read_gguf(shard)
                        param_count += sum(tensor.params for tensor in shard_info.tensors)
                        has_ple = has_ple or shard_info.has_ple
                    except GGUFError:
                        pass
                if not param_count:
                    param_count = info.param_count
            mtp_model = _find_mtp_model(first)
            model = Model(
                path=first,
                shards=list(shards),
                size_bytes=size_bytes,
                name=info.name or first.stem,
                arch=info.arch,
                quant=info.quant or quant_from_name(first.name) or "?",
                block_count=info.block_count,
                expert_count=info.expert_count,
                expert_used=info.expert_used,
                context_length=info.context_length,
                param_count=param_count or info.param_count,
                has_mtp=info.has_mtp or (mtp_model is not None),
                efforts=info.efforts,
                kv_bytes_per_token_f16=info.kv_bytes_per_token_f16,
                mmproj=_find_mmproj(first),
                has_ple=has_ple,
                mtp_model=mtp_model,
                reasoning_toggle=info.reasoning_toggle,
                repo_url=info.repo_url,
            )
            result.models.append(model)
            new_cache[cache_key] = {"signatures": signatures, "data": model.to_cache()}
            result.parsed += 1
        except GGUFError as exc:
            result.skipped.append((first, str(exc)))
        except OSError as exc:
            result.skipped.append((first, str(exc)))

    result.models.sort(key=lambda m: (m.name.lower(), m.quant.lower(), str(m.path).lower()))
    if use_cache:
        _save_cache(new_cache)
    return result
