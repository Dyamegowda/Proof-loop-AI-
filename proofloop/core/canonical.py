"""
Canonical serialisation and tamper-evident SHA-256 hash-chained evidence ledger.

Every object entering a fingerprint is normalised deterministically:
- dictionary keys sorted
- numbers normalised as fixed 6-decimal strings inside ledger digests so Python
  backend and JavaScript Web Crypto verification produce byte-identical hashes
- NaN/Infinity encoded explicitly; numpy scalars/arrays converted to JSON primitives
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

GENESIS_HASH = "0" * 64


def _normalise(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _normalise(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_normalise(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_normalise(v) for v in value)
    if isinstance(value, Path):
        return value.as_posix()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _normalise(dataclasses.asdict(value))
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _normalise(value.tolist())
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return round(value, 12)
    return value


def _fixed_numbers(value: Any) -> Any:
    """Normalises numbers as fixed 6-decimal strings for cross-runtime Python/JS hashing."""
    if isinstance(value, bool):
        return value
    if isinstance(value, dict):
        return {str(k): _fixed_numbers(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_fixed_numbers(v) for v in value]
    if isinstance(value, (np.integer, int)):
        return f"{float(value):.6f}"
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if math.isnan(number):
            return "NaN"
        if math.isinf(number):
            return "Infinity" if number > 0 else "-Infinity"
        if number == 0:
            return "0.000000"
        return f"{number:.6f}"
    return value


def canonical_json(payload: Any) -> str:
    """Stable compact JSON string used for content hashing."""
    return json.dumps(_normalise(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_hash(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def evidence_hash(kind: str, label: str, payload: Any, prev_hash: str) -> str:
    """Digest used by the evidence ledger; byte-identical in Python and browser Web Crypto."""
    return content_hash(
        {
            "kind": kind,
            "label": label,
            "payload": _fixed_numbers(payload),
            "prev_hash": prev_hash,
        }
    )


def json_safe(value: Any) -> Any:
    """Recursively converts numpy/Path/tuple objects into JSON-native primitives."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        num = float(value)
        return None if (math.isnan(num) or math.isinf(num)) else num
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return value.as_posix()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return json_safe(dataclasses.asdict(value))
    return value


def array_fingerprint(*arrays: Any) -> str:
    """Content hash of tabular arrays/DataFrames independent of memory layout."""
    digest = hashlib.sha256()
    for array in arrays:
        arr = np.ascontiguousarray(np.asarray(array))
        digest.update(str(arr.shape).encode())
        digest.update(str(arr.dtype.kind).encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def build_hash_ledger(records: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], str]:
    """
    Constructs a tamper-evident hash chain from raw records of {kind, label, payload}.
    Returns (chained_entries, root_hash).
    """
    chain: List[Dict[str, Any]] = []
    prev = GENESIS_HASH
    for idx, rec in enumerate(records):
        kind = str(rec.get("kind", "step"))
        label = str(rec.get("label", f"step_{idx}"))
        payload = json_safe(rec.get("payload", {}))
        digest = evidence_hash(kind, label, payload, prev)
        chain.append({
            "seq": idx + 1,
            "kind": kind,
            "label": label,
            "payload": payload,
            "prev_hash": prev,
            "hash": digest,
        })
        prev = digest
    return chain, prev
