"""Deterministic canonical JSON serialization and SHA-256 hashing utilities.

This implements the IncuBrix project-defined canonical JSON serialization format
(UTF-8, `ensure_ascii=False`, compact separators `(",", ":")`, sorted string keys,
`allow_nan=False`, `-0.0` preserved, no Unicode normalization, Pydantic models
dumped via `model_dump(mode="json")`). It does not claim RFC 8785/JCS compatibility.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

from shared.contracts.models import TimelineState


def _check_raw_model_fields(value: object) -> None:
    """Reject sets/frozensets and non-string mapping keys prior to `model_dump(mode="json")`."""
    if isinstance(value, (set, frozenset)):
        raise TypeError(
            f"Unordered collection type {type(value).__name__!r} is not allowed in canonical JSON."
        )
    if isinstance(value, BaseModel):
        for field_name in type(value).model_fields:
            _check_raw_model_fields(getattr(value, field_name))
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"Mapping keys must be str for canonical JSON, got {type(key).__name__}."
                )
            _check_raw_model_fields(item)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _check_raw_model_fields(item)


def _normalize_value(value: object) -> Any:
    """Recursively convert supported Python/Pydantic objects into canonical JSON structures."""
    if isinstance(value, BaseModel):
        _check_raw_model_fields(value)
        return _normalize_value(value.model_dump(mode="json"))

    if value is None or isinstance(value, (bool, str)):
        return value

    if isinstance(value, int):
        return value

    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float value is not allowed in canonical JSON: {value!r}.")
        return value

    if isinstance(value, (set, frozenset)):
        raise TypeError(
            f"Unordered collection type {type(value).__name__!r} is not allowed in canonical JSON."
        )

    if isinstance(value, Mapping):
        for key in value:
            if not isinstance(key, str):
                raise TypeError(
                    f"Mapping keys must be str for canonical JSON, got {type(key).__name__}."
                )
        return {key: _normalize_value(value[key]) for key in sorted(value.keys())}

    if isinstance(value, (list, tuple)):
        return [_normalize_value(item) for item in value]

    raise TypeError(
        f"Unsupported object of type {type(value).__name__!r} for canonical JSON serialization."
    )


def canonical_json_text(value: object) -> str:
    """Return deterministic canonical JSON text."""
    normalized = _normalize_value(value)
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_json_bytes(value: object) -> bytes:
    """Return canonical JSON encoded as UTF-8."""
    return canonical_json_text(value).encode("utf-8")


def canonical_sha256(value: object) -> str:
    """Return the SHA-256 digest of canonical JSON bytes."""
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def compute_timeline_hash(state: TimelineState) -> str:
    """Compute the hash of the complete timeline state, excluding timeline_hash."""
    if not isinstance(state, TimelineState):
        raise TypeError(f"Expected TimelineState instance, got {type(state).__name__}.")
    _check_raw_model_fields(state)
    dumped = state.model_dump(mode="json")
    dumped.pop("timeline_hash", None)
    return canonical_sha256(dumped)


def verify_timeline_hash(state: TimelineState) -> bool:
    """Check whether the stored timeline_hash matches the computed digest."""
    if not isinstance(state, TimelineState):
        raise TypeError(f"Expected TimelineState instance, got {type(state).__name__}.")
    return hmac.compare_digest(compute_timeline_hash(state), state.timeline_hash)
