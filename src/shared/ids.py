"""Reusable identifier and SHA-256 validation grounded in frozen Step 0 patterns.

This module performs validation only and never generates identifiers.
"""

from __future__ import annotations

import re

from shared.contracts.models import ID_PATTERN, SHA256_PATTERN

_ID_RE = re.compile(ID_PATTERN)
_SHA256_RE = re.compile(SHA256_PATTERN)


def validate_id(value: str) -> str:
    """Validate that `value` conforms to frozen Step 0 `ID_PATTERN`.

    Raises:
        TypeError: If `value` is not a `str`.
        ValueError: If `value` does not match `ID_PATTERN`.
    """
    if not isinstance(value, str):
        raise TypeError(f"Identifier must be a str, got {type(value).__name__}.")
    if "\n" in value or _ID_RE.fullmatch(value) is None:
        raise ValueError(f"Invalid identifier {value!r}: must match {ID_PATTERN!r}.")
    return value


def validate_sha256(value: str) -> str:
    """Validate that `value` is a lowercase 64-character hexadecimal SHA-256 digest.

    Raises:
        TypeError: If `value` is not a `str`.
        ValueError: If `value` does not match `SHA256_PATTERN`.
    """
    if not isinstance(value, str):
        raise TypeError(f"SHA-256 digest must be a str, got {type(value).__name__}.")
    if "\n" in value or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"Invalid SHA-256 digest {value!r}: must match {SHA256_PATTERN!r}.")
    return value
