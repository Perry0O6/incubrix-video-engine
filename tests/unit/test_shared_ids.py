"""Unit tests for reusable identifier and SHA-256 validation (`shared.ids`)."""

from __future__ import annotations

import pytest

from shared.ids import validate_id, validate_sha256


@pytest.mark.parametrize(
    "valid_id",
    [
        "a",
        "0",
        "seg_0001",
        "ev_0001:op_0",
        "seg_0001.d17_0_0",
        "A-Z_0.9:id",
        "a" * 128,
    ],
)
def test_validate_id_accepts_valid_identifiers_and_returns_original(valid_id: str) -> None:
    result = validate_id(valid_id)
    assert result == valid_id
    assert result is valid_id


@pytest.mark.parametrize(
    "invalid_id",
    [
        "",
        " ",
        "_leading_underscore",
        "-leading-hyphen",
        ".leading.dot",
        ":leading:colon",
        "has space",
        "has/slash",
        "ev_1\n",
        "a" * 129,
    ],
)
def test_validate_id_rejects_invalid_strings(invalid_id: str) -> None:
    with pytest.raises(ValueError):
        validate_id(invalid_id)


@pytest.mark.parametrize("non_str", [None, 123, 1.5, True, ["ev_1"], {"id": "ev_1"}, b"ev_1"])
def test_validate_id_rejects_non_string_types(non_str: object) -> None:
    with pytest.raises(TypeError):
        validate_id(non_str)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "valid_digest",
    [
        "0" * 64,
        "a" * 64,
        "0123456789abcdef" * 4,
        "43258cff783fe7036d8a43033f830adfc60ec037382473548ac742b888292777",
    ],
)
def test_validate_sha256_accepts_valid_digests_and_returns_original(valid_digest: str) -> None:
    result = validate_sha256(valid_digest)
    assert result == valid_digest
    assert result is valid_digest


@pytest.mark.parametrize(
    "invalid_digest",
    [
        "",
        "a" * 63,
        "a" * 65,
        "A" * 64,
        "g" * 64,
        ("0" * 63) + " ",
        ("a" * 64) + "\n",
    ],
)
def test_validate_sha256_rejects_invalid_strings(invalid_digest: str) -> None:
    with pytest.raises(ValueError):
        validate_sha256(invalid_digest)


@pytest.mark.parametrize("non_str", [None, 0, True, b"a" * 64, ["a" * 64]])
def test_validate_sha256_rejects_non_string_types(non_str: object) -> None:
    with pytest.raises(TypeError):
        validate_sha256(non_str)  # type: ignore[arg-type]
