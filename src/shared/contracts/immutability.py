"""Deep immutability primitives for frozen Pydantic v2 contract models.

Pydantic's `frozen=True` only prevents attribute reassignment on the model itself;
nested Python `list` and `dict` objects remain mutable unless explicitly frozen.
`FrozenList` (a `list` subclass) and `FrozenDict` (a `dict` subclass) block all
in-place mutations with `TypeError` while preserving native `isinstance(..., list|dict)`
compatibility with Pydantic v2 `strict=True`, `model_dump()`, `model_dump_json()`,
and `json.dumps()`.

`StrictContractModel.model_copy()` is overridden so that copy/update operations
always run full Pydantic v2 validation (including field validators, cross-field
validators, and `extra="forbid"`) followed by recursive deep freezing.

Unsupported escape hatches:
`model_construct()` and direct `object.__setattr__()` intentionally bypass
validation and immutability in Pydantic/Python and must never be used in
application code.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any, NoReturn, Self

from pydantic import BaseModel, ConfigDict


def _immutable_error(type_name: str) -> NoReturn:
    raise TypeError(f"{type_name} is immutable and cannot be modified in place.")


class FrozenList(list[Any]):
    """Deeply immutable list subclass preserving JSON array serialization."""

    def __setitem__(self, index: Any, value: Any) -> NoReturn:
        _immutable_error("FrozenList")

    def __delitem__(self, index: Any) -> NoReturn:
        _immutable_error("FrozenList")

    def append(self, item: Any) -> NoReturn:
        _immutable_error("FrozenList")

    def extend(self, iterable: Any) -> NoReturn:
        _immutable_error("FrozenList")

    def insert(self, index: Any, item: Any) -> NoReturn:
        _immutable_error("FrozenList")

    def pop(self, index: Any = -1) -> NoReturn:
        _immutable_error("FrozenList")

    def remove(self, value: Any) -> NoReturn:
        _immutable_error("FrozenList")

    def clear(self) -> NoReturn:
        _immutable_error("FrozenList")

    def reverse(self) -> NoReturn:
        _immutable_error("FrozenList")

    def sort(self, *args: Any, **kwargs: Any) -> NoReturn:
        _immutable_error("FrozenList")

    def __iadd__(self, other: Any) -> NoReturn:
        _immutable_error("FrozenList")

    def __imul__(self, other: Any) -> NoReturn:
        _immutable_error("FrozenList")

    def __copy__(self) -> FrozenList:
        return FrozenList(list.__iter__(self))

    def __deepcopy__(self, memo: dict[int, Any]) -> FrozenList:
        return FrozenList(copy.deepcopy(x, memo) for x in list.__iter__(self))


class FrozenDict(dict[Any, Any]):
    """Deeply immutable dict subclass preserving JSON object serialization."""

    def __setitem__(self, key: Any, value: Any) -> NoReturn:
        _immutable_error("FrozenDict")

    def __delitem__(self, key: Any) -> NoReturn:
        _immutable_error("FrozenDict")

    def pop(self, *args: Any, **kwargs: Any) -> NoReturn:
        _immutable_error("FrozenDict")

    def popitem(self) -> NoReturn:
        _immutable_error("FrozenDict")

    def clear(self) -> NoReturn:
        _immutable_error("FrozenDict")

    def update(self, *args: Any, **kwargs: Any) -> NoReturn:
        _immutable_error("FrozenDict")

    def setdefault(self, *args: Any, **kwargs: Any) -> NoReturn:
        _immutable_error("FrozenDict")

    def __ior__(self, other: Any) -> NoReturn:
        _immutable_error("FrozenDict")

    def __copy__(self) -> FrozenDict:
        return FrozenDict(dict.items(self))

    def __deepcopy__(self, memo: dict[int, Any]) -> FrozenDict:
        return FrozenDict(
            {copy.deepcopy(k, memo): copy.deepcopy(v, memo) for k, v in dict.items(self)}
        )


def deep_freeze(value: Any) -> Any:
    """Recursively convert mutable collections/mappings into FrozenList/FrozenDict."""
    if isinstance(value, FrozenDict):
        return value
    if isinstance(value, dict):
        return FrozenDict({k: deep_freeze(v) for k, v in value.items()})
    if isinstance(value, FrozenList):
        return value
    if isinstance(value, list):
        return FrozenList(deep_freeze(v) for v in value)
    if isinstance(value, tuple):
        return tuple(deep_freeze(v) for v in value)
    if isinstance(value, set):
        return frozenset(deep_freeze(v) for v in value)
    return value


class StrictContractModel(BaseModel):
    """Base contract model: strict typing, no extra fields, deeply immutable."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    def model_post_init(self, __context: Any, /) -> None:
        for field_name in type(self).model_fields:
            current_val = getattr(self, field_name)
            frozen_val = deep_freeze(current_val)
            if frozen_val is not current_val:
                object.__setattr__(self, field_name, frozen_val)

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        """Return a validated, deeply immutable copy of this contract model.

        When `update` is provided, merges updates with current field values and
        re-validates through `model_validate()` so field types, `extra="forbid"`,
        cross-field validators, and `model_post_init()` deep freezing are all enforced.
        """
        if update is None:
            copied = super().model_copy(deep=deep)
            for field_name in type(self).model_fields:
                current_val = getattr(copied, field_name)
                frozen_val = deep_freeze(current_val)
                if frozen_val is not current_val:
                    object.__setattr__(copied, field_name, frozen_val)
            return copied

        if not isinstance(update, Mapping):
            raise TypeError("update must be a mapping of field names to values.")

        data: dict[str, Any] = {}
        for field_name in type(self).model_fields:
            val = getattr(self, field_name)
            data[field_name] = copy.deepcopy(val) if deep else val

        for key, value in update.items():
            data[key] = copy.deepcopy(value) if deep else value

        return type(self).model_validate(data)
