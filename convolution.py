"""Exact linear convolution of nonnegative integer coefficient vectors."""

from operator import index
from typing import Iterable, SupportsIndex

__all__ = ["convolve_nonnegative"]


def _coefficient(value: SupportsIndex) -> int:
    coefficient = index(value)
    if coefficient < 0:
        raise ValueError("convolution coefficients must be nonnegative")
    return coefficient


def _pack(values: tuple[int, ...], slot_bytes: int) -> int:
    if slot_bytes == 1:
        return int.from_bytes(bytes(values), "little")

    packed = bytearray(slot_bytes * len(values))
    for i, value in enumerate(values):
        if value:
            offset = i * slot_bytes
            size = (value.bit_length() + 7) // 8
            packed[offset:offset + size] = value.to_bytes(size, "little")
    return int.from_bytes(packed, "little")


def convolve_nonnegative(
    left: Iterable[SupportsIndex], right: Iterable[SupportsIndex]
) -> list[int]:
    """Multiply coefficient vectors in ascending degree order, exactly.

    An empty input gives ``[]``. Otherwise the result has length
    ``len(left) + len(right) - 1``, including any trailing zeros. Coefficients
    must support ``operator.index`` and be nonnegative.
    """
    a = tuple(_coefficient(value) for value in left)
    b = tuple(_coefficient(value) for value in right)
    if not a or not b:
        return []

    size = len(a) + len(b) - 1
    max_a, max_b = max(a), max(b)
    if not max_a or not max_b:
        return [0] * size

    # Every output coefficient has at most min(len(a), len(b)) terms.
    # Choose a power-of-256 radix strictly greater than the largest possible
    # coefficient, so no contribution can carry into the adjacent slot.
    bound = min(len(a), len(b)) * max_a * max_b
    slot_bytes = (bound.bit_length() + 7) // 8
    encoded = (_pack(a, slot_bytes) * _pack(b, slot_bytes)).to_bytes(
        size * slot_bytes, "little"
    )
    if slot_bytes == 1:
        return list(encoded)

    packed = memoryview(encoded)
    return [
        int.from_bytes(packed[offset:offset + slot_bytes], "little")
        for offset in range(0, len(packed), slot_bytes)
    ]
