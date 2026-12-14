"""Scalar state handler for decentralized uniform consensus averaging (Step 2b)."""

from collections.abc import Mapping
import struct
from typing import Protocol


def to_float32(val: float) -> float:
    """Rounds a Python float to exact IEEE 754 single-precision float32."""
    return struct.unpack("<f", struct.pack("<f", float(val)))[0]


def pack_float32(val: float) -> bytes:
    """Packs a scalar as 4-byte little-endian IEEE 754 float32."""
    return struct.pack("<f", float(val))


def unpack_float32(raw: bytes) -> float:
    """Unpacks a 4-byte little-endian IEEE 754 float32."""
    if len(raw) != 4:
        raise ValueError(f"Expected 4 bytes for float32 scalar, got {len(raw)}.")
    return struct.unpack("<f", raw)[0]


class NodeStateHandler(Protocol):
    """Algorithm seam owned by the node, hidden behind opaque payload_bytes."""

    def serialize(self) -> bytes:
        """Serializes current local state to opaque bytes for peer exchange."""
        ...

    def aggregate(self, round_id: int, received: Mapping[str, bytes]) -> None:
        """Updates local state using received peer payloads for round_id."""
        ...


class ScalarAveragingHandler:
    """Uniform consensus averaging over a float32 scalar and received neighbor values."""

    def __init__(self, initial_value: float, include_self: bool = True) -> None:
        self.value: float = to_float32(initial_value)
        self.include_self: bool = bool(include_self)

    def serialize(self) -> bytes:
        return pack_float32(self.value)

    def aggregate(self, round_id: int, received: Mapping[str, bytes]) -> None:
        values: list[float] = []
        if self.include_self:
            values.append(self.value)
        for sender in sorted(received.keys()):
            values.append(unpack_float32(received[sender]))
        if not values:
            return
        self.value = to_float32(sum(values) / len(values))
