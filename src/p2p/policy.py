"""Transport policy seam for future bandwidth, rate, or data-limit controls."""

from typing import Protocol


class TransportPolicy(Protocol):
    """Hook invoked immediately before sending and upon receiving opaque payload bytes."""

    def before_send(
        self, sender: str, receiver: str, round_id: int, payload_bytes: bytes
    ) -> bytes:
        """Inspects or throttles outgoing payload bytes before gRPC transmission."""
        ...

    def before_receive(
        self, sender: str, receiver: str, round_id: int, payload_bytes: bytes
    ) -> bytes:
        """Inspects or validates incoming payload bytes upon gRPC delivery."""
        ...


class NoOpTransportPolicy:
    """Phase 1 default policy: passes opaque bytes through unmodified without limits."""

    def before_send(
        self, sender: str, receiver: str, round_id: int, payload_bytes: bytes
    ) -> bytes:
        return payload_bytes

    def before_receive(
        self, sender: str, receiver: str, round_id: int, payload_bytes: bytes
    ) -> bytes:
        return payload_bytes
