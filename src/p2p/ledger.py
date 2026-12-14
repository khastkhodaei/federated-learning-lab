"""Thread-safe message ledger and SHA-256 accounting for P2P rounds."""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import threading
from typing import Any


def sha256_bytes(payload_bytes: bytes) -> str:
    """Returns lowercase hex SHA-256 digest of opaque payload bytes."""
    return hashlib.sha256(payload_bytes).hexdigest()


@dataclass(frozen=True)
class LedgerEntry:
    """Single sent or received message record."""

    round_id: int
    sender: str
    receiver: str
    num_bytes: int
    sha256: str
    direction: str  # "sent" or "received"

    def canonical_tuple(self) -> tuple[int, str, str, str, int, str]:
        return (
            self.round_id,
            self.sender,
            self.receiver,
            self.direction,
            self.num_bytes,
            self.sha256,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MessageLedger:
    """Thread-safe append-only ledger of P2P message transfers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: list[LedgerEntry] = []

    def record(
        self,
        round_id: int,
        sender: str,
        receiver: str,
        payload_bytes: bytes,
        direction: str,
    ) -> LedgerEntry:
        if direction not in ("sent", "received"):
            raise ValueError(f"direction must be 'sent' or 'received', got '{direction}'.")
        entry = LedgerEntry(
            round_id=int(round_id),
            sender=str(sender),
            receiver=str(receiver),
            num_bytes=len(payload_bytes),
            sha256=sha256_bytes(payload_bytes),
            direction=direction,
        )
        with self._lock:
            self._entries.append(entry)
        return entry

    def extend_entries(self, entries: list[LedgerEntry]) -> None:
        with self._lock:
            self._entries.extend(entries)

    @property
    def entries(self) -> list[LedgerEntry]:
        with self._lock:
            return list(self._entries)

    def canonical_rows(self) -> list[tuple[int, str, str, str, int, str]]:
        """Returns deterministically sorted rows across all recorded entries."""
        with self._lock:
            rows = [e.canonical_tuple() for e in self._entries]
        rows.sort()
        return rows

    def merged_round_rows(self) -> list[dict[str, Any]]:
        """Returns sorted per-(round, sender, receiver) rows pairing sent and received records."""
        entries = self.entries
        sent_map: dict[tuple[int, str, str], LedgerEntry] = {}
        recv_map: dict[tuple[int, str, str], LedgerEntry] = {}
        for entry in entries:
            key = (entry.round_id, entry.sender, entry.receiver)
            if entry.direction == "sent":
                sent_map[key] = entry
            elif entry.direction == "received":
                recv_map[key] = entry

        all_keys = sorted(set(sent_map.keys()) | set(recv_map.keys()))
        merged: list[dict[str, Any]] = []
        for key in all_keys:
            s_ent = sent_map.get(key)
            r_ent = recv_map.get(key)
            merged.append(
                {
                    "round": key[0],
                    "sender": key[1],
                    "receiver": key[2],
                    "num_bytes": s_ent.num_bytes if s_ent else (r_ent.num_bytes if r_ent else 0),
                    "sent_sha256": s_ent.sha256 if s_ent else None,
                    "received_sha256": r_ent.sha256 if r_ent else None,
                    "hash_match": (
                        s_ent is not None
                        and r_ent is not None
                        and s_ent.sha256 == r_ent.sha256
                        and s_ent.num_bytes == r_ent.num_bytes
                    ),
                }
            )
        return merged

    def save_json(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "entries": [
                e.to_dict()
                for e in sorted(self.entries, key=lambda x: x.canonical_tuple())
            ],
            "summary_table": self.merged_round_rows(),
        }
        with open(dest, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return dest
