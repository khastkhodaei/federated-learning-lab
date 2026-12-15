"""Infrastructure-level communication ledger and Star-topology verifier.

Records raw RPC communication metadata without inspecting or coupling to any
machine learning model, tensor structure, or aggregation strategy.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import threading
from typing import Any


@dataclass(frozen=True)
class StarLedgerEntry:
    """Immutable record of a single centralized Star RPC event."""

    timestamp: str
    round_id: int
    sender: str
    receiver: str
    rpc_method: str
    payload_size: int
    payload_sha256: str
    status: str
    observer: str = "server"


def compute_sha256(payload: bytes) -> str:
    """Returns lowercase hex SHA-256 digest for opaque payload bytes."""
    return hashlib.sha256(payload).hexdigest()


class StarCommLedger:
    """Thread-safe recorder of centralized RPC events (server and/or client view)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: list[StarLedgerEntry] = []

    def record(
        self,
        *,
        sender: str,
        receiver: str,
        rpc_method: str,
        payload_bytes: bytes,
        status: str = "OK",
        round_id: int = 0,
        observer: str = "server",
    ) -> StarLedgerEntry:
        """Hashes raw payload bytes and appends a timestamped StarLedgerEntry."""
        return self.record_hash(
            sender=sender,
            receiver=receiver,
            rpc_method=rpc_method,
            payload_size=len(payload_bytes),
            payload_sha256=compute_sha256(payload_bytes),
            status=status,
            round_id=round_id,
            observer=observer,
        )

    def record_hash(
        self,
        *,
        sender: str,
        receiver: str,
        rpc_method: str,
        payload_size: int,
        payload_sha256: str,
        status: str = "OK",
        round_id: int = 0,
        observer: str = "server",
    ) -> StarLedgerEntry:
        """Appends a timestamped StarLedgerEntry using precomputed size and digest."""
        entry = StarLedgerEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            round_id=int(round_id),
            sender=str(sender),
            receiver=str(receiver),
            rpc_method=str(rpc_method),
            payload_size=int(payload_size),
            payload_sha256=str(payload_sha256),
            status=str(status),
            observer=str(observer),
        )
        with self._lock:
            self._entries.append(entry)
        return entry

    def entries(self) -> list[StarLedgerEntry]:
        """Returns a thread-safe snapshot of recorded ledger entries."""
        with self._lock:
            return list(self._entries)

    def save_json(
        self,
        path: str | Path,
        rounds: Sequence[dict[str, Any]] | None = None,
    ) -> Path:
        """Writes all recorded entries (and optional per-round metadata) to JSON on disk."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        snapshot = [asdict(item) for item in self.entries()]
        payload: dict[str, Any] = {"entries": snapshot}
        if rounds is not None:
            payload["rounds"] = list(rounds)
        with open(dest, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return dest


def load_star_ledger(path: str | Path) -> list[StarLedgerEntry]:
    """Loads StarLedgerEntry objects from a JSON ledger file."""
    with open(path, "r", encoding="utf-8") as f:
        raw: dict[str, Any] = json.load(f)
    return [StarLedgerEntry(**item) for item in raw.get("entries", [])]


def verify_star_edges(
    entries: Sequence[StarLedgerEntry],
    allowed_clients: set[str] | None = None,
) -> list[str]:
    """Verifies every ledger entry connects 'server' and a distinct valid client."""
    violations: list[str] = []
    for idx, entry in enumerate(entries):
        if not entry.sender or not entry.receiver:
            violations.append(
                f"entry[{idx}] has empty endpoint: {entry.sender!r} -> {entry.receiver!r}"
            )
            continue
        if entry.sender == entry.receiver:
            violations.append(
                f"entry[{idx}] self-loop forbidden: {entry.sender} -> {entry.receiver}"
            )
            continue
        if entry.sender != "server" and entry.receiver != "server":
            violations.append(
                f"entry[{idx}] non-star peer edge forbidden: {entry.sender} -> {entry.receiver}"
            )
            continue
        if allowed_clients is not None:
            peer = entry.receiver if entry.sender == "server" else entry.sender
            if peer not in allowed_clients:
                violations.append(
                    f"entry[{idx}] unexpected endpoint {peer!r} (edge {entry.sender} -> {entry.receiver})"
                )
    return violations


def verify_round_integrity(
    entries: Sequence[StarLedgerEntry],
    clients: Sequence[str],
    rounds: Sequence[int],
    require_client_observers: bool = False,
) -> list[str]:
    """Verifies per-round request/response existence and SHA-256 payload fidelity."""
    errors: list[str] = []
    by_key: dict[tuple[int, str, str, str, str], list[StarLedgerEntry]] = {}
    for entry in entries:
        key = (
            entry.round_id,
            entry.rpc_method,
            entry.sender,
            entry.receiver,
            "server" if entry.observer == "server" else "client",
        )
        by_key.setdefault(key, []).append(entry)

    for round_id in rounds:
        for cid in clients:
            srv_reqs = [
                e
                for e in by_key.get((round_id, "TrainRound_Request", "server", cid, "server"), [])
                if e.status == "OK"
            ]
            srv_resps = [
                e
                for e in by_key.get((round_id, "TrainRound_Response", cid, "server", "server"), [])
                if e.status == "OK"
            ]
            if len(srv_reqs) != 1:
                errors.append(
                    f"round {round_id} client {cid}: expected 1 OK server TrainRound_Request, found {len(srv_reqs)}"
                )
                continue
            if len(srv_resps) != 1:
                errors.append(
                    f"round {round_id} client {cid}: expected 1 OK server TrainRound_Response, found {len(srv_resps)}"
                )
                continue

            req_entry = srv_reqs[0]
            resp_entry = srv_resps[0]
            if (
                req_entry.payload_size != resp_entry.payload_size
                or req_entry.payload_sha256 != resp_entry.payload_sha256
            ):
                errors.append(
                    f"round {round_id} client {cid}: payload mismatch between server send "
                    f"({req_entry.payload_size}B {req_entry.payload_sha256[:12]}) and server recv "
                    f"({resp_entry.payload_size}B {resp_entry.payload_sha256[:12]})"
                )

            if require_client_observers:
                cli_reqs = [
                    e
                    for e in by_key.get((round_id, "TrainRound_Request", "server", cid, "client"), [])
                    if e.status == "OK"
                ]
                cli_resps = [
                    e
                    for e in by_key.get((round_id, "TrainRound_Response", cid, "server", "client"), [])
                    if e.status == "OK"
                ]
                if len(cli_reqs) != 1 or len(cli_resps) != 1:
                    errors.append(
                        f"round {round_id} client {cid}: missing client observer entries "
                        f"(req={len(cli_reqs)}, resp={len(cli_resps)})"
                    )
                    continue
                if cli_reqs[0].payload_sha256 != req_entry.payload_sha256:
                    errors.append(
                        f"round {round_id} client {cid}: client recv SHA {cli_reqs[0].payload_sha256[:12]} "
                        f"!= server send SHA {req_entry.payload_sha256[:12]}"
                    )
                if cli_resps[0].payload_sha256 != resp_entry.payload_sha256:
                    errors.append(
                        f"round {round_id} client {cid}: client send SHA {cli_resps[0].payload_sha256[:12]} "
                        f"!= server recv SHA {resp_entry.payload_sha256[:12]}"
                    )
    return errors
