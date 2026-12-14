"""Tests and mutation checks for Centralized Star Communication Ledger."""

import hashlib
from pathlib import Path

import pytest

from src.client.node import Node
from src.server.server import FederatedServer
from src.server.service import FederatedServerServicer
from src.transport.client import FederatedClient
from src.transport.ledger import (
    StarCommLedger,
    StarLedgerEntry,
    load_star_ledger,
    verify_round_integrity,
    verify_star_edges,
)


def test_star_ledger_records_live_grpc_edges_and_checksums(tmp_path: Path) -> None:
    """Live 4-client 2-round Star RPCs record matching SHA-256 across server & clients."""
    srv_ledger = StarCommLedger()
    servicer = FederatedServerServicer(ledger=srv_ledger)
    server = FederatedServer(host="127.0.0.1", port=0, servicer=servicer, ledger=srv_ledger)
    server.start()
    server_addr = f"127.0.0.1:{server.bound_port}"

    client_ledgers: dict[str, StarCommLedger] = {}
    nodes: list[Node] = []
    transports: list[FederatedClient] = []
    try:
        for i in range(4):
            cid = f"client_{i}"
            cl = StarCommLedger()
            client_ledgers[cid] = cl
            t = FederatedClient(target=server_addr, ledger=cl)
            n = Node(node_id=cid, host="127.0.0.1", port=0, transport=t, ledger=cl)
            assert n.register().success
            transports.append(t)
            nodes.append(n)

        for r in (1, 2):
            payload = f"round-{r}-dummy-bytes".encode("utf-8")
            responses = server.trigger_round(
                round_id=r, weights=payload, epochs=1, timeout=10.0, aggregate=False
            )
            assert len(responses) == 4
            assert all(res.success and res.weights == payload for res in responses)

        merged = list(srv_ledger.entries())
        for cl in client_ledgers.values():
            merged.extend(cl.entries())

        allowed = {f"client_{i}" for i in range(4)}
        edge_errors = verify_star_edges(merged, allowed_clients=allowed)
        assert edge_errors == [], f"Unexpected Star edge violations: {edge_errors}"

        integrity_errors = verify_round_integrity(
            merged, clients=sorted(allowed), rounds=[1, 2], require_client_observers=True
        )
        assert integrity_errors == [], f"Integrity mismatch: {integrity_errors}"

        # JSON save & reload fidelity
        out_path = srv_ledger.save_json(tmp_path / "server_ledger.json")
        reloaded = load_star_ledger(out_path)
        assert len(reloaded) == len(srv_ledger.entries())
        assert reloaded[0].payload_sha256 == srv_ledger.entries()[0].payload_sha256
    finally:
        for n in nodes:
            n.stop(grace=0)
        for t in transports:
            t.close()
        server.stop(grace=0)


def test_star_ledger_mutation_rejects_peer_to_peer_edge() -> None:
    """Mutation: any direct client_i -> client_j edge must violate verify_star_edges."""
    bad_entries = [
        StarLedgerEntry(
            timestamp="2026-01-01T00:00:00Z",
            round_id=1,
            sender="client_0",
            receiver="client_1",
            rpc_method="TrainRound_Request",
            payload_size=16,
            payload_sha256="a" * 64,
            status="OK",
            observer="client:client_0",
        )
    ]
    errors = verify_star_edges(bad_entries, allowed_clients={"client_0", "client_1"})
    assert errors, "Mutation failed: peer-to-peer edge client_0 -> client_1 was not rejected!"
    assert "client_0" in errors[0] and "client_1" in errors[0]


def test_star_ledger_mutation_rejects_self_loop_and_sha_mismatch() -> None:
    """Mutation: self-loops and tampered payload_sha256 must fail verification loudly."""
    self_loop = [
        StarLedgerEntry(
            timestamp="2026-01-01T00:00:00Z",
            round_id=1,
            sender="server",
            receiver="server",
            rpc_method="TrainRound_Request",
            payload_size=8,
            payload_sha256="b" * 64,
            status="OK",
            observer="server",
        )
    ]
    assert verify_star_edges(self_loop)

    sha_ok = hashlib.sha256(b"hello").hexdigest()
    sha_tampered = hashlib.sha256(b"corrupted").hexdigest()
    corrupted_entries = [
        StarLedgerEntry(
            timestamp="2026-01-01T00:00:01Z",
            round_id=1,
            sender="server",
            receiver="client_0",
            rpc_method="TrainRound_Request",
            payload_size=5,
            payload_sha256=sha_ok,
            status="OK",
            observer="server",
        ),
        StarLedgerEntry(
            timestamp="2026-01-01T00:00:02Z",
            round_id=1,
            sender="client_0",
            receiver="server",
            rpc_method="TrainRound_Response",
            payload_size=5,
            payload_sha256=sha_tampered,
            status="OK",
            observer="server",
        ),
    ]
    integrity_errors = verify_round_integrity(
        corrupted_entries, clients=["client_0"], rounds=[1], require_client_observers=False
    )
    assert integrity_errors, "Mutation failed: tampered SHA-256 was not detected!"
