"""TDD tests for Phase 2a: large gRPC payloads (1 MB, 10 MB, 50 MB)."""

from pathlib import Path

import pytest

from src.p2p.harness import RoundHarness, assert_edge_confinement
from src.p2p.matrix import load_matrix
from src.p2p.node import PeerNode


@pytest.mark.parametrize("size_mb", [1, 10, 50])
def test_large_payload_over_grpc_matches_bytes_and_sha256(size_mb: int) -> None:
    """Payloads up to 50 MB must transfer intact over gRPC with matching sha256."""
    num_bytes = size_mb * 1024 * 1024
    ring = load_matrix(Path("configs/topologies/ring_4.json"))
    address_book: dict[str, str] = {}
    nodes: dict[str, PeerNode] = {}

    for nid in ring.node_ids:
        node = PeerNode(
            node_id=nid,
            matrix=ring,
            address_book=address_book,
            host="127.0.0.1",
            port=0,
            seed=42,
            payload_bytes=num_bytes,
        )
        node.start()
        nodes[nid] = node
        address_book[nid] = node.address

    try:
        harness = RoundHarness(matrix=ring, address_book=address_book, rpc_timeout=60.0)
        harness.wait_until_ready(timeout=5.0)
        ledger = harness.run_rounds(rounds=1)

        assert_edge_confinement(ledger, ring)
        rows = ledger.merged_round_rows()
        assert len(rows) == 4
        assert harness.round_durations[1] > 0.0
        for row in rows:
            assert row["num_bytes"] == num_bytes
            assert row["hash_match"] is True
    finally:
        for node in nodes.values():
            node.stop()
