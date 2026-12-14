"""TDD tests for Phase 1 P2P gRPC communication layer."""

from collections import Counter
from pathlib import Path

import pytest

from src.p2p.compose import build_compose_dict
from src.p2p.harness import RoundHarness, assert_edge_confinement
from src.p2p.matrix import (
    TopologyMatrix,
    generate_fully_connected_matrix,
    generate_random_fixed_matrix,
    generate_ring_matrix,
    load_matrix,
)
from src.p2p.node import PeerNode
from src.p2p.p2p_pb2 import StartRoundRequest


def _spin_up_grpc_cluster(
    matrix: TopologyMatrix,
    seed: int = 42,
    faulty_node_extra_targets: dict[str, list[str]] | None = None,
):
    """Spins up N real PeerNode gRPC servers on ephemeral localhost ports."""
    nodes: dict[str, PeerNode] = {}
    address_book: dict[str, str] = {}

    for nid in matrix.node_ids:
        extra = (faulty_node_extra_targets or {}).get(nid, [])
        node = PeerNode(
            node_id=nid,
            matrix=matrix,
            address_book=address_book,
            host="127.0.0.1",
            port=0,
            seed=seed,
            extra_out_neighbors=extra,
        )
        node.start()
        nodes[nid] = node
        address_book[nid] = node.address

    return nodes, address_book


def test_matrix_load_and_generators() -> None:
    ring = load_matrix(Path("configs/topologies/ring_4.json"))
    assert ring.node_ids == ("n0", "n1", "n2", "n3")
    assert ring.out_neighbors("n0") == ("n1",)
    assert ring.out_neighbors("n3") == ("n0",)
    assert ring.has_edge("n0", "n1") is True
    assert ring.has_edge("n0", "n2") is False

    undirected_ring = generate_ring_matrix(4, directed=False, seed=42)
    assert undirected_ring.is_symmetric() is True
    assert set(undirected_ring.out_neighbors("n0")) == {"n1", "n3"}

    complete = generate_fully_connected_matrix(4, seed=42)
    assert complete.is_symmetric() is True
    assert len(complete.expected_edges()) == 12

    rand_a = generate_random_fixed_matrix(5, out_degree=2, seed=99)
    rand_b = generate_random_fixed_matrix(5, out_degree=2, seed=99)
    assert rand_a.matrix == rand_b.matrix


def test_messages_only_go_along_matrix_edges() -> None:
    """Test (1): messages only go along matrix edges A[sender][receiver] == 1."""
    ring = load_matrix(Path("configs/topologies/ring_4.json"))
    nodes, address_book = _spin_up_grpc_cluster(ring, seed=42)
    try:
        harness = RoundHarness(matrix=ring, address_book=address_book)
        harness.wait_until_ready(timeout=5.0)
        ledger = harness.run_rounds(rounds=2)

        assert len(ledger.entries) > 0
        assert_edge_confinement(ledger, ring)
    finally:
        for node in nodes.values():
            node.stop()


def test_each_message_delivered_exactly_once_with_equal_hash() -> None:
    """Test (2): every expected edge is sent once, received once, with identical sha256."""
    matrix = generate_random_fixed_matrix(num_nodes=4, out_degree=2, seed=7)
    nodes, address_book = _spin_up_grpc_cluster(matrix, seed=7)
    try:
        harness = RoundHarness(matrix=matrix, address_book=address_book)
        harness.wait_until_ready(timeout=5.0)
        ledger = harness.run_rounds(rounds=3)

        expected_edges = matrix.expected_edges()
        sent = [e for e in ledger.entries if e.direction == "sent"]
        received = [e for e in ledger.entries if e.direction == "received"]

        assert len(sent) == 3 * len(expected_edges)
        assert len(received) == 3 * len(expected_edges)

        sent_by_key = {(e.round_id, e.sender, e.receiver): e for e in sent}
        recv_by_key = {(e.round_id, e.sender, e.receiver): e for e in received}

        sent_counts = Counter((e.round_id, e.sender, e.receiver) for e in sent)
        recv_counts = Counter((e.round_id, e.sender, e.receiver) for e in received)
        assert all(count == 1 for count in sent_counts.values())
        assert all(count == 1 for count in recv_counts.values())
        assert set(sent_by_key.keys()) == set(recv_by_key.keys())

        for key, s_entry in sent_by_key.items():
            r_entry = recv_by_key[key]
            assert s_entry.num_bytes == r_entry.num_bytes
            assert s_entry.num_bytes > 0
            assert s_entry.sha256 == r_entry.sha256
    finally:
        for node in nodes.values():
            node.stop()


def test_same_seed_gives_identical_log() -> None:
    """Test (3): two runs with same seed and matrix produce identical canonical logs."""
    matrix = generate_random_fixed_matrix(num_nodes=4, out_degree=2, seed=123)

    nodes_a, addr_a = _spin_up_grpc_cluster(matrix, seed=42)
    try:
        harness_a = RoundHarness(matrix=matrix, address_book=addr_a)
        harness_a.wait_until_ready(timeout=5.0)
        ledger_a = harness_a.run_rounds(rounds=2)
    finally:
        for node in nodes_a.values():
            node.stop()

    nodes_b, addr_b = _spin_up_grpc_cluster(matrix, seed=42)
    try:
        harness_b = RoundHarness(matrix=matrix, address_book=addr_b)
        harness_b.wait_until_ready(timeout=5.0)
        ledger_b = harness_b.run_rounds(rounds=2)
    finally:
        for node in nodes_b.values():
            node.stop()

    assert ledger_a.canonical_rows() == ledger_b.canonical_rows()


def test_mutation_buggy_node_talking_to_non_neighbor_fails_test_1() -> None:
    """Test (4): deliberately buggy node sends to non-neighbor -> edge confinement fails."""
    ring = load_matrix(Path("configs/topologies/ring_4.json"))
    # n0 is only allowed to send to n1; inject bug where n0 also sends to n2
    nodes, address_book = _spin_up_grpc_cluster(
        ring,
        seed=42,
        faulty_node_extra_targets={"n0": ["n2"]},
    )
    try:
        harness = RoundHarness(matrix=ring, address_book=address_book)
        harness.wait_until_ready(timeout=5.0)
        ledger = harness.run_rounds(rounds=1)

        with pytest.raises(AssertionError, match="n0.*n2|edge"):
            assert_edge_confinement(ledger, ring)
    finally:
        for node in nodes.values():
            node.stop()


def test_control_signal_and_docker_compose_from_matrix() -> None:
    """Verifies control signal carries no payload and compose creates N node containers."""
    field_names = [f.name for f in StartRoundRequest.DESCRIPTOR.fields]
    assert field_names == ["round_id"]

    ring = load_matrix(Path("configs/topologies/ring_4.json"))
    compose = build_compose_dict(
        matrix=ring,
        matrix_container_path="/app/configs/topologies/ring_4.json",
        rounds=2,
    )
    assert set(compose["services"].keys()) == {"n0", "n1", "n2", "n3", "harness"}
    assert compose["services"]["harness"]["depends_on"] == ["n0", "n1", "n2", "n3"]

