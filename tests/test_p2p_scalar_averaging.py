"""TDD tests for Phase 2b: scalar averaging on undirected ring_4 and mutations."""

from pathlib import Path
import struct

import pytest

from src.p2p.harness import RoundHarness, assert_edge_confinement
from src.p2p.matrix import load_matrix
from src.p2p.node import PeerNode
from src.p2p.scalar import ScalarAveragingHandler

EXPECTED_RING4_AVG = {
    "n0": 7.0 / 3.0,
    "n1": 8.0 / 3.0,
    "n2": 11.0 / 3.0,
    "n3": 10.0 / 3.0,
}
START_VALUES = {"n0": 1.0, "n1": 2.0, "n2": 5.0, "n3": 4.0}


def _spin_up_scalar_cluster(
    matrix_path: Path,
    initial_values: dict[str, float],
    include_self_map: dict[str, bool] | None = None,
    extra_out_neighbors: dict[str, list[str]] | None = None,
    extra_in_neighbors: dict[str, list[str]] | None = None,
):
    matrix = load_matrix(matrix_path)
    address_book: dict[str, str] = {}
    nodes: dict[str, PeerNode] = {}
    handlers: dict[str, ScalarAveragingHandler] = {}

    for nid in matrix.node_ids:
        handler = ScalarAveragingHandler(
            initial_value=initial_values[nid],
            include_self=(include_self_map or {}).get(nid, True),
        )
        node = PeerNode(
            node_id=nid,
            matrix=matrix,
            address_book=address_book,
            host="127.0.0.1",
            port=0,
            seed=matrix.seed,
            state_handler=handler,
            extra_out_neighbors=(extra_out_neighbors or {}).get(nid, []),
            extra_in_neighbors=(extra_in_neighbors or {}).get(nid, []),
        )
        node.start()
        nodes[nid] = node
        handlers[nid] = handler
        address_book[nid] = node.address

    return matrix, nodes, handlers, address_book


def _assert_matches_expected_averages(observed: dict[str, float]) -> None:
    for nid, expected in EXPECTED_RING4_AVG.items():
        assert observed[nid] == pytest.approx(expected, abs=1e-6), (
            f"Node {nid}: expected {expected:.6f}, got {observed[nid]:.6f}"
        )


def test_undirected_ring_4_scalar_averaging_and_ledger() -> None:
    """Undirected ring_4 averaging [1,2,5,4] -> [7/3, 8/3, 11/3, 10/3] with 32-byte ledger."""
    matrix, nodes, _, address_book = _spin_up_scalar_cluster(
        Path("configs/topologies/ring_4_undirected.json"),
        START_VALUES,
    )
    try:
        harness = RoundHarness(matrix=matrix, address_book=address_book)
        harness.wait_until_ready(timeout=5.0)
        ledger = harness.run_rounds(rounds=1)
        raw_states = harness.collect_states()
        observed = {nid: struct.unpack("<f", b)[0] for nid, b in raw_states.items()}

        assert_edge_confinement(ledger, matrix)
        rows = ledger.merged_round_rows()
        assert len(rows) == 8
        assert sum(r["num_bytes"] for r in rows) == 32
        assert all(r["num_bytes"] == 4 and r["hash_match"] for r in rows)

        _assert_matches_expected_averages(observed)
    finally:
        for node in nodes.values():
            node.stop()


def test_mutation_forget_self_value_turns_red() -> None:
    """Mutation: forgetting a node's own value in the average must fail expected values."""
    matrix, nodes, _, address_book = _spin_up_scalar_cluster(
        Path("configs/topologies/ring_4_undirected.json"),
        START_VALUES,
        include_self_map={"n0": False},
    )
    try:
        harness = RoundHarness(matrix=matrix, address_book=address_book)
        harness.wait_until_ready(timeout=5.0)
        harness.run_rounds(rounds=1)
        raw_states = harness.collect_states()
        observed = {nid: struct.unpack("<f", b)[0] for nid, b in raw_states.items()}

        # n0 forgot itself -> (2 + 4) / 2 = 3.0 instead of 7/3 = 2.3333
        assert observed["n0"] == pytest.approx(3.0, abs=1e-6)
        with pytest.raises(AssertionError, match="Node n0: expected"):
            _assert_matches_expected_averages(observed)
    finally:
        for node in nodes.values():
            node.stop()


def test_mutation_wrong_neighbor_turns_red() -> None:
    """Mutation: averaging with a non-neighbor (n2 -> n0) fails both edge check and expected avg."""
    matrix, nodes, _, address_book = _spin_up_scalar_cluster(
        Path("configs/topologies/ring_4_undirected.json"),
        START_VALUES,
        extra_out_neighbors={"n2": ["n0"]},
        extra_in_neighbors={"n0": ["n2"]},
    )
    try:
        harness = RoundHarness(matrix=matrix, address_book=address_book)
        harness.wait_until_ready(timeout=5.0)
        ledger = harness.run_rounds(rounds=1)
        raw_states = harness.collect_states()
        observed = {nid: struct.unpack("<f", b)[0] for nid, b in raw_states.items()}

        with pytest.raises(AssertionError, match="n2 -> n0"):
            assert_edge_confinement(ledger, matrix)

        # n0 averaged (1 + 2 + 4 + 5) / 4 = 3.0 instead of 7/3 = 2.3333
        assert observed["n0"] == pytest.approx(3.0, abs=1e-6)
        with pytest.raises(AssertionError, match="Node n0: expected"):
            _assert_matches_expected_averages(observed)
    finally:
        for node in nodes.values():
            node.stop()
