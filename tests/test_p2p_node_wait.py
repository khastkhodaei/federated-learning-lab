"""TDD tests for node-level in-neighbor wait, early-round buffering, and churn ledger."""

from pathlib import Path
import struct

import pytest

from src.p2p.harness import RoundHarness, assert_edge_confinement
from src.p2p.matrix import load_matrix
from src.p2p.node import PeerNode
from src.p2p.p2p_pb2 import PeerMessage
from src.p2p.scalar import ScalarAveragingHandler, pack_float32


def _spin_up_cluster(
    matrix_path: Path,
    initial_values: dict[str, float],
    silent_rounds: dict[str, set[int]] | None = None,
    churn_mode: bool = False,
    wait_timeout: float = 0.5,
):
    matrix = load_matrix(matrix_path)
    address_book: dict[str, str] = {}
    nodes: dict[str, PeerNode] = {}

    for nid in matrix.node_ids:
        handler = ScalarAveragingHandler(initial_value=initial_values[nid])
        node = PeerNode(
            node_id=nid,
            matrix=matrix,
            address_book=address_book,
            host="127.0.0.1",
            port=0,
            seed=matrix.seed,
            state_handler=handler,
            silent_rounds=(silent_rounds or {}).get(nid, set()),
            churn_mode=churn_mode,
            wait_timeout=wait_timeout,
        )
        node.start()
        nodes[nid] = node
        address_book[nid] = node.address

    return matrix, nodes, address_book


def test_future_round_message_buffered_not_mixed_into_current_round() -> None:
    """Early round-2 message delivered before round 1 must not pollute round 1 averaging."""
    start_vals = {"n0": 1.0, "n1": 2.0, "n2": 5.0, "n3": 4.0}
    matrix, nodes, address_book = _spin_up_cluster(
        Path("configs/topologies/ring_4_undirected.json"),
        start_vals,
    )
    try:
        # Deliver an early round-2 message from n1 to n0 with extreme value 999.0
        nodes["n0"].on_deliver_message(
            PeerMessage(
                sender="n1",
                receiver="n0",
                round_id=2,
                payload_bytes=pack_float32(999.0),
            )
        )

        harness = RoundHarness(matrix=matrix, address_book=address_book)
        harness.wait_until_ready(timeout=5.0)
        harness.run_rounds(rounds=1)

        raw_states = harness.collect_states()
        n0_after_r1 = struct.unpack("<f", raw_states["n0"])[0]
        # Round 1 must use only round-1 values: (1 + 2 + 4) / 3 = 2.333333, never 999.0
        assert n0_after_r1 == pytest.approx(7.0 / 3.0, abs=1e-6)
        assert 2 in nodes["n0"].received_inbox
        assert "n1" in nodes["n0"].received_inbox[2]
    finally:
        for node in nodes.values():
            node.stop()


def _run_round_5_requiring_timeout(harness: RoundHarness) -> None:
    """Strict expectation: silent node in round 5 must raise TimeoutError naming 'n2'."""
    try:
        harness.run_rounds(rounds=1, start_round=5)
    except TimeoutError as err:
        msg = str(err)
        assert "n1" in msg and "n3" in msg and "n2" in msg, (
            f"Expected missing sender 'n2' reported by n1 and n3, got: {msg}"
        )
        return
    raise AssertionError("Expected TimeoutError when n2 stayed silent in round 5, but round succeeded.")


def test_silent_node_in_round_5_raises_timeout_naming_sender() -> None:
    """When n2 goes silent in round 5, receiving neighbors n1 and n3 raise TimeoutError naming n2."""
    start_vals = {"n0": 1.0, "n1": 2.0, "n2": 5.0, "n3": 4.0}
    matrix, nodes, address_book = _spin_up_cluster(
        Path("configs/topologies/ring_4_undirected.json"),
        start_vals,
        silent_rounds={"n2": {5}},
        churn_mode=False,
        wait_timeout=0.4,
    )
    try:
        harness = RoundHarness(matrix=matrix, address_book=address_book)
        harness.wait_until_ready(timeout=5.0)
        ledger_4 = harness.run_rounds(rounds=4)
        assert_edge_confinement(ledger_4, matrix)

        _run_round_5_requiring_timeout(harness)
    finally:
        for node in nodes.values():
            node.stop()


def test_mutation_silent_average_without_waiting_fails_timeout_requirement() -> None:
    """Mutation: if nodes silently average without n2 (churn_mode=True), strict timeout check turns red."""
    start_vals = {"n0": 1.0, "n1": 2.0, "n2": 5.0, "n3": 4.0}
    matrix, nodes, address_book = _spin_up_cluster(
        Path("configs/topologies/ring_4_undirected.json"),
        start_vals,
        silent_rounds={"n2": {5}},
        churn_mode=True,
        wait_timeout=0.3,
    )
    try:
        harness = RoundHarness(matrix=matrix, address_book=address_book)
        harness.wait_until_ready(timeout=5.0)
        harness.run_rounds(rounds=4)

        with pytest.raises(AssertionError, match="Expected TimeoutError"):
            _run_round_5_requiring_timeout(harness)

        ledger = harness.collect_ledger()
        churn_by_receiver = {
            ev.receiver: ev for ev in ledger.churn_events if ev.round_id == 5
        }
        assert set(churn_by_receiver.keys()) == {"n1", "n3"}
        assert churn_by_receiver["n1"].missing_senders == ("n2",)
        assert churn_by_receiver["n3"].missing_senders == ("n2",)
    finally:
        for node in nodes.values():
            node.stop()
