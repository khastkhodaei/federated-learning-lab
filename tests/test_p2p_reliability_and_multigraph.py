"""TDD tests for duplicate/late rejection, max_workers, wait_timeout, and multi-graph 2c."""

from pathlib import Path
import struct

import pytest

from src.p2p.harness import RoundHarness, assert_edge_confinement
from src.p2p.matrix import load_matrix
from src.p2p.node import PeerNode
from src.p2p.p2p_pb2 import PeerMessage
from src.p2p.scalar import ScalarAveragingHandler, pack_float32


def _spin_up_scalar_cluster(
    matrix_path: Path,
    initial_values: dict[str, float],
    silent_rounds: dict[str, set[int]] | None = None,
    churn_mode: bool = False,
    wait_timeout: float = 10.0,
    allow_duplicates: bool = False,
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
            allow_duplicates=allow_duplicates,
        )
        node.start()
        nodes[nid] = node
        address_book[nid] = node.address

    return matrix, nodes, address_book


def _assert_rejects_duplicate(node: PeerNode) -> None:
    first_ack = node.on_deliver_message(
        PeerMessage(sender="n1", receiver=node.node_id, round_id=1, payload_bytes=pack_float32(2.0))
    )
    dup_ack = node.on_deliver_message(
        PeerMessage(sender="n1", receiver=node.node_id, round_id=1, payload_bytes=pack_float32(999.0))
    )
    assert first_ack.accepted is True
    assert dup_ack.accepted is False
    assert struct.unpack("<f", node.received_inbox[1]["n1"])[0] == pytest.approx(2.0)
    assert any(
        ev.round_id == 1 and ev.sender == "n1" and ev.reason == "duplicate"
        for ev in node.ledger.rejected_events
    )


def test_duplicate_message_rejected_and_logged_with_mutation() -> None:
    """Duplicate (round, sender) delivery must be rejected, never overwrite, and be logged."""
    matrix = load_matrix(Path("configs/topologies/ring_4_undirected.json"))
    node = PeerNode(node_id="n0", matrix=matrix, address_book={}, host="127.0.0.1", port=0)
    _assert_rejects_duplicate(node)

    # Mutation: allow_duplicates=True silently overwrites and fails strict assertion
    mutant = PeerNode(
        node_id="n0",
        matrix=matrix,
        address_book={},
        host="127.0.0.1",
        port=0,
        allow_duplicates=True,
    )
    with pytest.raises(AssertionError):
        _assert_rejects_duplicate(mutant)


def test_late_message_after_churn_round_dropped_and_logged() -> None:
    """Late round-r message arriving after node finished round r must be dropped and logged as 'late'."""
    start_vals = {"n0": 1.0, "n1": 2.0, "n2": 5.0, "n3": 4.0}
    matrix, nodes, address_book = _spin_up_scalar_cluster(
        Path("configs/topologies/ring_4_undirected.json"),
        start_vals,
        silent_rounds={"n2": {1}},
        churn_mode=True,
        wait_timeout=0.3,
    )
    try:
        harness = RoundHarness(matrix=matrix, address_book=address_book)
        harness.wait_until_ready(timeout=5.0)
        harness.run_rounds(rounds=1)

        # Now n1 already finished round 1; late round-1 message from n2 arrives
        late_ack = nodes["n1"].on_deliver_message(
            PeerMessage(sender="n2", receiver="n1", round_id=1, payload_bytes=pack_float32(999.0))
        )
        assert late_ack.accepted is False
        assert "n2" not in nodes["n1"].received_inbox.get(1, {})

        ledger_after_late = harness.collect_ledger()
        assert any(
            ev.round_id == 1
            and ev.sender == "n2"
            and ev.receiver == "n1"
            and ev.reason == "late"
            for ev in ledger_after_late.rejected_events
        )

        # Round 2 runs cleanly and is unaffected by the dropped late round-1 payload
        harness.run_rounds(rounds=1, start_round=2)
        states_r2 = {
            nid: struct.unpack("<f", raw)[0]
            for nid, raw in harness.collect_states().items()
        }
        assert all(val < 10.0 for val in states_r2.values())
    finally:
        for node in nodes.values():
            node.stop()


def test_max_workers_scales_with_topology_and_wait_timeout_configured() -> None:
    """max_workers scales above 2*N so N=20 fully connected never starves DeliverMessage."""
    matrix20 = load_matrix(Path("configs/topologies/complete_20.json"))
    node = PeerNode(
        node_id="n0",
        matrix=matrix20,
        address_book={},
        host="127.0.0.1",
        port=0,
        wait_timeout=90.0,
    )
    assert node.max_workers >= 48
    assert node.wait_timeout == 90.0


def test_multi_round_multiple_graphs_scalar_averaging() -> None:
    """Step 2c: multi-round scalar averaging on undirected ring_4, complete_4, and random_4_s42."""
    start_vals = {"n0": 1.0, "n1": 2.0, "n2": 5.0, "n3": 4.0}

    # 1) Undirected ring_4, 3 rounds -> [79/27, 80/27, 83/27, 82/27]
    m_ring, nodes_r, addr_r = _spin_up_scalar_cluster(
        Path("configs/topologies/ring_4_undirected.json"),
        start_vals,
    )
    try:
        h_r = RoundHarness(matrix=m_ring, address_book=addr_r)
        h_r.wait_until_ready(timeout=5.0)
        ledger_r = h_r.run_rounds(rounds=3)
        assert_edge_confinement(ledger_r, m_ring)
        assert len(ledger_r.merged_round_rows()) == 24
        obs_r = {k: struct.unpack("<f", v)[0] for k, v in h_r.collect_states().items()}
        exp_r = {"n0": 79 / 27, "n1": 80 / 27, "n2": 83 / 27, "n3": 82 / 27}
        for nid, exp in exp_r.items():
            assert obs_r[nid] == pytest.approx(exp, abs=1e-5)
    finally:
        for n in nodes_r.values():
            n.stop()

    # 2) Complete_4, 1 round -> all nodes converge immediately to 3.0
    m_comp, nodes_c, addr_c = _spin_up_scalar_cluster(
        Path("configs/topologies/complete_4.json"),
        start_vals,
    )
    try:
        h_c = RoundHarness(matrix=m_comp, address_book=addr_c)
        h_c.wait_until_ready(timeout=5.0)
        ledger_c = h_c.run_rounds(rounds=1)
        assert_edge_confinement(ledger_c, m_comp)
        assert len(ledger_c.merged_round_rows()) == 12
        obs_c = {k: struct.unpack("<f", v)[0] for k, v in h_c.collect_states().items()}
        for nid in m_comp.node_ids:
            assert obs_c[nid] == pytest.approx(3.0, abs=1e-6)
    finally:
        for n in nodes_c.values():
            n.stop()

    # 3) Seeded random_4_s42, 3 rounds -> matches analytical matrix propagation
    m_rand, nodes_rnd, addr_rnd = _spin_up_scalar_cluster(
        Path("configs/topologies/random_4_s42.json"),
        start_vals,
    )
    try:
        h_rnd = RoundHarness(matrix=m_rand, address_book=addr_rnd)
        h_rnd.wait_until_ready(timeout=5.0)
        ledger_rnd = h_rnd.run_rounds(rounds=3)
        assert_edge_confinement(ledger_rnd, m_rand)
        assert len(ledger_rnd.merged_round_rows()) == 3 * len(m_rand.expected_edges())

        # Analytical expected values by exact matrix averaging
        sim = dict(start_vals)
        for _ in range(3):
            nxt = {}
            for dst in m_rand.node_ids:
                ins = m_rand.in_neighbors(dst)
                vals = [sim[dst]] + [sim[s] for s in ins]
                nxt[dst] = sum(vals) / len(vals)
            sim = nxt

        obs_rnd = {k: struct.unpack("<f", v)[0] for k, v in h_rnd.collect_states().items()}
        for nid, exp in sim.items():
            assert obs_rnd[nid] == pytest.approx(exp, abs=1e-5)
    finally:
        for n in nodes_rnd.values():
            n.stop()
