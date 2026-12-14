"""TDD tests for failure-path harness shutdown, idle timeout, and mutation."""

import logging
from pathlib import Path
import socket
import threading
import time

import pytest

from src.p2p.harness import RoundHarness, run_harness_session
from src.p2p.matrix import load_matrix
from src.p2p.node import PeerNode


def _is_port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def _spin_up_cluster(silent_rounds: dict[str, set[int]] | None = None):
    matrix = load_matrix(Path("configs/topologies/ring_4.json"))
    address_book: dict[str, str] = {}
    nodes: dict[str, PeerNode] = {}
    waiters: dict[str, threading.Thread] = {}

    for nid in matrix.node_ids:
        node = PeerNode(
            node_id=nid,
            matrix=matrix,
            address_book=address_book,
            host="127.0.0.1",
            port=0,
            seed=42,
            wait_timeout=0.4,
            silent_rounds=(silent_rounds or {}).get(nid, set()),
        )
        node.start()
        nodes[nid] = node
        address_book[nid] = node.address

        t = threading.Thread(target=node.serve_until_shutdown, kwargs={"grace": 2.0}, daemon=True)
        t.start()
        waiters[nid] = t

    return matrix, nodes, address_book, waiters


def _assert_reachable_nodes_stopped(
    nodes: dict[str, PeerNode],
    waiters: dict[str, threading.Thread],
    dead_ids: set[str],
    bound_ports: dict[str, int],
) -> None:
    for nid, node in nodes.items():
        if nid in dead_ids:
            continue
        waiters[nid].join(timeout=3.0)
        assert not waiters[nid].is_alive(), f"Node {nid} thread still alive after harness failure"
        assert node.is_ready is False, f"Node {nid} still ready after harness failure"
        assert _is_port_open(bound_ports[nid]) is False, f"Node {nid} port still open"


def test_harness_failure_shuts_down_all_reachable_nodes(tmp_path: Path) -> None:
    """When a node goes silent/fails mid-run, harness finally sends Shutdown to survivors."""
    matrix, nodes, address_book, waiters = _spin_up_cluster()
    bound_ports = {nid: n.listening_port or 0 for nid, n in nodes.items()}
    try:
        harness = RoundHarness(matrix=matrix, address_book=address_book, rpc_timeout=2.0)
        harness.wait_until_ready(timeout=5.0)

        # Simulate n2 dying right as rounds start (after Ready succeeded)
        nodes["n2"].stop(grace=0.0)
        waiters["n2"].join(timeout=2.0)

        with pytest.raises((TimeoutError, RuntimeError)):
            run_harness_session(
                harness=harness,
                matrix=matrix,
                rounds=1,
                output_path=tmp_path / "ledger.json",
                ready_timeout=1.0,
            )

        _assert_reachable_nodes_stopped(nodes, waiters, dead_ids={"n2"}, bound_ports=bound_ports)
    finally:
        for node in nodes.values():
            node.stop(grace=0.0)


def test_mutation_skip_shutdown_on_error_leaves_running_nodes(tmp_path: Path) -> None:
    """Mutation: if harness skips Shutdown on error, surviving nodes stay running and test fails."""
    matrix, nodes, address_book, waiters = _spin_up_cluster()
    bound_ports = {nid: n.listening_port or 0 for nid, n in nodes.items()}
    try:
        harness = RoundHarness(matrix=matrix, address_book=address_book, rpc_timeout=2.0)
        harness.wait_until_ready(timeout=5.0)

        nodes["n2"].stop(grace=0.0)
        waiters["n2"].join(timeout=2.0)

        with pytest.raises((TimeoutError, RuntimeError)):
            run_harness_session(
                harness=harness,
                matrix=matrix,
                rounds=1,
                output_path=tmp_path / "ledger.json",
                ready_timeout=1.0,
                skip_shutdown_on_error=True,
            )

        with pytest.raises(AssertionError, match="still alive|still ready|still open"):
            _assert_reachable_nodes_stopped(
                nodes, waiters, dead_ids={"n2"}, bound_ports=bound_ports
            )
    finally:
        for node in nodes.values():
            node.stop(grace=0.0)
        for t in waiters.values():
            t.join(timeout=2.0)


def test_node_idle_timeout_exits_nonzero_with_log(caplog: pytest.LogCaptureFixture) -> None:
    """Node with no harness contact for idle_timeout exits on its own with exit code 1."""
    matrix = load_matrix(Path("configs/topologies/ring_4.json"))
    node = PeerNode(
        node_id="n0",
        matrix=matrix,
        address_book={},
        host="127.0.0.1",
        port=0,
        idle_timeout=0.3,
    )
    node.start()
    try:
        with caplog.at_level(logging.ERROR):
            exit_code = node.serve_until_shutdown(grace=0.5)
        assert exit_code == 1
        assert node.is_ready is False
        assert "idle timeout" in caplog.text.lower()
    finally:
        node.stop(grace=0.0)


def test_idle_timeout_paused_during_long_round() -> None:
    """A round taking longer than idle_timeout must complete without self-killing mid-round."""
    matrix = load_matrix(Path("configs/topologies/ring_4.json"))
    address_book: dict[str, str] = {}
    nodes: dict[str, PeerNode] = {}
    waiters: dict[str, threading.Thread] = {}
    exit_codes: dict[str, int] = {}

    def _slow_payload(node_id: str, round_id: int, seed: int) -> bytes:
        time.sleep(0.9)  # > 2x idle_timeout (0.3s) on all nodes during training
        return f"{node_id}:r{round_id}:s{seed}".encode("utf-8")

    for nid in matrix.node_ids:
        node = PeerNode(
            node_id=nid,
            matrix=matrix,
            address_book=address_book,
            host="127.0.0.1",
            port=0,
            seed=42,
            idle_timeout=0.3,
            wait_timeout=5.0,
            payload_fn=_slow_payload,
        )
        node.start()
        nodes[nid] = node
        address_book[nid] = node.address

        def _serve(n: PeerNode = node, key: str = nid) -> None:
            exit_codes[key] = n.serve_until_shutdown(grace=0.5)

        t = threading.Thread(target=_serve, daemon=True)
        t.start()
        waiters[nid] = t

    try:
        harness = RoundHarness(matrix=matrix, address_book=address_book, rpc_timeout=5.0)
        harness.wait_until_ready(timeout=5.0)
        ledger = harness.run_rounds(rounds=1)
        assert len(ledger.merged_round_rows()) == 4
        assert nodes["n0"].is_ready is True

        # After round finishes, idle_timeout should still fire if left idle > 0.3s
        for nid in matrix.node_ids:
            waiters[nid].join(timeout=2.0)
            assert exit_codes.get(nid) == 1
    finally:
        for node in nodes.values():
            node.stop(grace=0.0)


def test_harness_error_names_dead_node_and_round() -> None:
    """When a node dies before round 2, harness error message must name the node id and round."""
    matrix, nodes, address_book, waiters = _spin_up_cluster()
    try:
        harness = RoundHarness(matrix=matrix, address_book=address_book, rpc_timeout=2.0)
        harness.wait_until_ready(timeout=5.0)
        harness.run_rounds(rounds=1, start_round=1)

        nodes["n2"].stop(grace=0.0)
        waiters["n2"].join(timeout=2.0)

        with pytest.raises((RuntimeError, TimeoutError)) as exc_info:
            harness.run_rounds(rounds=1, start_round=2)

        msg = str(exc_info.value).lower()
        assert "n2" in msg, f"Expected dead node 'n2' in error message, got: {exc_info.value}"
        assert "round 2" in msg, f"Expected 'round 2' in error message, got: {exc_info.value}"
    finally:
        for node in nodes.values():
            node.stop(grace=0.0)
        for t in waiters.values():
            t.join(timeout=2.0)
