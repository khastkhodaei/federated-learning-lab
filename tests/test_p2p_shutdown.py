"""TDD tests for graceful node Shutdown RPC, port release, and mutation."""

from pathlib import Path
import socket
import threading

import pytest

from src.p2p.compose import build_compose_dict
from src.p2p.harness import RoundHarness
from src.p2p.matrix import load_matrix
from src.p2p.node import PeerNode


def _spin_up_nodes(ignore_shutdown_ids: set[str] | None = None):
    matrix = load_matrix(Path("configs/topologies/ring_4.json"))
    address_book: dict[str, str] = {}
    nodes: dict[str, PeerNode] = {}
    waiters: list[threading.Thread] = []

    for nid in matrix.node_ids:
        node = PeerNode(
            node_id=nid,
            matrix=matrix,
            address_book=address_book,
            host="127.0.0.1",
            port=0,
            seed=42,
            ignore_shutdown=(nid in (ignore_shutdown_ids or set())),
        )
        node.start()
        nodes[nid] = node
        address_book[nid] = node.address

        t = threading.Thread(target=node.serve_until_shutdown, kwargs={"grace": 5.0}, daemon=True)
        t.start()
        waiters.append(t)

    return matrix, nodes, address_book, waiters


def _is_port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def test_graceful_shutdown_stops_nodes_and_releases_ports() -> None:
    """After harness triggers Shutdown, all nodes stop cleanly and release their ports."""
    matrix, nodes, address_book, waiters = _spin_up_nodes()
    bound_ports = {nid: n.listening_port for nid, n in nodes.items()}
    try:
        harness = RoundHarness(matrix=matrix, address_book=address_book)
        harness.wait_until_ready(timeout=5.0)
        harness.run_rounds(rounds=1)
        harness.shutdown_nodes(timeout=5.0)

        for t in waiters:
            t.join(timeout=5.0)
            assert not t.is_alive()

        for nid, node in nodes.items():
            assert node.is_ready is False
            assert len(node._active_channels) == 0
            port = bound_ports[nid]
            assert port is not None
            assert _is_port_open(port) is False
    finally:
        for node in nodes.values():
            node.stop(grace=0.0)


def test_mutation_node_ignoring_shutdown_fails_by_timeout() -> None:
    """Mutation: a node ignoring Shutdown must cause shutdown verification to fail by timeout."""
    matrix, nodes, address_book, waiters = _spin_up_nodes(ignore_shutdown_ids={"n2"})
    try:
        harness = RoundHarness(matrix=matrix, address_book=address_book)
        harness.wait_until_ready(timeout=5.0)
        harness.run_rounds(rounds=1)

        with pytest.raises(TimeoutError, match="n2"):
            harness.shutdown_nodes(timeout=0.5)
    finally:
        for node in nodes.values():
            node.request_shutdown()
            node.stop(grace=0.0)
        for t in waiters:
            t.join(timeout=2.0)


def test_compose_sets_init_and_restart_no() -> None:
    matrix = load_matrix(Path("configs/topologies/ring_4.json"))
    compose = build_compose_dict(matrix=matrix, matrix_container_path="/app/configs/topologies/ring_4.json")
    for svc in compose["services"].values():
        assert svc.get("init") is True
        assert svc.get("restart") == "no"
