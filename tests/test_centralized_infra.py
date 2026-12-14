"""Centralized Star topology infrastructure tests (TDD slices, no ML training)."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import socket
import threading
import time
from unittest.mock import MagicMock

import grpc
import pytest

from src.client.node import Node
from src.server.server import FederatedServer
from src.server.service import FederatedServerServicer
from src.transport.client import FederatedClient
from src.transport.federated_pb2 import RegisterRequest


def _reserve_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_node_rejects_wildcard_bind_without_advertise_host() -> None:
    """Binding Node on 0.0.0.0 without advertise_host must fail loudly rather than advertising 0.0.0.0."""
    with pytest.raises(ValueError, match="advertise_host"):
        Node(node_id="client_wildcard", host="0.0.0.0", port=0)


def test_node_binds_wildcard_and_advertises_explicit_host() -> None:
    """Node bound on 0.0.0.0 with explicit advertise_host must advertise that host and serve RPCs."""
    server = FederatedServer(host="127.0.0.1", port=0)
    server.start()
    server_addr = f"127.0.0.1:{server.bound_port}"
    transport = FederatedClient(target=server_addr)

    node = Node(
        node_id="client_adv",
        host="0.0.0.0",
        port=0,
        advertise_host="127.0.0.1",
        transport=transport,
    )
    try:
        assert not node.address.startswith("0.0.0.0:")
        assert node.address == f"127.0.0.1:{node.listening_port}"

        reg = node.register()
        assert reg is not None and reg.success is True
        assert server.servicer.registered_nodes["client_adv"] == node.address

        payload = b"centralized-echo-check"
        responses = server.trigger_round(round_id=1, weights=payload, epochs=1, aggregate=False)
        assert len(responses) == 1
        assert responses[0].success is True
        assert responses[0].node_id == "client_adv"
        assert responses[0].weights == payload
    finally:
        node.stop(grace=0)
        transport.close()
        server.stop(grace=0)


def test_grpc_small_message_limit_fails_for_5mb_payload() -> None:
    """Reproduces gRPC 4 MiB default ceiling failing on a 5 MiB payload when limit is small."""
    limit_4mb = 4 * 1024 * 1024
    server = FederatedServer(host="127.0.0.1", port=0, max_message_bytes=limit_4mb)
    server.start()
    server_addr = f"127.0.0.1:{server.bound_port}"
    transport = FederatedClient(target=server_addr, max_message_bytes=limit_4mb)
    node = Node(
        node_id="client_4mb",
        host="127.0.0.1",
        port=0,
        transport=transport,
        max_message_bytes=limit_4mb,
    )
    try:
        reg = node.register()
        assert reg is not None and reg.success is True

        payload_5mb = b"x" * (5 * 1024 * 1024)
        responses = server.trigger_round(
            round_id=1, weights=payload_5mb, epochs=1, timeout=10.0, aggregate=False
        )
        assert len(responses) == 0
    finally:
        node.stop(grace=0)
        transport.close()
        server.stop(grace=0)


@pytest.mark.parametrize("size_mb", [1, 10, 50])
def test_grpc_large_payload_sha256_integrity(size_mb: int) -> None:
    """Verifies 1 MB, 10 MB, and 50 MB dummy payloads traverse gRPC untouched (SHA-256 match)."""
    payload = os.urandom(size_mb * 1024 * 1024)
    expected_sha = hashlib.sha256(payload).hexdigest()

    server = FederatedServer(host="127.0.0.1", port=0)
    server.start()
    server_addr = f"127.0.0.1:{server.bound_port}"
    transport = FederatedClient(target=server_addr)
    node = Node(
        node_id="client_large",
        host="127.0.0.1",
        port=0,
        transport=transport,
    )
    try:
        reg = node.register()
        assert reg is not None and reg.success is True

        upd = node.send_update(weights=payload, num_samples=0)
        assert upd is not None and upd.success is True
        srv_received = server.servicer.updates["client_large"].weights
        assert len(srv_received) == len(payload)
        assert hashlib.sha256(srv_received).hexdigest() == expected_sha

        responses = server.trigger_round(
            round_id=1, weights=payload, epochs=1, timeout=60.0, aggregate=False
        )
        assert len(responses) == 1
        assert responses[0].success is True
        assert len(responses[0].weights) == len(payload)
        assert hashlib.sha256(responses[0].weights).hexdigest() == expected_sha
    finally:
        node.stop(grace=0)
        transport.close()
        server.stop(grace=0)


def test_client_register_retries_when_server_starts_slowly() -> None:
    """Client starting before server must retry registration until server comes online."""
    port = _reserve_free_port()
    server_addr = f"127.0.0.1:{port}"
    transport = FederatedClient(target=server_addr)
    node = Node(node_id="early_client", host="127.0.0.1", port=0, transport=transport)
    server_holder: list[FederatedServer] = []

    def _delayed_server() -> None:
        time.sleep(0.5)
        srv = FederatedServer(host="127.0.0.1", port=port)
        srv.start()
        server_holder.append(srv)

    starter = threading.Thread(target=_delayed_server, daemon=True)
    starter.start()
    try:
        reg = node.register(retry_timeout=5.0, retry_interval=0.1)
        assert reg is not None and reg.success is True
        starter.join(timeout=2.0)
        assert len(server_holder) == 1
        assert server_holder[0].servicer.registered_nodes["early_client"] == node.address
    finally:
        node.stop(grace=0)
        transport.close()
        for srv in server_holder:
            srv.stop(grace=0)


def test_client_register_timeout_fails_loudly_when_server_unavailable() -> None:
    """Client registration must fail after retry_timeout when server never starts."""
    port = _reserve_free_port()
    transport = FederatedClient(target=f"127.0.0.1:{port}")
    node = Node(node_id="lonely_client", host="127.0.0.1", port=0, transport=transport)
    try:
        with pytest.raises((TimeoutError, grpc.RpcError)):
            node.register(retry_timeout=0.35, retry_interval=0.05)
    finally:
        node.stop(grace=0)
        transport.close()


def test_concurrent_duplicate_and_invalid_registration() -> None:
    """20 concurrent registrations, duplicate IDs, and invalid empty node_id are handled safely."""
    servicer = FederatedServerServicer()
    assert servicer.RegisterNode(
        RegisterRequest(node_id="", address="127.0.0.1:5000"), MagicMock()
    ).success is False
    assert servicer.RegisterNode(
        RegisterRequest(node_id="   ", address="127.0.0.1:5000"), MagicMock()
    ).success is False

    server = FederatedServer(host="127.0.0.1", port=0, max_workers=20)
    server.start()
    server_addr = f"127.0.0.1:{server.bound_port}"
    try:
        def _register_one(idx: int) -> bool:
            t = FederatedClient(target=server_addr)
            try:
                return t.register_node(f"client_{idx}", address=f"127.0.0.1:{6000 + idx}").success
            finally:
                t.close()

        with ThreadPoolExecutor(max_workers=20) as pool:
            results = list(pool.map(_register_one, range(20)))
        assert all(results)
        assert len(server.servicer.registered_nodes) == 20

        dup_t = FederatedClient(target=server_addr)
        try:
            r_same = dup_t.register_node("client_0", address="127.0.0.1:6000")
            assert r_same.success is True
            assert "re-registered" in r_same.message.lower()
            r_moved = dup_t.register_node("client_0", address="127.0.0.1:7000")
            assert r_moved.success is True
            assert server.servicer.registered_nodes["client_0"] == "127.0.0.1:7000"
            assert len(server.servicer.registered_nodes) == 20
        finally:
            dup_t.close()
    finally:
        server.stop(grace=0)


def test_server_reports_failed_client_round_reason_and_survivors(caplog) -> None:
    """When one client drops mid-round, server continues with survivors and reports all 5 failure fields."""
    import logging

    server = FederatedServer(host="127.0.0.1", port=0)
    server.start()
    server_addr = f"127.0.0.1:{server.bound_port}"

    t0 = FederatedClient(target=server_addr)
    t1 = FederatedClient(target=server_addr)
    t_bad = FederatedClient(target=server_addr)
    n0 = Node(node_id="client_ok", host="127.0.0.1", port=0, transport=t0)
    n1 = Node(node_id="client_dead", host="127.0.0.1", port=0, transport=t1)
    try:
        assert n0.register().success
        assert n1.register().success
        # Also register a client with empty/invalid address
        assert t_bad.register_node("client_no_addr", address="").success

        # Kill client_dead before round 3
        n1.stop(grace=0)
        t1.close()

        with caplog.at_level(logging.ERROR):
            responses = server.trigger_round(
                round_id=3, weights=b"ping", epochs=1, timeout=2.0, aggregate=False
            )

        assert [r.node_id for r in responses] == ["client_ok"]
        report = server.last_round_report
        assert report is not None
        assert report.round_id == 3
        assert report.responded_nodes == ("client_ok",)
        assert "client_dead" in report.failed_nodes
        assert any(
            code in report.failed_nodes["client_dead"]
            for code in ("UNAVAILABLE", "DEADLINE_EXCEEDED")
        )
        assert "client_no_addr" in report.failed_nodes
        assert report.outcome == "continued_with_survivors"

        joined_logs = "\n".join(caplog.messages)
        assert "client_dead" in joined_logs
        assert "3" in joined_logs
        assert "UNAVAILABLE" in joined_logs or "DEADLINE_EXCEEDED" in joined_logs
        assert "client_ok" in joined_logs
        assert "continued_with_survivors" in joined_logs
    finally:
        n0.stop(grace=0)
        t0.close()
        t_bad.close()
        server.stop(grace=0)


def test_unresponsive_client_respects_deadline_and_reports_timeout() -> None:
    """An alive client whose handler stalls past deadline must fail with DEADLINE_EXCEEDED without hanging."""
    server = FederatedServer(host="127.0.0.1", port=0)
    server.start()
    server_addr = f"127.0.0.1:{server.bound_port}"

    t_fast = FederatedClient(target=server_addr)
    t_hang = FederatedClient(target=server_addr)
    n_fast = Node(node_id="client_fast", host="127.0.0.1", port=0, transport=t_fast)
    n_hang = Node(node_id="client_hang", host="127.0.0.1", port=0, transport=t_hang)

    orig_handler = n_hang.on_train_round

    def _stalling_handler(req):
        time.sleep(2.5)
        return orig_handler(req)

    n_hang.on_train_round = _stalling_handler  # type: ignore[method-assign]
    try:
        n_fast.register()
        n_hang.register()

        t0 = time.monotonic()
        responses = server.trigger_round(
            round_id=7, weights=b"check-timeout", epochs=1, timeout=0.4, aggregate=False
        )
        elapsed = time.monotonic() - t0

        assert elapsed < 1.5, f"Server waited too long on unresponsive client: {elapsed:.2f}s"
        assert [r.node_id for r in responses] == ["client_fast"]
        report = server.last_round_report
        assert report is not None
        assert report.round_id == 7
        assert "client_hang" in report.failed_nodes
        assert "DEADLINE_EXCEEDED" in report.failed_nodes["client_hang"]
        assert report.responded_nodes == ("client_fast",)
        assert report.outcome == "continued_with_survivors"
    finally:
        n_fast.stop(grace=0)
        n_hang.stop(grace=0)
        t_fast.close()
        t_hang.close()
        server.stop(grace=0)


def test_all_clients_failed_reports_terminated_no_survivors() -> None:
    """When every target client is unreachable, report must mark outcome terminated_no_survivors."""
    closed_port = _reserve_free_port()
    server = FederatedServer(host="127.0.0.1", port=0)
    server.start()
    t = FederatedClient(target=f"127.0.0.1:{server.bound_port}")
    try:
        t.register_node("ghost_client", address=f"127.0.0.1:{closed_port}")
        responses = server.trigger_round(
            round_id=2, weights=b"hello", epochs=1, timeout=1.0, aggregate=False
        )
        assert responses == []
        report = server.last_round_report
        assert report is not None
        assert report.round_id == 2
        assert "ghost_client" in report.failed_nodes
        assert report.responded_nodes == ()
        assert report.outcome == "terminated_no_survivors"
    finally:
        t.close()
        server.stop(grace=0)
