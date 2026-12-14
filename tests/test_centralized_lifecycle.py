"""Lifecycle, SIGTERM/idle shutdown, standalone --no-ml CLI, and stress tests."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import pytest

from src.client.node import Node
from src.server.server import FederatedServer
from src.server.service import FederatedServerServicer
from src.transport.client import FederatedClient
from src.transport.ledger import (
    StarCommLedger,
    load_star_ledger,
    verify_round_integrity,
    verify_star_edges,
)


def _reserve_free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_node_idle_timeout_pauses_during_active_train_round() -> None:
    """Node idle_timeout must pause while TrainRound is active, then fire when idle."""
    ledger = StarCommLedger()
    server = FederatedServer(host="127.0.0.1", port=0, ledger=ledger)
    server.start()
    server_addr = f"127.0.0.1:{server.bound_port}"
    transport = FederatedClient(target=server_addr, ledger=ledger)
    node = Node(node_id="idle_client", host="127.0.0.1", port=0, transport=transport, ledger=ledger)

    orig_handler = node.on_train_round

    def _slow_handler(req):
        time.sleep(0.7)
        return orig_handler(req)

    node.on_train_round = _slow_handler  # type: ignore[method-assign]
    stop_event = threading.Event()
    exit_reasons: list[str] = []

    def _run_waiter() -> None:
        reason = node.wait_for_stop(stop_event=stop_event, idle_timeout=0.4)
        exit_reasons.append(reason)

    waiter = threading.Thread(target=_run_waiter, daemon=True)
    try:
        assert node.register().success
        waiter.start()

        # Round takes 0.7s > idle_timeout (0.4s); waiter must NOT exit mid-round
        responses = server.trigger_round(
            round_id=1, weights=b"hold-idle", epochs=1, timeout=5.0, aggregate=False
        )
        assert len(responses) == 1
        assert responses[0].success is True
        assert waiter.is_alive() is True

        # Once idle for > 0.4s, waiter exits cleanly with reason "idle_timeout"
        waiter.join(timeout=2.0)
        assert not waiter.is_alive()
        assert exit_reasons == ["idle_timeout"]
    finally:
        stop_event.set()
        node.stop(grace=0)
        transport.close()
        server.stop(grace=0)


def test_node_stop_event_signal_unblocks_waiter_cleanly() -> None:
    """Setting stop_event (used by SIGTERM handler) stops waiting immediately with 'signal'."""
    node = Node(node_id="sig_client", host="127.0.0.1", port=0)
    stop_event = threading.Event()
    reasons: list[str] = []

    t = threading.Thread(
        target=lambda: reasons.append(node.wait_for_stop(stop_event=stop_event, idle_timeout=30.0)),
        daemon=True,
    )
    t.start()
    try:
        time.sleep(0.1)
        assert t.is_alive()
        stop_event.set()
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert reasons == ["signal"]
    finally:
        node.stop(grace=0)


def test_no_ml_server_and_clients_startup_race_and_ledger(tmp_path: Path) -> None:
    """Clients launched BEFORE server (--no-ml) retry, complete 3 rounds, and emit valid ledger."""
    port = _reserve_free_port()
    srv_ledger = tmp_path / "server_ledger.json"
    cli0_ledger = tmp_path / "c0_ledger.json"
    cli1_ledger = tmp_path / "c1_ledger.json"

    repo_root = Path(__file__).resolve().parent.parent
    c0 = subprocess.Popen(
        [
            sys.executable,
            "run_client.py",
            "--no-ml",
            "--id",
            "0",
            "--server",
            f"127.0.0.1:{port}",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--register-timeout",
            "15.0",
            "--idle-timeout",
            "1.5",
            "--ledger-output",
            str(cli0_ledger),
        ],
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    c1 = subprocess.Popen(
        [
            sys.executable,
            "run_client.py",
            "--no-ml",
            "--id",
            "1",
            "--server",
            f"127.0.0.1:{port}",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--register-timeout",
            "15.0",
            "--idle-timeout",
            "1.5",
            "--ledger-output",
            str(cli1_ledger),
        ],
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    # Deliberately start server 0.8s AFTER clients
    time.sleep(0.8)
    srv = subprocess.Popen(
        [
            sys.executable,
            "run_server.py",
            "--no-ml",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--clients",
            "2",
            "--rounds",
            "3",
            "--payload-bytes",
            "4096",
            "--round-timeout",
            "15.0",
            "--register-wait-timeout",
            "20.0",
            "--ledger-output",
            str(srv_ledger),
        ],
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        srv_out, srv_err = srv.communicate(timeout=45)
        assert srv.returncode == 0, f"server rc={srv.returncode}\nSTDOUT:\n{srv_out}\nSTDERR:\n{srv_err}"

        c0_out, c0_err = c0.communicate(timeout=15)
        c1_out, c1_err = c1.communicate(timeout=15)
        assert c0.returncode == 0, f"c0 rc={c0.returncode}\n{c0_err}"
        assert c1.returncode == 0, f"c1 rc={c1.returncode}\n{c1_err}"

        entries = (
            load_star_ledger(srv_ledger)
            + load_star_ledger(cli0_ledger)
            + load_star_ledger(cli1_ledger)
        )
        assert verify_star_edges(entries, allowed_clients={"client_0", "client_1"}) == []
        assert (
            verify_round_integrity(
                entries,
                clients=["client_0", "client_1"],
                rounds=[1, 2, 3],
                require_client_observers=True,
            )
            == []
        )
    finally:
        for proc in (srv, c0, c1):
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)


def test_repeated_concurrent_20_clients_stress_inprocess() -> None:
    """Stress test: 20 concurrent clients across 5 rounds with staggered registration, repeated 3x."""
    for iteration in range(3):
        ledger = StarCommLedger()
        servicer = FederatedServerServicer(ledger=ledger)
        server = FederatedServer(
            host="127.0.0.1",
            port=0,
            servicer=servicer,
            max_workers=24,
            ledger=ledger,
        )
        server.start()
        server_addr = f"127.0.0.1:{server.bound_port}"
        nodes: list[Node] = []
        transports: list[FederatedClient] = []
        try:
            for i in range(20):
                t = FederatedClient(target=server_addr, ledger=ledger)
                n = Node(
                    node_id=f"c_{i}",
                    host="127.0.0.1",
                    port=0,
                    transport=t,
                    max_workers=8,
                    ledger=ledger,
                )
                transports.append(t)
                nodes.append(n)

            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=20) as pool:
                regs = list(pool.map(lambda n: n.register(retry_timeout=5.0), nodes))
            assert all(r is not None and r.success for r in regs)

            for r in range(1, 6):
                payload = f"iter-{iteration}-round-{r}".encode("utf-8") * 128
                responses = server.trigger_round(
                    round_id=r, weights=payload, epochs=1, timeout=15.0, aggregate=False
                )
                assert len(responses) == 20
                assert all(resp.success and resp.weights == payload for resp in responses)
                assert server.last_round_report is not None
                assert server.last_round_report.outcome == "all_succeeded"

            expected_clients = {f"c_{i}" for i in range(20)}
            assert verify_star_edges(ledger.entries(), allowed_clients=expected_clients) == []
            assert (
                verify_round_integrity(
                    ledger.entries(),
                    clients=sorted(expected_clients),
                    rounds=[1, 2, 3, 4, 5],
                    require_client_observers=True,
                )
                == []
            )
        finally:
            for n in nodes:
                n.stop(grace=0)
            for t in transports:
                t.close()
            server.stop(grace=0)
