"""Control-only round harness and ledger edge assertions."""

from collections.abc import Mapping
from concurrent import futures
from pathlib import Path
import time

import grpc

from src.p2p.ledger import ChurnEvent, LedgerEntry, MessageLedger, RejectedEvent
from src.p2p.matrix import TopologyMatrix
from src.p2p.p2p_pb2 import (
    LedgerRequest,
    ReadyRequest,
    ShutdownRequest,
    StartRoundRequest,
    StateRequest,
)
from src.p2p.p2p_pb2_grpc import PeerNodeServiceStub


def assert_edge_confinement(ledger: MessageLedger, matrix: TopologyMatrix) -> None:
    """Asserts every sent/received ledger entry follows a matrix edge A[sender][receiver]==1."""
    violations: list[str] = []
    for entry in ledger.entries:
        if not matrix.has_edge(entry.sender, entry.receiver):
            violations.append(
                f"round={entry.round_id} {entry.direction}: {entry.sender} -> {entry.receiver} "
                f"is not an allowed matrix edge"
            )
    if violations:
        raise AssertionError("Matrix edge confinement violated: " + "; ".join(violations))


class RoundHarness:
    """Control-only coordinator: verifies readiness, triggers rounds, collects ledgers.

    Never constructs, receives, or inspects message payload_bytes.
    """

    def __init__(
        self,
        matrix: TopologyMatrix,
        address_book: Mapping[str, str],
        rpc_timeout: float = 60.0,
    ) -> None:
        self.matrix = matrix
        self.address_book = dict(address_book)
        self.rpc_timeout = float(rpc_timeout)
        self.round_durations: dict[int, float] = {}

    def wait_until_ready(self, timeout: float = 15.0, poll_interval: float = 0.05) -> None:
        """Blocks until every node in the matrix reports Ready == True."""
        deadline = time.monotonic() + timeout
        pending = set(self.matrix.node_ids)

        while pending:
            still_waiting: set[str] = set()
            for nid in sorted(pending):
                addr = self.address_book.get(nid)
                if not addr:
                    still_waiting.add(nid)
                    continue
                try:
                    with grpc.insecure_channel(addr) as channel:
                        stub = PeerNodeServiceStub(channel)
                        resp = stub.Ready(ReadyRequest(), timeout=1.0)
                        if not resp.ready:
                            still_waiting.add(nid)
                except grpc.RpcError:
                    still_waiting.add(nid)

            pending = still_waiting
            if not pending:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for P2P nodes to report ready: {sorted(pending)}"
                )
            time.sleep(poll_interval)

    def run_rounds(self, rounds: int, start_round: int = 1) -> MessageLedger:
        """Triggers coarse synchronous rounds start_round..start_round+rounds-1.

        Each node waits for its own matrix in-neighbors and aggregates locally;
        the harness only waits until every node reports 'round r done'.
        """
        if rounds < 1:
            raise ValueError(f"rounds must be >= 1, got {rounds}.")

        node_ids = list(self.matrix.node_ids)
        self.round_durations = {}
        for round_id in range(start_round, start_round + rounds):
            t0 = time.perf_counter()
            self._run_coarse_round(node_ids, round_id)
            self.round_durations[round_id] = time.perf_counter() - t0

        return self.collect_ledger()

    def _run_coarse_round(self, node_ids: list[str], round_id: int) -> None:
        errors: list[str] = []
        with futures.ThreadPoolExecutor(max_workers=len(node_ids)) as executor:
            fut_to_nid = {
                executor.submit(self._trigger_node_round, nid, round_id): nid
                for nid in node_ids
            }
            for fut in futures.as_completed(fut_to_nid):
                nid = fut_to_nid[fut]
                try:
                    resp = fut.result()
                except grpc.RpcError as err:
                    code = err.code().name if hasattr(err, "code") else "RPC_ERROR"
                    errors.append(
                        f"node {nid} unreachable in round {round_id}: {code}"
                    )
                    continue
                if not resp.success:
                    errors.append(f"node {nid} failed in round {round_id}: {resp.message}")
        if errors:
            joined = "; ".join(sorted(errors))
            if any("TIMEOUT:" in err for err in errors):
                raise TimeoutError(joined)
            raise RuntimeError(f"Round {round_id} failed: {joined}")

    def _trigger_node_round(self, node_id: str, round_id: int):
        addr = self.address_book[node_id]
        with grpc.insecure_channel(addr) as channel:
            stub = PeerNodeServiceStub(channel)
            return stub.StartRound(
                StartRoundRequest(round_id=round_id), timeout=self.rpc_timeout
            )

    def collect_states(self) -> dict[str, bytes]:
        """Fetches serialized node state bytes from each node after rounds complete."""
        states: dict[str, bytes] = {}
        for nid in self.matrix.node_ids:
            addr = self.address_book[nid]
            with grpc.insecure_channel(addr) as channel:
                stub = PeerNodeServiceStub(channel)
                resp = stub.GetState(StateRequest(), timeout=self.rpc_timeout)
            states[nid] = bytes(resp.state_bytes)
        return states

    def collect_ledger(self) -> MessageLedger:
        """Fetches ledger metadata (no payload bytes) from every node."""
        combined = MessageLedger()
        for nid in self.matrix.node_ids:
            addr = self.address_book[nid]
            with grpc.insecure_channel(addr) as channel:
                stub = PeerNodeServiceStub(channel)
                resp = stub.GetLedger(LedgerRequest(), timeout=self.rpc_timeout)
            entries = [
                LedgerEntry(
                    round_id=e.round_id,
                    sender=e.sender,
                    receiver=e.receiver,
                    num_bytes=e.num_bytes,
                    sha256=e.sha256,
                    direction=e.direction,
                )
                for e in resp.entries
            ]
            combined.extend_entries(entries)
            churn_events = [
                ChurnEvent(
                    round_id=ev.round_id,
                    receiver=ev.receiver,
                    missing_senders=tuple(ev.missing_senders),
                    received_senders=tuple(ev.received_senders),
                )
                for ev in resp.churn_events
            ]
            combined.extend_churn_events(churn_events)
            rejected_events = [
                RejectedEvent(
                    round_id=ev.round_id,
                    sender=ev.sender,
                    receiver=ev.receiver,
                    reason=ev.reason,
                    num_bytes=ev.num_bytes,
                    sha256=ev.sha256,
                )
                for ev in resp.rejected_events
            ]
            combined.extend_rejected_events(rejected_events)
        return combined

    def shutdown_nodes(
        self,
        timeout: float = 10.0,
        poll_interval: float = 0.05,
        ignore_unreachable: bool = False,
    ) -> None:
        """Sends Shutdown RPC to reachable nodes and waits until their listeners close."""
        deadline = time.monotonic() + float(timeout)
        node_ids = list(self.matrix.node_ids)

        def _send_shutdown(nid: str) -> tuple[str, bool, bool, str]:
            addr = self.address_book[nid]
            try:
                with grpc.insecure_channel(addr) as channel:
                    stub = PeerNodeServiceStub(channel)
                    resp = stub.Shutdown(
                        ShutdownRequest(), timeout=min(self.rpc_timeout, float(timeout))
                    )
                return nid, bool(resp.acknowledged), False, ""
            except grpc.RpcError as err:
                return nid, False, True, str(err)

        not_acked: list[str] = []
        still_alive: set[str] = set()
        with futures.ThreadPoolExecutor(max_workers=len(node_ids)) as executor:
            for nid, acked, unreachable, err in executor.map(_send_shutdown, node_ids):
                if acked:
                    still_alive.add(nid)
                elif unreachable and ignore_unreachable:
                    continue
                else:
                    not_acked.append(f"{nid} ({err or 'ignored Shutdown'})")

        if not_acked:
            raise TimeoutError(
                "Nodes failed to acknowledge Shutdown: " + ", ".join(sorted(not_acked))
            )

        while still_alive:
            next_alive: set[str] = set()
            for nid in sorted(still_alive):
                addr = self.address_book[nid]
                try:
                    with grpc.insecure_channel(addr) as channel:
                        stub = PeerNodeServiceStub(channel)
                        stub.Ready(ReadyRequest(), timeout=0.5)
                    next_alive.add(nid)
                except grpc.RpcError:
                    pass
            still_alive = next_alive
            if not still_alive:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for nodes to stop after Shutdown: {sorted(still_alive)}"
                )
            time.sleep(poll_interval)


def run_harness_session(
    harness: RoundHarness,
    matrix: TopologyMatrix,
    rounds: int,
    output_path: str | Path,
    ready_timeout: float = 30.0,
    shutdown_timeout: float = 15.0,
    skip_shutdown_on_error: bool = False,
) -> tuple[MessageLedger, dict[str, bytes]]:
    """Executes ready -> rounds -> ledger -> states with guaranteed Shutdown cleanup."""
    had_error = False
    try:
        harness.wait_until_ready(timeout=ready_timeout)
        ledger = harness.run_rounds(rounds=rounds)
        assert_edge_confinement(ledger, matrix)
        ledger.save_json(output_path)
        states = harness.collect_states()
        return ledger, states
    except Exception:
        had_error = True
        raise
    finally:
        if not (had_error and skip_shutdown_on_error):
            harness.shutdown_nodes(
                timeout=shutdown_timeout,
                ignore_unreachable=had_error,
            )
