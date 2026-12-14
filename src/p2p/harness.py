"""Control-only round harness and ledger edge assertions."""

from collections.abc import Mapping
from concurrent import futures
import time

import grpc

from src.p2p.ledger import LedgerEntry, MessageLedger
from src.p2p.matrix import TopologyMatrix
from src.p2p.p2p_pb2 import LedgerRequest, ReadyRequest, StartRoundRequest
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

    def run_rounds(self, rounds: int) -> MessageLedger:
        """Triggers synchronous rounds 1..rounds and gathers all node ledgers."""
        if rounds < 1:
            raise ValueError(f"rounds must be >= 1, got {rounds}.")

        node_ids = list(self.matrix.node_ids)
        self.round_durations = {}
        for round_id in range(1, rounds + 1):
            t0 = time.perf_counter()
            with futures.ThreadPoolExecutor(max_workers=len(node_ids)) as executor:
                fut_to_nid = {
                    executor.submit(self._trigger_node_round, nid, round_id): nid
                    for nid in node_ids
                }
                for fut in futures.as_completed(fut_to_nid):
                    nid = fut_to_nid[fut]
                    resp = fut.result()
                    if not resp.success:
                        raise RuntimeError(
                            f"Node {nid} failed in round {round_id}: {resp.message}"
                        )
            self.round_durations[round_id] = time.perf_counter() - t0

        return self.collect_ledger()

    def _trigger_node_round(self, node_id: str, round_id: int):
        addr = self.address_book[node_id]
        with grpc.insecure_channel(addr) as channel:
            stub = PeerNodeServiceStub(channel)
            return stub.StartRound(
                StartRoundRequest(round_id=round_id), timeout=self.rpc_timeout
            )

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
        return combined
