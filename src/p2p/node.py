"""Docker-ready gRPC PeerNode implementation for Phase 1 P2P communication."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent import futures
import logging
import random
import threading
import time

import grpc

from src.p2p.ledger import MessageLedger, sha256_bytes
from src.p2p.matrix import TopologyMatrix
from src.p2p.p2p_pb2 import (
    DeliverAck,
    LedgerRequest,
    LedgerResponse,
    PeerMessage,
    ProtoChurnEvent,
    ProtoLedgerEntry,
    ProtoRejectedEvent,
    ReadyRequest,
    ReadyResponse,
    StartRoundRequest,
    StartRoundResponse,
    StateRequest,
    StateResponse,
)
from src.p2p.p2p_pb2_grpc import (
    PeerNodeServiceServicer,
    PeerNodeServiceStub,
    add_PeerNodeServiceServicer_to_server,
)
from src.p2p.policy import NoOpTransportPolicy, TransportPolicy
from src.p2p.scalar import NodeStateHandler

logger = logging.getLogger(__name__)

DEFAULT_MAX_MESSAGE_BYTES = 128 * 1024 * 1024  # 128 MiB


def grpc_message_options(max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES) -> list[tuple[str, int]]:
    """Returns gRPC server/channel options raising send/receive message size limits."""
    limit = int(max_message_bytes)
    return [
        ("grpc.max_send_message_length", limit),
        ("grpc.max_receive_message_length", limit),
    ]


def default_payload_factory(node_id: str, round_id: int, seed: int) -> bytes:
    """Deterministic opaque payload bytes parameterized by (seed, node_id, round_id)."""
    return f"{node_id}:r{round_id}:s{seed}".encode("utf-8")


def sized_payload_factory(num_bytes: int) -> Callable[[str, int, int], bytes]:
    """Builds a deterministic random-byte payload generator of exact byte length."""
    if num_bytes < 0:
        raise ValueError(f"num_bytes must be >= 0, got {num_bytes}.")

    def _factory(node_id: str, round_id: int, seed: int) -> bytes:
        rng = random.Random(f"{seed}:{node_id}:{round_id}:{num_bytes}")
        return rng.randbytes(num_bytes)

    return _factory


class _PeerServicer(PeerNodeServiceServicer):
    """Thin gRPC servicer delegating RPCs to PeerNode."""

    def __init__(self, node: "PeerNode") -> None:
        self._node = node

    def Ready(self, request: ReadyRequest, context: grpc.ServicerContext) -> ReadyResponse:
        return ReadyResponse(ready=self._node.is_ready, node_id=self._node.node_id)

    def StartRound(
        self, request: StartRoundRequest, context: grpc.ServicerContext
    ) -> StartRoundResponse:
        return self._node.on_start_round(request.round_id)

    def DeliverMessage(
        self, request: PeerMessage, context: grpc.ServicerContext
    ) -> DeliverAck:
        return self._node.on_deliver_message(request)

    def GetLedger(
        self, request: LedgerRequest, context: grpc.ServicerContext
    ) -> LedgerResponse:
        entries = [
            ProtoLedgerEntry(
                round_id=e.round_id,
                sender=e.sender,
                receiver=e.receiver,
                num_bytes=e.num_bytes,
                sha256=e.sha256,
                direction=e.direction,
            )
            for e in self._node.ledger.entries
        ]
        churn_events = [
            ProtoChurnEvent(
                round_id=ev.round_id,
                receiver=ev.receiver,
                missing_senders=list(ev.missing_senders),
                received_senders=list(ev.received_senders),
            )
            for ev in self._node.ledger.churn_events
        ]
        rejected_events = [
            ProtoRejectedEvent(
                round_id=ev.round_id,
                sender=ev.sender,
                receiver=ev.receiver,
                reason=ev.reason,
                num_bytes=ev.num_bytes,
                sha256=ev.sha256,
            )
            for ev in self._node.ledger.rejected_events
        ]
        return LedgerResponse(
            node_id=self._node.node_id,
            entries=entries,
            churn_events=churn_events,
            rejected_events=rejected_events,
        )

    def GetState(
        self, request: StateRequest, context: grpc.ServicerContext
    ) -> StateResponse:
        state_bytes = (
            self._node.state_handler.serialize()
            if self._node.state_handler is not None
            else b""
        )
        return StateResponse(node_id=self._node.node_id, state_bytes=state_bytes)


class PeerNode:
    """Independent gRPC peer node communicating strictly along adjacency matrix edges."""

    def __init__(
        self,
        node_id: str,
        matrix: TopologyMatrix,
        address_book: Mapping[str, str],
        host: str = "127.0.0.1",
        port: int = 0,
        seed: int = 42,
        policy: TransportPolicy | None = None,
        payload_fn: Callable[[str, int, int], bytes] | None = None,
        payload_bytes: int | None = None,
        state_handler: NodeStateHandler | None = None,
        extra_out_neighbors: Sequence[str] = (),
        extra_in_neighbors: Sequence[str] = (),
        silent_rounds: Iterable[int] = (),
        churn_mode: bool = False,
        wait_timeout: float = 30.0,
        accept_unexpected_neighbors: bool = False,
        allow_duplicates: bool = False,
        max_workers: int | None = None,
        rpc_timeout: float = 60.0,
        max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
    ) -> None:
        self.node_id = str(node_id)
        self.matrix = matrix
        self.address_book = address_book
        self.host = host
        self.port = int(port)
        self.seed = int(seed)
        self.policy: TransportPolicy = policy if policy is not None else NoOpTransportPolicy()
        self.state_handler: NodeStateHandler | None = state_handler
        if payload_fn is not None:
            self.payload_fn = payload_fn
        elif payload_bytes is not None:
            self.payload_fn = sized_payload_factory(int(payload_bytes))
        else:
            self.payload_fn = default_payload_factory
        self._extra_out_neighbors = tuple(str(x) for x in extra_out_neighbors)
        self._silent_rounds: set[int] = {int(r) for r in silent_rounds}
        self.churn_mode: bool = bool(churn_mode)
        self.wait_timeout: float = float(wait_timeout)
        self._accept_unexpected_neighbors: bool = bool(accept_unexpected_neighbors)
        self._allow_duplicates: bool = bool(allow_duplicates)
        self.max_workers: int = (
            int(max_workers)
            if max_workers is not None
            else max(32, 2 * self.matrix.num_nodes + 8)
        )
        self.rpc_timeout = float(rpc_timeout)
        self.max_message_bytes = int(max_message_bytes)

        base_in = list(self.matrix.in_neighbors(self.node_id))
        for src in extra_in_neighbors:
            s_src = str(src)
            if s_src not in base_in:
                base_in.append(s_src)
        self.in_neighbors: tuple[str, ...] = tuple(base_in)
        self.out_neighbors: tuple[str, ...] = self.matrix.out_neighbors(self.node_id)
        self.ledger = MessageLedger()
        self._inbox_cond = threading.Condition()
        self.received_inbox: dict[int, dict[str, bytes]] = {}
        self._completed_rounds: set[int] = set()

        self._server: grpc.Server | None = None
        self.listening_port: int | None = None
        self.address: str = ""
        self._ready = False

    @property
    def is_ready(self) -> bool:
        return self._ready

    def start(self) -> str:
        """Starts the gRPC PeerNodeService server and marks node ready."""
        self._server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=self.max_workers),
            options=grpc_message_options(self.max_message_bytes),
        )
        add_PeerNodeServiceServicer_to_server(_PeerServicer(self), self._server)
        self.listening_port = self._server.add_insecure_port(f"{self.host}:{self.port}")
        self._server.start()
        self.address = f"{self.host}:{self.listening_port}"
        self._ready = True
        logger.info(
            "PeerNode %s ready at %s (out_neighbors=%s)",
            self.node_id,
            self.address,
            self.out_neighbors,
        )
        return self.address

    def stop(self, grace: float = 0.0) -> None:
        self._ready = False
        if self._server is not None:
            self._server.stop(grace)
            self._server = None

    def wait_for_termination(self) -> None:
        if self._server is not None:
            self._server.wait_for_termination()

    def _targets_for_round(self) -> tuple[str, ...]:
        if not self._extra_out_neighbors:
            return self.out_neighbors
        combined = list(self.out_neighbors)
        for target in self._extra_out_neighbors:
            if target not in combined:
                combined.append(target)
        return tuple(combined)

    def wait_for_round_messages(
        self, round_id: int, timeout: float | None = None
    ) -> dict[str, bytes]:
        """Waits until round_id messages arrive from every matrix in-neighbor."""
        eff_timeout = self.wait_timeout if timeout is None else float(timeout)
        deadline = time.monotonic() + eff_timeout
        expected = set(self.in_neighbors)

        with self._inbox_cond:
            while True:
                round_box = self.received_inbox.get(round_id, {})
                missing = sorted(expected - set(round_box.keys()))
                if not missing:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    present = sorted(expected & set(round_box.keys()))
                    if not self.churn_mode:
                        raise TimeoutError(
                            f"Node '{self.node_id}' round {round_id} timed out waiting "
                            f"for in-neighbors: {', '.join(missing)}"
                        )
                    self.ledger.record_churn(
                        round_id=round_id,
                        receiver=self.node_id,
                        missing_senders=missing,
                        received_senders=present,
                    )
                    break
                self._inbox_cond.wait(timeout=remaining)

            if self._accept_unexpected_neighbors:
                return dict(self.received_inbox.get(round_id, {}))
            round_box = self.received_inbox.get(round_id, {})
            return {k: v for k, v in round_box.items() if k in expected}

    def _send_to_peer(self, receiver: str, round_id: int, raw_payload: bytes) -> str | None:
        peer_addr = self.address_book.get(receiver)
        if not peer_addr:
            return f"Missing address for peer '{receiver}'."

        outgoing_bytes = self.policy.before_send(
            self.node_id, receiver, round_id, raw_payload
        )
        self.ledger.record(
            round_id=round_id,
            sender=self.node_id,
            receiver=receiver,
            payload_bytes=outgoing_bytes,
            direction="sent",
        )

        with grpc.insecure_channel(
            peer_addr,
            options=grpc_message_options(self.max_message_bytes),
        ) as channel:
            stub = PeerNodeServiceStub(channel)
            ack = stub.DeliverMessage(
                PeerMessage(
                    sender=self.node_id,
                    receiver=receiver,
                    round_id=round_id,
                    payload_bytes=outgoing_bytes,
                ),
                timeout=self.rpc_timeout,
            )
        if not ack.accepted:
            return f"Peer '{receiver}' rejected message in round {round_id}."
        return None

    def on_start_round(self, round_id: int) -> StartRoundResponse:
        """Executes send phase, waits for all in-neighbors for round_id, and updates state."""
        if self.state_handler is not None:
            raw_payload = self.state_handler.serialize()
        else:
            raw_payload = self.payload_fn(self.node_id, round_id, self.seed)

        if round_id not in self._silent_rounds:
            targets = self._targets_for_round()
            if targets:
                pool_size = min(len(targets), self.max_workers)
                with futures.ThreadPoolExecutor(max_workers=pool_size) as executor:
                    futs = [
                        executor.submit(self._send_to_peer, receiver, round_id, raw_payload)
                        for receiver in targets
                    ]
                    for fut in futures.as_completed(futs):
                        err_msg = fut.result()
                        if err_msg is not None:
                            return StartRoundResponse(
                                success=False,
                                node_id=self.node_id,
                                round_id=round_id,
                                message=err_msg,
                            )

        try:
            received = self.wait_for_round_messages(round_id)
        except TimeoutError as err:
            return StartRoundResponse(
                success=False,
                node_id=self.node_id,
                round_id=round_id,
                message=f"TIMEOUT: {err}",
            )

        with self._inbox_cond:
            self._completed_rounds.add(round_id)

        if self.state_handler is not None:
            self.state_handler.aggregate(round_id, received)

        return StartRoundResponse(
            success=True,
            node_id=self.node_id,
            round_id=round_id,
            message=f"round {round_id} done",
        )

    def on_deliver_message(self, request: PeerMessage) -> DeliverAck:
        """Receives opaque bytes, rejecting late or duplicate deliveries in the ledger."""
        incoming_bytes = self.policy.before_receive(
            request.sender,
            request.receiver,
            request.round_id,
            bytes(request.payload_bytes),
        )
        with self._inbox_cond:
            if request.round_id in self._completed_rounds:
                self.ledger.record_rejected(
                    round_id=request.round_id,
                    sender=request.sender,
                    receiver=request.receiver,
                    reason="late",
                    payload_bytes=incoming_bytes,
                )
                return DeliverAck(
                    accepted=False,
                    num_bytes=len(incoming_bytes),
                    sha256=sha256_bytes(incoming_bytes),
                )

            round_box = self.received_inbox.setdefault(request.round_id, {})
            if not self._allow_duplicates and request.sender in round_box:
                self.ledger.record_rejected(
                    round_id=request.round_id,
                    sender=request.sender,
                    receiver=request.receiver,
                    reason="duplicate",
                    payload_bytes=incoming_bytes,
                )
                return DeliverAck(
                    accepted=False,
                    num_bytes=len(incoming_bytes),
                    sha256=sha256_bytes(incoming_bytes),
                )

            round_box[request.sender] = incoming_bytes
            self._inbox_cond.notify_all()

        self.ledger.record(
            round_id=request.round_id,
            sender=request.sender,
            receiver=request.receiver,
            payload_bytes=incoming_bytes,
            direction="received",
        )
        return DeliverAck(
            accepted=True,
            num_bytes=len(incoming_bytes),
            sha256=sha256_bytes(incoming_bytes),
        )
