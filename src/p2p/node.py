"""Docker-ready gRPC PeerNode implementation for Phase 1 P2P communication."""

from collections.abc import Callable, Mapping, Sequence
from concurrent import futures
import logging
import random
import threading

import grpc

from src.p2p.ledger import MessageLedger, sha256_bytes
from src.p2p.matrix import TopologyMatrix
from src.p2p.p2p_pb2 import (
    DeliverAck,
    LedgerRequest,
    LedgerResponse,
    PeerMessage,
    ProtoLedgerEntry,
    ReadyRequest,
    ReadyResponse,
    StartRoundRequest,
    StartRoundResponse,
)
from src.p2p.p2p_pb2_grpc import (
    PeerNodeServiceServicer,
    PeerNodeServiceStub,
    add_PeerNodeServiceServicer_to_server,
)
from src.p2p.policy import NoOpTransportPolicy, TransportPolicy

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
        return LedgerResponse(node_id=self._node.node_id, entries=entries)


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
        extra_out_neighbors: Sequence[str] = (),
        max_workers: int = 8,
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
        if payload_fn is not None:
            self.payload_fn = payload_fn
        elif payload_bytes is not None:
            self.payload_fn = sized_payload_factory(int(payload_bytes))
        else:
            self.payload_fn = default_payload_factory
        self._extra_out_neighbors = tuple(str(x) for x in extra_out_neighbors)
        self._max_workers = max_workers
        self.rpc_timeout = float(rpc_timeout)
        self.max_message_bytes = int(max_message_bytes)

        self.out_neighbors: tuple[str, ...] = self.matrix.out_neighbors(self.node_id)
        self.ledger = MessageLedger()
        self._inbox_lock = threading.Lock()
        self.received_inbox: dict[int, dict[str, bytes]] = {}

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
            futures.ThreadPoolExecutor(max_workers=self._max_workers),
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

    def on_start_round(self, round_id: int) -> StartRoundResponse:
        """Executes one synchronous send phase to configured out-neighbors."""
        targets = self._targets_for_round()
        raw_payload = self.payload_fn(self.node_id, round_id, self.seed)

        for receiver in targets:
            peer_addr = self.address_book.get(receiver)
            if not peer_addr:
                return StartRoundResponse(
                    success=False,
                    node_id=self.node_id,
                    round_id=round_id,
                    message=f"Missing address for peer '{receiver}'.",
                )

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
                return StartRoundResponse(
                    success=False,
                    node_id=self.node_id,
                    round_id=round_id,
                    message=f"Peer '{receiver}' rejected message in round {round_id}.",
                )

        return StartRoundResponse(
            success=True,
            node_id=self.node_id,
            round_id=round_id,
            message=f"sent={len(targets)}",
        )

    def on_deliver_message(self, request: PeerMessage) -> DeliverAck:
        """Receives opaque bytes from a peer and records them in inbox and ledger."""
        incoming_bytes = self.policy.before_receive(
            request.sender,
            request.receiver,
            request.round_id,
            bytes(request.payload_bytes),
        )
        with self._inbox_lock:
            round_box = self.received_inbox.setdefault(request.round_id, {})
            round_box[request.sender] = incoming_bytes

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
