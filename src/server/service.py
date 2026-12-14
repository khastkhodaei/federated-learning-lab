import logging
import threading
from typing import Dict
import grpc

from src.transport.federated_pb2 import (
    RegisterRequest,
    RegisterResponse,
    UpdateRequest,
    UpdateResponse,
)
from src.transport.federated_pb2_grpc import FederatedServiceServicer
from src.transport.ledger import StarCommLedger

logger = logging.getLogger(__name__)


class FederatedServerServicer(FederatedServiceServicer):
    """gRPC servicer handling client node registration and model updates."""

    def __init__(self, ledger: StarCommLedger | None = None) -> None:
        self._lock = threading.Lock()
        self.registered_nodes: Dict[str, str] = {}
        self.updates: Dict[str, UpdateRequest] = {}
        self.ledger = ledger

    def get_registered_nodes(self) -> Dict[str, str]:
        """Returns a thread-safe snapshot of currently registered client nodes."""
        with self._lock:
            return dict(self.registered_nodes)

    def RegisterNode(
        self, request: RegisterRequest, context: grpc.ServicerContext
    ) -> RegisterResponse:
        node_id = request.node_id.strip()
        if not node_id:
            logger.warning("Rejected registration with empty node_id (address=%r)", request.address)
            return RegisterResponse(
                success=False,
                message="Registration rejected: node_id must be non-empty.",
            )

        with self._lock:
            previous = self.registered_nodes.get(node_id)
            if previous is not None:
                if previous == request.address:
                    logger.info(
                        "Node %s re-registered idempotently at '%s'",
                        node_id,
                        request.address or "none",
                    )
                    return RegisterResponse(
                        success=True,
                        message=f"Node {node_id} re-registered.",
                    )
                self.registered_nodes[node_id] = request.address
                logger.warning(
                    "Node %s updated registered address from '%s' to '%s'",
                    node_id,
                    previous or "none",
                    request.address or "none",
                )
                return RegisterResponse(
                    success=True,
                    message=f"Node {node_id} re-registered with updated address.",
                )

            self.registered_nodes[node_id] = request.address

        if self.ledger is not None:
            self.ledger.record(
                sender=node_id,
                receiver="server",
                rpc_method="RegisterNode",
                payload_bytes=request.address.encode("utf-8"),
                status="OK",
                round_id=0,
                observer="server",
            )

        logger.info(
            "Registered node: %s at address: '%s'",
            node_id,
            request.address or "none",
        )
        return RegisterResponse(
            success=True, message=f"Node {node_id} registered."
        )

    def SubmitUpdate(
        self, request: UpdateRequest, context: grpc.ServicerContext
    ) -> UpdateResponse:
        node_id = request.node_id.strip()
        if not node_id:
            return UpdateResponse(
                success=False, message="Update rejected: node_id must be non-empty."
            )
        with self._lock:
            self.updates[node_id] = request
        if self.ledger is not None:
            self.ledger.record(
                sender=node_id,
                receiver="server",
                rpc_method="SubmitUpdate",
                payload_bytes=request.weights,
                status="OK",
                round_id=0,
                observer="server",
            )
        logger.info(
            "Received update from %s (samples: %d, weights: %d bytes)",
            node_id,
            request.num_samples,
            len(request.weights),
        )
        return UpdateResponse(
            success=True, message=f"Update received from {node_id}."
        )
