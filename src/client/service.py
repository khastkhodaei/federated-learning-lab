import logging
from typing import Any
import grpc

from src.transport.federated_pb2 import TrainRequest, TrainResponse
from src.transport.federated_pb2_grpc import NodeServiceServicer
from src.transport.ledger import StarCommLedger

logger = logging.getLogger(__name__)


class ClientNodeServicer(NodeServiceServicer):
    """gRPC servicer for a client node to receive training requests from server or peers."""

    def __init__(self, node: Any, ledger: StarCommLedger | None = None) -> None:
        self.node = node
        self.ledger = ledger

    def TrainRound(
        self, request: TrainRequest, context: grpc.ServicerContext
    ) -> TrainResponse:
        cid = str(self.node.node_id)
        logger.info(
            "Node %s received TrainRound request (round %d, %d epochs)",
            self.node.node_id,
            request.round_id,
            request.epochs,
        )
        if self.ledger is not None:
            self.ledger.record(
                sender="server",
                receiver=cid,
                rpc_method="TrainRound_Request",
                payload_bytes=request.weights,
                status="OK",
                round_id=request.round_id,
                observer=f"client:{cid}",
            )

        if hasattr(self.node, "begin_round_activity") and callable(
            self.node.begin_round_activity
        ):
            self.node.begin_round_activity()
        try:
            if hasattr(self.node, "on_train_round") and callable(
                self.node.on_train_round
            ):
                resp = self.node.on_train_round(request)
            else:
                resp = TrainResponse(
                    node_id=cid,
                    num_samples=0,
                    weights=request.weights,
                    success=True,
                    message=f"Node {self.node.node_id} completed round {request.round_id}.",
                )
        finally:
            if hasattr(self.node, "end_round_activity") and callable(
                self.node.end_round_activity
            ):
                self.node.end_round_activity()

        if self.ledger is not None:
            self.ledger.record(
                sender=cid,
                receiver="server",
                rpc_method="TrainRound_Response",
                payload_bytes=resp.weights,
                status="OK" if resp.success else resp.message,
                round_id=request.round_id,
                observer=f"client:{cid}",
            )
        return resp
