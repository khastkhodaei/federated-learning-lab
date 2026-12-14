from typing import Optional
import grpc

from src.transport.grpc_options import DEFAULT_MAX_MESSAGE_BYTES, build_grpc_options
from src.transport.ledger import StarCommLedger
from src.transport.federated_pb2 import (
    RegisterRequest,
    RegisterResponse,
    UpdateRequest,
    UpdateResponse,
)
from src.transport.federated_pb2_grpc import FederatedServiceStub


class FederatedClient:
    """Client for communicating with the central federated learning server via gRPC."""

    def __init__(
        self,
        target: str = "localhost:50051",
        channel: Optional[grpc.Channel] = None,
        max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
        ledger: StarCommLedger | None = None,
    ) -> None:
        self.target = target
        self.max_message_bytes = max_message_bytes
        self.ledger = ledger
        self.channel = (
            channel
            if channel is not None
            else grpc.insecure_channel(
                self.target, options=build_grpc_options(max_message_bytes)
            )
        )
        self.stub = FederatedServiceStub(self.channel)

    def register_node(self, node_id: str, address: str = "") -> RegisterResponse:
        request = RegisterRequest(node_id=node_id, address=address)
        resp = self.stub.RegisterNode(request)
        if self.ledger is not None:
            self.ledger.record(
                sender=node_id,
                receiver="server",
                rpc_method="RegisterNode",
                payload_bytes=address.encode("utf-8"),
                status="OK" if resp.success else resp.message,
                round_id=0,
                observer=f"client:{node_id}",
            )
        return resp

    def submit_update(
        self, node_id: str, num_samples: int, weights: bytes
    ) -> UpdateResponse:
        request = UpdateRequest(
            node_id=node_id, num_samples=num_samples, weights=weights
        )
        resp = self.stub.SubmitUpdate(request)
        if self.ledger is not None:
            self.ledger.record(
                sender=node_id,
                receiver="server",
                rpc_method="SubmitUpdate",
                payload_bytes=weights,
                status="OK" if resp.success else resp.message,
                round_id=0,
                observer=f"client:{node_id}",
            )
        return resp

    def close(self) -> None:
        self.channel.close()
