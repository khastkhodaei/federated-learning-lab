from __future__ import annotations

from concurrent import futures
from dataclasses import dataclass, field
import logging
import os
import sys
from typing import TYPE_CHECKING, Any

# Ensure repository root is on sys.path for direct execution
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import grpc

try:
    import torch
    from torch import nn
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from src.baselines.base import ServerStrategy

from src.server.service import FederatedServerServicer
from src.transport.grpc_options import DEFAULT_MAX_MESSAGE_BYTES, build_grpc_options
from src.transport.ledger import StarCommLedger, compute_sha256
from src.transport.federated_pb2 import TrainRequest, TrainResponse
from src.transport.federated_pb2_grpc import (
    NodeServiceStub,
    add_FederatedServiceServicer_to_server,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RoundReport:
    """Structured per-round outcome summary for centralized star dispatch."""

    round_id: int
    target_nodes: tuple[str, ...]
    responded_nodes: tuple[str, ...]
    failed_nodes: dict[str, str] = field(default_factory=dict)
    outcome: str = "all_succeeded"

    def summary(self) -> str:
        failed_desc = ", ".join(
            f"{nid} ({reason})" for nid, reason in sorted(self.failed_nodes.items())
        ) or "none"
        responded_desc = ", ".join(self.responded_nodes) or "none"
        return (
            f"round={self.round_id} outcome={self.outcome} "
            f"responded=[{responded_desc}] failed=[{failed_desc}]"
        )


def _format_rpc_failure(err: Exception) -> str:
    """Formats gRPC or transport exception with status code and details."""
    if isinstance(err, grpc.RpcError):
        code = err.code() if hasattr(err, "code") else None
        code_name = code.name if code is not None else "RPC_ERROR"
        details = err.details() if hasattr(err, "details") else str(err)
        return f"{code_name}: {details}"
    return f"{type(err).__name__}: {err}"


class FederatedServer:
    """Manages the gRPC server lifecycle for the central federated coordinator."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 50051,
        model: nn.Module | None = None,
        seed: int | None = None,
        servicer: FederatedServerServicer | None = None,
        strategy: ServerStrategy | None = None,
        criterion: nn.Module | None = None,
        max_workers: int = 10,
        max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
        ledger: StarCommLedger | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.seed = seed
        self.criterion = (
            criterion
            if criterion is not None
            else (nn.CrossEntropyLoss() if nn is not None else None)
        )
        if model is not None:
            self.global_model = model
        elif seed is not None:
            from src.models.cnn import SimpleCNN

            self.global_model = SimpleCNN(seed=seed)
        else:
            self.global_model = None

        if strategy is not None:
            self.strategy = strategy
        elif torch is not None:
            from src.baselines.fedavg.strategy import FedAvgServerStrategy

            self.strategy = FedAvgServerStrategy()
        else:
            self.strategy = None
        self.client_weights: dict[str, bytes] = {}
        self.max_message_bytes = max_message_bytes
        self.ledger = ledger
        self.last_round_report: RoundReport | None = None
        self.round_reports: dict[int, RoundReport] = {}
        self.servicer = (
            servicer
            if servicer is not None
            else FederatedServerServicer(ledger=ledger)
        )
        self.server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=max_workers),
            options=build_grpc_options(self.max_message_bytes),
        )
        add_FederatedServiceServicer_to_server(self.servicer, self.server)
        self.bound_port = self.server.add_insecure_port(f"{self.host}:{self.port}")

    def get_global_weights(self) -> bytes:
        """Returns the current global model parameters serialized as raw bytes."""
        if self.global_model is None:
            return b""
        from src.utils.serialization import model_to_bytes

        return model_to_bytes(self.global_model)

    def set_global_weights(self, weights: bytes) -> None:
        """Loads serialized weights into the server's global model."""
        if self.global_model is not None and weights:
            from src.utils.serialization import load_bytes_into_model

            load_bytes_into_model(weights, self.global_model)

    def start(self) -> None:
        """Starts the gRPC server to accept incoming connections."""
        self.server.start()
        logger.info(
            "FederatedServer started and listening on %s:%d",
            self.host,
            self.bound_port,
        )

    def stop(self, grace: int = 0) -> None:
        """Stops the gRPC server."""
        self.server.stop(grace)
        logger.info("FederatedServer stopped.")

    def wait_for_termination(self) -> None:
        """Blocks until the server terminates."""
        self.server.wait_for_termination()

    def trigger_round(
        self,
        round_id: int,
        weights: bytes | dict[str, bytes] | None = None,
        epochs: int = 1,
        timeout: float | None = None,
        aggregate: bool = False,
    ) -> list[TrainResponse]:
        """Commands all registered nodes to execute a training round in parallel

        and waits until all responses are collected (synchronous round barrier).
        If weights are not explicitly provided, uses client-specific weights if available,
        or the server's initial/current global model.
        If aggregate is True, aggregates the updates via the configured strategy and updates the global model.
        """
        if weights is not None:
            payload = weights
        elif self.client_weights:
            payload = self.client_weights
        else:
            payload = self.get_global_weights()

        if isinstance(self.servicer, FederatedServerServicer):
            registered = self.servicer.get_registered_nodes()
        else:
            registered = dict(self.servicer.registered_nodes)

        valid_nodes = {nid: addr for nid, addr in registered.items() if addr}
        failed_nodes: dict[str, str] = {
            nid: "invalid_or_empty_address"
            for nid, addr in registered.items()
            if not addr
        }

        ledger = getattr(self, "ledger", None)
        max_message_bytes = getattr(self, "max_message_bytes", DEFAULT_MAX_MESSAGE_BYTES)

        if not valid_nodes:
            outcome = "no_registered_nodes" if not failed_nodes else "terminated_no_survivors"
            report = RoundReport(
                round_id=round_id,
                target_nodes=tuple(sorted(registered.keys())),
                responded_nodes=(),
                failed_nodes=failed_nodes,
                outcome=outcome,
            )
            self.last_round_report = report
            if hasattr(self, "round_reports") and isinstance(self.round_reports, dict):
                self.round_reports[round_id] = report
            if failed_nodes:
                logger.error("Round dispatch halted: %s", report.summary())
            else:
                logger.warning(
                    "No registered nodes with reachable addresses to trigger round %d.",
                    round_id,
                )
            return []

        payload_desc = (
            f"{len(payload)} client models"
            if isinstance(payload, dict)
            else f"{len(payload)} bytes"
        )
        logger.info(
            "Triggering round %d on %d nodes in parallel (epochs: %d, payload: %s)...",
            round_id,
            len(valid_nodes),
            epochs,
            payload_desc,
        )

        def _call_node(node_id: str, address: str) -> TrainResponse:
            if isinstance(payload, dict):
                node_payload = payload.get(node_id, self.get_global_weights())
            else:
                node_payload = payload
            if ledger is not None:
                ledger.record_hash(
                    sender="server",
                    receiver=node_id,
                    rpc_method="TrainRound_Request",
                    payload_size=len(node_payload),
                    payload_sha256=compute_sha256(node_payload),
                    status="OK",
                    round_id=round_id,
                    observer="server",
                )
            with grpc.insecure_channel(
                address, options=build_grpc_options(max_message_bytes)
            ) as channel:
                stub = NodeServiceStub(channel)
                req = TrainRequest(
                    round_id=round_id, weights=node_payload, epochs=epochs
                )
                return stub.TrainRound(req, timeout=timeout)

        responses: list[TrainResponse] = []
        responded_ids: list[str] = []
        with futures.ThreadPoolExecutor(max_workers=len(valid_nodes)) as executor:
            future_to_node = {
                executor.submit(_call_node, nid, addr): nid
                for nid, addr in valid_nodes.items()
            }
            for fut in futures.as_completed(future_to_node):
                nid = future_to_node[fut]
                try:
                    res = fut.result()
                    if res.success:
                        responses.append(res)
                        responded_ids.append(nid)
                        if ledger is not None:
                            ledger.record(
                                sender=nid,
                                receiver="server",
                                rpc_method="TrainRound_Response",
                                payload_bytes=res.weights,
                                status="OK",
                                round_id=round_id,
                                observer="server",
                            )
                        logger.info(
                            "Received TrainRound response from %s (success: %s)",
                            nid,
                            res.success,
                        )
                    else:
                        failed_nodes[nid] = f"RESPONSE_FAILED: {res.message or 'success=False'}"
                        responses.append(res)
                        if ledger is not None:
                            ledger.record(
                                sender=nid,
                                receiver="server",
                                rpc_method="TrainRound_Response",
                                payload_bytes=res.weights,
                                status=failed_nodes[nid],
                                round_id=round_id,
                                observer="server",
                            )
                        logger.error(
                            "Client %s failed in round %d: %s",
                            nid,
                            round_id,
                            failed_nodes[nid],
                        )
                except Exception as err:  # noqa: BLE001
                    failed_nodes[nid] = _format_rpc_failure(err)
                    if ledger is not None:
                        ledger.record_hash(
                            sender=nid,
                            receiver="server",
                            rpc_method="TrainRound_Response",
                            payload_size=0,
                            payload_sha256="",
                            status=failed_nodes[nid],
                            round_id=round_id,
                            observer="server",
                        )
                    logger.error(
                        "Failed to train round %d on node %s: %s",
                        round_id,
                        nid,
                        failed_nodes[nid],
                    )

        responded_sorted = tuple(sorted(responded_ids))
        if not failed_nodes:
            outcome = "all_succeeded"
        elif responded_sorted:
            outcome = "continued_with_survivors"
        else:
            outcome = "terminated_no_survivors"

        report = RoundReport(
            round_id=round_id,
            target_nodes=tuple(sorted(registered.keys())),
            responded_nodes=responded_sorted,
            failed_nodes=failed_nodes,
            outcome=outcome,
        )
        self.last_round_report = report
        if hasattr(self, "round_reports") and isinstance(self.round_reports, dict):
            self.round_reports[round_id] = report

        if failed_nodes:
            logger.error("Round failure summary: %s", report.summary())
        else:
            logger.info(
                "Round %d completed. Gathered %d/%d updates.",
                round_id,
                len(responses),
                len(valid_nodes),
            )

        if aggregate:
            self.aggregate_responses(responses, round_id=round_id)

        return responses

    def aggregate_responses(
        self, responses: list[TrainResponse], round_id: int = 1
    ) -> bytes | None:
        """Aggregates successful TrainRound responses using the configured strategy and updates the global model.

        Returns:
            Serialized aggregated parameter bytes, or None if no valid updates.
        """
        from src.utils.serialization import bytes_to_vector

        expected_bytes = len(self.get_global_weights()) if self.global_model is not None else None

        valid_responses: list[TrainResponse] = []
        seen_node_ids: set[str] = set()

        for r in responses:
            if not r.success or not r.weights:
                continue
            if r.num_samples < 0:
                logger.warning(
                    "Discarding response from node %s: invalid negative sample count (%d).",
                    r.node_id,
                    r.num_samples,
                )
                continue
            if len(r.weights) % 4 != 0:
                logger.warning(
                    "Discarding unaligned corrupted payload from node %s (%d bytes).",
                    r.node_id,
                    len(r.weights),
                )
                continue
            if expected_bytes is not None and expected_bytes > 0 and len(r.weights) != expected_bytes:
                logger.warning(
                    "Discarding corrupted payload from node %s: expected %d bytes, got %d.",
                    r.node_id,
                    expected_bytes,
                    len(r.weights),
                )
                continue
            if not bool(torch.isfinite(bytes_to_vector(r.weights)).all().item()):
                logger.warning(
                    "Discarding non-finite (NaN/Inf) weight payload from node %s.",
                    r.node_id,
                )
                continue

            node_key = str(r.node_id)
            if node_key in seen_node_ids:
                logger.warning(
                    "Discarding duplicate response from node %s in round %d.",
                    r.node_id,
                    round_id,
                )
                continue
            seen_node_ids.add(node_key)
            valid_responses.append(r)

        if not valid_responses:
            logger.warning(
                "No successful client updates with weights to aggregate."
            )
            return None

        # Sort deterministically by node_id so async completion order never perturbs aggregation
        valid_responses.sort(key=lambda r: str(r.node_id))
        valid_updates = [(r.weights, r.num_samples) for r in valid_responses]
        client_ids = [r.node_id for r in valid_responses]

        aggregated_bytes = self.strategy.aggregate(
            global_model=self.global_model,
            client_updates=valid_updates,
            round_id=round_id,
            client_ids=client_ids,
            responses=valid_responses,
        )

        # Retain client-specific models if strategy generates them
        if hasattr(self.strategy, "client_weights") and isinstance(self.strategy.client_weights, dict):
            self.client_weights = dict(self.strategy.client_weights)

        logger.info(
            "Server global model updated via %s aggregation (%d bytes).",
            self.strategy.__class__.__name__,
            len(aggregated_bytes),
        )
        return aggregated_bytes


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [SERVER] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 50051
    server = FederatedServer(host="0.0.0.0", port=port)
    server.start()
    print(
        f"\n>>> Federated Server is running on port {server.bound_port}. Press Ctrl+C to stop.\n"
    )
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        print("\nStopping server...")
        server.stop(grace=1)
