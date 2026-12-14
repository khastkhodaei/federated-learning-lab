from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Iterable
from concurrent import futures
from typing import TYPE_CHECKING, Any

# Ensure repository root is on sys.path for direct execution
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import grpc

try:
    import torch
    from torch import nn
    from torch.optim import Optimizer
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    Optimizer = Any  # type: ignore[assignment,misc]

if TYPE_CHECKING:
    from src.baselines.base import ClientTrainer

from src.client.service import ClientNodeServicer
from src.transport.client import FederatedClient
from src.transport.grpc_options import DEFAULT_MAX_MESSAGE_BYTES, build_grpc_options
from src.transport.ledger import StarCommLedger
from src.transport.federated_pb2 import (
    RegisterResponse,
    TrainRequest,
    TrainResponse,
    UpdateResponse,
)
from src.transport.federated_pb2_grpc import add_NodeServiceServicer_to_server

logger = logging.getLogger(__name__)


class Node:
    """Represents a client node in a federated learning network.

    Manages local model parameters, private dataset partitions,
    and handles incoming gRPC TrainRound RPCs from the server.
    """

    def __init__(
        self,
        node_id: str | int,
        data: Any | None = None,
        test_data: Any | None = None,
        model: nn.Module | None = None,
        transport: FederatedClient | None = None,
        criterion: nn.Module | None = None,
        optimizer_fn: Callable[[Iterable[nn.Parameter]], Optimizer] | None = None,
        lr: float = 0.01,
        device: str | torch.device = "cpu",
        host: str = "127.0.0.1",
        port: int | None = None,
        advertise_host: str | None = None,
        trainer: ClientTrainer | None = None,
        max_workers: int = 5,
        max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
        ledger: StarCommLedger | None = None,
    ) -> None:
        self.node_id = str(node_id)
        self.data = data
        self.test_data = test_data
        self.device = torch.device(device) if torch is not None else str(device)
        self.model = model.to(self.device) if model is not None else None
        self.transport = transport
        self.lr = lr
        self.criterion = (
            criterion
            if criterion is not None
            else (nn.CrossEntropyLoss() if nn is not None else None)
        )

        if optimizer_fn is not None:
            self._optimizer_fn = optimizer_fn
        elif torch is not None:
            self._optimizer_fn = lambda params: torch.optim.SGD(
                params, lr=self.lr, momentum=0.9
            )
        else:
            self._optimizer_fn = None  # type: ignore[assignment]

        if trainer is not None:
            self.trainer = trainer
        elif torch is not None:
            from src.baselines.fedavg.trainer import FedAvgClientTrainer

            self.trainer = FedAvgClientTrainer()
        else:
            self.trainer = None  # type: ignore[assignment]
        self.host = host
        self.port = port
        self.advertise_host = advertise_host
        self.max_message_bytes = max_message_bytes
        self.ledger = ledger
        self._activity_lock = threading.Lock()
        self._active_rounds: int = 0
        self._last_activity: float = time.monotonic()

        self.server: grpc.Server | None = None
        self.listening_port: int | None = None
        self.address: str = ""

        if self.port is not None:
            resolved_advertise = self._resolve_advertise_host()
            self._start_server(max_workers=max_workers, advertise_host=resolved_advertise)

    def _resolve_advertise_host(self) -> str:
        """Resolves and validates the non-wildcard address advertised to the server."""
        wildcard_hosts = {"", "0.0.0.0", "::", "[::]"}
        if self.advertise_host is not None:
            candidate = self.advertise_host.strip()
            if candidate in wildcard_hosts:
                raise ValueError(
                    f"advertise_host cannot be wildcard or empty (got {self.advertise_host!r})."
                )
            return candidate
        if self.host.strip() in wildcard_hosts:
            raise ValueError(
                f"Must specify non-wildcard advertise_host when binding Node on {self.host!r}."
            )
        return self.host

    def _start_server(self, max_workers: int = 5, advertise_host: str | None = None) -> None:
        """Starts a local gRPC server to listen for TrainRound requests."""
        effective_advertise = advertise_host or self._resolve_advertise_host()
        self.server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=max_workers),
            options=build_grpc_options(self.max_message_bytes),
        )
        servicer = ClientNodeServicer(self, ledger=self.ledger)
        add_NodeServiceServicer_to_server(servicer, self.server)
        self.listening_port = self.server.add_insecure_port(f"{self.host}:{self.port}")
        self.server.start()
        self.address = f"{effective_advertise}:{self.listening_port}"
        logger.info(
            "Node %s listening on %s:%s (advertised as %s)",
            self.node_id,
            self.host,
            self.listening_port,
            self.address,
        )

    def stop(self, grace: int = 0) -> None:
        """Stops the local gRPC listener if running."""
        if self.server is not None:
            self.server.stop(grace)
            logger.info("Node %s listener stopped.", self.node_id)

    def begin_round_activity(self) -> None:
        """Marks a TrainRound RPC as actively executing so idle_timeout pauses."""
        with self._activity_lock:
            self._active_rounds += 1
            self._last_activity = time.monotonic()

    def end_round_activity(self) -> None:
        """Marks completion of an active TrainRound RPC and resets the idle clock."""
        with self._activity_lock:
            if self._active_rounds > 0:
                self._active_rounds -= 1
            self._last_activity = time.monotonic()

    def wait_for_stop(
        self,
        stop_event: threading.Event,
        idle_timeout: float = 0.0,
        poll_interval: float = 0.1,
    ) -> str:
        """Waits until stop_event is set or idle_timeout elapses while no round is active."""
        with self._activity_lock:
            self._last_activity = time.monotonic()

        while not stop_event.is_set():
            if idle_timeout > 0.0:
                with self._activity_lock:
                    active = self._active_rounds
                    idle_elapsed = time.monotonic() - self._last_activity
                if active == 0 and idle_elapsed >= idle_timeout:
                    logger.info(
                        "Node %s idle timeout (%.2fs) reached with no active rounds.",
                        self.node_id,
                        idle_timeout,
                    )
                    return "idle_timeout"
            stop_event.wait(timeout=max(0.02, poll_interval))
        return "signal"

    def register(
        self,
        retry_timeout: float = 0.0,
        retry_interval: float = 0.5,
    ) -> RegisterResponse | None:
        """Registers this node with the central server, optionally retrying until server comes online."""
        if self.transport is None:
            return None

        logger.info("Node %s registering with server...", self.node_id)
        deadline = time.monotonic() + retry_timeout if retry_timeout > 0.0 else None
        last_err: Exception | None = None
        last_resp: RegisterResponse | None = None

        while True:
            try:
                if self.address:
                    response = self.transport.register_node(
                        self.node_id, address=self.address
                    )
                else:
                    response = self.transport.register_node(self.node_id)
                last_resp = response
                if response is not None and response.success:
                    logger.info(
                        "Node %s registration response: %s",
                        self.node_id,
                        response.message,
                    )
                    return response
                if deadline is None:
                    return response
            except grpc.RpcError as err:
                last_err = err
                if deadline is None:
                    raise

            now = time.monotonic()
            if deadline is not None and now >= deadline:
                if last_err is not None:
                    raise TimeoutError(
                        f"Node {self.node_id} registration timed out after {retry_timeout:.2f}s: {last_err}"
                    ) from last_err
                raise TimeoutError(
                    f"Node {self.node_id} registration rejected after {retry_timeout:.2f}s: "
                    f"{last_resp.message if last_resp is not None else 'no response'}"
                )
            time.sleep(min(max(0.01, retry_interval), max(0.01, deadline - now)))

    def send_update(
        self, weights: bytes, num_samples: int
    ) -> UpdateResponse | None:
        """Submits model update to the central server if transport is configured."""
        if self.transport is not None:
            logger.info(
                "Node %s sending update (%d samples, %d bytes) to server...",
                self.node_id,
                num_samples,
                len(weights),
            )
            response = self.transport.submit_update(
                self.node_id, num_samples=num_samples, weights=weights
            )
            logger.info("Node %s update response: %s", self.node_id, response.message)
            return response
        return None

    def train_local(
        self, epochs: int = 1, global_weights: bytes | None = None
    ) -> tuple[bytes, int]:
        """Executes local training on self.data using the configured ClientTrainer.

        Returns:
            Tuple of (serialized_updated_weights, num_samples_trained).
        """
        if self.model is None or self.data is None:
            if self.model is not None:
                from src.utils.serialization import model_to_bytes

                weights = model_to_bytes(self.model)
            else:
                weights = b""
            return weights, 0

        optimizer = self._optimizer_fn(self.model.parameters())
        updated_weights, total_samples, _metrics = self.trainer.train(
            model=self.model,
            dataloader=self.data,
            epochs=epochs,
            criterion=self.criterion,
            optimizer=optimizer,
            device=self.device,
            global_weights=global_weights,
        )
        return updated_weights, total_samples

    def evaluate_local(
        self,
        weights: bytes | None = None,
        dataloader: Any | None = None,
    ) -> dict[str, Any]:
        """Evaluates the local model on private test partition data.

        Args:
            weights: Optional serialized global or round weights to load before evaluation.
            dataloader: Optional explicit DataLoader override (defaults to self.test_data or self.data).

        Returns:
            Dictionary with 'loss', 'accuracy', 'correct', and 'total'.
        """
        eval_model = self.model
        if self.model is not None and weights is not None:
            from src.utils.serialization import load_bytes_into_model

            load_bytes_into_model(weights, self.model)
            eval_model = self.model
        elif hasattr(self.trainer, "personalized_model") and getattr(self.trainer, "personalized_model") is not None:
            eval_model = getattr(self.trainer, "personalized_model")
        elif hasattr(self, "personalized_model") and getattr(self, "personalized_model") is not None:
            eval_model = getattr(self, "personalized_model")

        eval_loader = (
            dataloader
            if dataloader is not None
            else (self.test_data if self.test_data is not None else self.data)
        )
        if eval_model is None or eval_loader is None:
            return {"loss": 0.0, "accuracy": 0.0, "correct": 0, "total": 0}

        # Check if trainer implements adaptation-before-evaluation (e.g. Per-FedAvg)
        if hasattr(self.trainer, "adapt_and_evaluate") and callable(getattr(self.trainer, "adapt_and_evaluate")):
            train_loader = self.data
            if train_loader is not None and self.model is not None:
                return self.trainer.adapt_and_evaluate(
                    model=self.model,
                    train_dataloader=train_loader,
                    eval_dataloader=eval_loader,
                    criterion=self.criterion,
                    device=self.device,
                )

        from src.utils.evaluation import evaluate_model

        return evaluate_model(
            model=eval_model,
            dataloader=eval_loader,
            criterion=self.criterion,
            device=self.device,
        )

    def evaluate_weights_on_local(
        self,
        weights: bytes,
        dataloader: Any | None = None,
    ) -> dict[str, Any]:
        """Evaluates serialized model weights (e.g. post-aggregation global model) on local test data.

        Uses a temporary copy of ``self.model`` so local/personalized weights are never mutated
        and per-client adaptation is skipped.
        """
        eval_loader = (
            dataloader
            if dataloader is not None
            else (self.test_data if self.test_data is not None else self.data)
        )
        if self.model is None or eval_loader is None or not weights:
            return {"loss": 0.0, "accuracy": 0.0, "correct": 0, "total": 0}

        import copy
        from src.utils.evaluation import evaluate_model
        from src.utils.serialization import load_bytes_into_model

        temp_model = copy.deepcopy(self.model).to(self.device)
        load_bytes_into_model(weights, temp_model)
        return evaluate_model(
            model=temp_model,
            dataloader=eval_loader,
            criterion=self.criterion,
            device=self.device,
        )

    def compute_majority_floor(self) -> float:
        """Computes the majority-class predictor accuracy floor on this client's local test data."""
        from src.utils.evaluation import compute_majority_class_accuracy

        eval_loader = self.test_data if self.test_data is not None else self.data
        return compute_majority_class_accuracy(self.data, eval_loader)

    def on_train_round(self, request: TrainRequest) -> TrainResponse:
        """Handles an incoming gRPC TrainRound request from the server.

        1. Unpacks received global weights into self.model at the start of the round.
        2. Executes local training on self.data for request.epochs.
        3. Evaluates updated model on local test set.
        4. Returns updated weights and metrics in TrainResponse.
        """
        logger.info(
            "Node %s starting round %d (epochs: %d, received weights: %d bytes)",
            self.node_id,
            request.round_id,
            request.epochs,
            len(request.weights),
        )

        # 1. Unpack received global weights into local model unless baseline opts out (e.g. local_only)
        if (
            self.model is not None
            and request.weights
            and not getattr(self.trainer, "ignore_global_weights", False)
        ):
            from src.utils.serialization import load_bytes_into_model

            load_bytes_into_model(request.weights, self.model)
            logger.info(
                "Node %s synchronized local model with round %d global parameters",
                self.node_id,
                request.round_id,
            )

        # 2. Run local gradient descent training if data and model are present
        epochs = max(1, request.epochs)
        metrics: dict[str, float] = {}
        if self.model is not None and self.data is not None:
            optimizer = self._optimizer_fn(self.model.parameters())
            updated_weights, num_samples, metrics = self.trainer.train(
                model=self.model,
                dataloader=self.data,
                epochs=epochs,
                criterion=self.criterion,
                optimizer=optimizer,
                device=self.device,
                global_weights=request.weights,
            )
        elif self.model is not None:
            from src.utils.serialization import model_to_bytes

            updated_weights, num_samples = model_to_bytes(self.model), 0
        else:
            updated_weights, num_samples = request.weights, 0

        logger.info(
            "Node %s completed round %d handling (trained samples: %d)",
            self.node_id,
            request.round_id,
            num_samples,
        )

        # 3. Evaluate local test partition
        eval_metrics = self.evaluate_local()
        test_acc = float(eval_metrics.get("accuracy", 0.0))
        test_loss = float(eval_metrics.get("loss", 0.0))

        loss_val = metrics.get("loss", 0.0)
        msg = f"loss={loss_val:.6f};epochs={epochs};samples={num_samples};test_acc={test_acc:.4f};test_loss={test_loss:.6f}"

        # 4. Return updated weights directly over gRPC
        return TrainResponse(
            node_id=str(self.node_id),
            num_samples=num_samples,
            weights=updated_weights,
            success=True,
            message=msg,
        )


if __name__ == "__main__":
    from src.client.config import create_client_node

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [CLIENT] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if len(sys.argv) > 1 and sys.argv[1].endswith((".yaml", ".yml")):
        config_path = sys.argv[1]
        print(f"\n>>> Starting Node from config: '{config_path}'...\n")
        node = create_client_node(config_path, load_dataset=True)
        node_id = node.node_id
    else:
        node_id = sys.argv[1] if len(sys.argv) > 1 else "client_1"
        server_address = sys.argv[2] if len(sys.argv) > 2 else "localhost:50051"
        node_port = int(sys.argv[3]) if len(sys.argv) > 3 else 0

        print(f"\n>>> Starting Node '{node_id}' (port: {node_port})...\n")
        transport = FederatedClient(target=server_address)
        node = Node(node_id=node_id, transport=transport, port=node_port)

    # Register with server
    reg_res = node.register()
    print(f"Server registration response: {reg_res.message if reg_res else 'Failed'}")

    # 2. Send sample update
    dummy_weights = b"sample_model_weights_tensor"
    update_res = node.send_update(weights=dummy_weights, num_samples=32)
    print(f"Server response: {update_res.message if update_res else 'Failed'}\n")

    if node.server is not None:
        print(f">>> Node {node.node_id} is listening on {node.address}. Press Ctrl+C to stop.\n")
        try:
            node.server.wait_for_termination()
        except KeyboardInterrupt:
            print("\nStopping node...")
            node.stop(grace=1)

    if "node" in locals() and getattr(node, "transport", None) is not None:
        node.transport.close()
    elif "transport" in locals() and transport is not None:
        transport.close()
    print("Done.")

