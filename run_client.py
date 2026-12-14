"""Standalone federated learning client runner.

Connects to the central coordinator server, registers with its assigned client ID,
loads its local dataset partition via fl-data-generator, listens for training requests,
executes local epochs on its private data, and transmits updated weights back over gRPC.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import signal
import sys
import threading
from typing import Any

try:
    import torch
    from torch.utils.data import DataLoader
except ImportError:
    torch = None  # type: ignore[assignment]
    DataLoader = object  # type: ignore[assignment,misc]

try:
    from fl_data_generator import FederatedDataset
except ImportError:
    FederatedDataset = None  # type: ignore[assignment]

from src.client.node import Node
from src.transport.client import FederatedClient
from src.transport.grpc_options import DEFAULT_MAX_MESSAGE_BYTES
from src.transport.ledger import StarCommLedger


def build_client_dataloaders(
    cfg: Any, client_id: int
) -> tuple[Any, Any | None]:
    """Builds training and optional validation DataLoader for a client partition."""
    from src.datasets.transforms import get_default_transform

    transform = get_default_transform(cfg.dataset.name)
    fed_dataset = FederatedDataset(
        dataset=cfg.dataset.name,
        data_dir=cfg.dataset.data_dir,
        num_clients=cfg.dataset.num_clients,
        partition=cfg.dataset.partition,
        alpha=cfg.dataset.alpha,
        seed=cfg.dataset.seed,
        transform=transform,
    )
    dataloader = fed_dataset.get_client_dataloader(
        client_id=client_id, batch_size=cfg.dataset.batch_size, shuffle=True
    )
    test_loader = None
    if cfg.dataset.val_ratio > 0.0 and hasattr(
        fed_dataset, "get_client_dataset"
    ):
        client_ds = fed_dataset.get_client_dataset(client_id)
        if len(client_ds) > 1:
            val_len = max(1, int(len(client_ds) * cfg.dataset.val_ratio))
            train_len = len(client_ds) - val_len
            train_ds, val_ds = torch.utils.data.random_split(
                client_ds,
                [train_len, val_len],
                generator=torch.Generator().manual_seed(
                    cfg.dataset.seed or 42
                ),
            )
            train_gen = torch.Generator().manual_seed(
                int(cfg.dataset.seed or 42) + int(client_id)
            )
            dataloader = DataLoader(
                train_ds,
                batch_size=cfg.dataset.batch_size,
                shuffle=True,
                generator=train_gen,
            )
            test_loader = DataLoader(
                val_ds, batch_size=cfg.dataset.batch_size, shuffle=False
            )
    return dataloader, test_loader


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Federated Learning Lab - Client Node",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        "-C",
        type=str,
        default="configs/config.yaml",
        help="Path to unified YAML configuration",
    )
    parser.add_argument(
        "--id",
        "-i",
        type=int,
        default=0,
        help="Client partition index (0, 1, 2, ...)",
    )
    parser.add_argument(
        "--clients",
        "-c",
        type=int,
        default=None,
        help="Total participating clients (overrides config)",
    )
    parser.add_argument(
        "--server",
        "-s",
        type=str,
        default=None,
        help="Central coordinator server address (overrides config)",
    )
    parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=None,
        help="Local listening port (0 for ephemeral)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Local bind host (e.g. 0.0.0.0 inside containers)",
    )
    parser.add_argument(
        "--advertise-host",
        type=str,
        default=None,
        help="Reachable hostname/IP advertised to the server (e.g. Docker service name)",
    )
    parser.add_argument(
        "--dataset",
        "-d",
        type=str,
        default=None,
        help="Dataset name: cifar10, cifar100, mnist, fashion_mnist",
    )
    parser.add_argument(
        "--partition",
        type=str,
        default=None,
        help="Partition type: dirichlet, iid, pathological, quantity",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Dirichlet alpha parameter for label skew",
    )
    parser.add_argument(
        "--batch-size",
        "-b",
        type=int,
        default=None,
        help="Local training batch size",
    )
    parser.add_argument(
        "--lr", type=float, default=None, help="Local learning rate"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device for local training (cuda, cpu)",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="Baseline local training algorithm (default: fedavg)",
    )
    parser.add_argument(
        "--no-ml",
        action="store_true",
        help="Run pure communication node without loading ML models or datasets",
    )
    parser.add_argument(
        "--register-timeout",
        type=float,
        default=30.0,
        help="Seconds to retry server registration before failing (0 for single attempt)",
    )
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=0.0,
        help="Exit cleanly after N idle seconds with no active RPCs (0 disables)",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=5,
        help="gRPC worker threads for incoming TrainRound requests",
    )
    parser.add_argument(
        "--max-message-bytes",
        type=int,
        default=DEFAULT_MAX_MESSAGE_BYTES,
        help="Maximum gRPC send/receive message length in bytes",
    )
    parser.add_argument(
        "--ledger-output",
        type=str,
        default=None,
        help="Optional JSON path to save client-side Star communication ledger",
    )
    args = parser.parse_args()

    node_id = f"client_{args.id}"

    logging.basicConfig(
        level=logging.INFO,
        format=f"[%(asctime)s] [{node_id.upper()}] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger(node_id)

    if args.no_ml:
        server_address = args.server or "127.0.0.1:50051"
        client_host = args.host if args.host is not None else "127.0.0.1"
        advertise_host = args.advertise_host
        client_port = args.port if args.port is not None else 0
        learning_rate = args.lr if args.lr is not None else 0.01
        device = args.device if args.device is not None else "cpu"
        dataloader = None
        test_loader = None
        model = None
        criterion = None
        optimizer_fn = None
        trainer = None
    else:
        from src.client.config import (
            ClientConfig,
            create_criterion,
            create_model,
            create_optimizer_factory,
            create_trainer_from_config,
            load_client_config,
        )
        from src.datasets.transforms import resolve_num_classes
        from src.utils.hardware import get_hardware_summary, resolve_device

        if Path(args.config).is_file():
            cfg = load_client_config(
                args.config,
                node_id=node_id,
                client_id=args.id,
                num_clients=args.clients,
            )
        else:
            cfg = ClientConfig(node_id=node_id)
            if args.clients is not None:
                cfg.dataset.num_clients = args.clients

        if args.server:
            cfg.server_address = args.server
        if args.host is not None:
            cfg.client_host = args.host
        if args.advertise_host is not None:
            cfg.advertise_host = args.advertise_host
        if args.port is not None:
            cfg.client_port = args.port
        if args.dataset:
            cfg.dataset.name = args.dataset
            cfg.model.num_classes = resolve_num_classes(args.dataset)
        if args.partition:
            cfg.dataset.partition = args.partition
        if args.alpha is not None:
            cfg.dataset.alpha = args.alpha
        if args.batch_size is not None:
            cfg.dataset.batch_size = args.batch_size
        if args.lr is not None:
            cfg.training.learning_rate = args.lr
        if args.device is not None:
            cfg.training.device = args.device
        if args.baseline:
            cfg.algorithm = args.baseline.lower().strip()

        cfg.training.device = resolve_device(cfg.training.device)
        hw_info = get_hardware_summary(cfg.training.device)

        print("\n" + "=" * 65)
        print(f"       FEDERATED LEARNING LAB - CLIENT NODE: {node_id}")
        print(f"       Baseline: {cfg.algorithm.upper()} | Hardware: {hw_info}")
        print(
            f"       Partition: {cfg.dataset.name} ({cfg.dataset.partition}, alpha={cfg.dataset.alpha}) | Client {args.id + 1}/{cfg.dataset.num_clients}"
        )
        print(f"       Server Address: {cfg.server_address}")
        print("=" * 65 + "\n")

        logger.info(
            "Partitioning %s across %d clients with %s (alpha=%.2f) via fl-data-generator...",
            cfg.dataset.name,
            cfg.dataset.num_clients,
            cfg.dataset.partition,
            cfg.dataset.alpha,
        )
        dataloader, test_loader = build_client_dataloaders(cfg, args.id)
        model = create_model(cfg.model)
        criterion = create_criterion(cfg.training.loss)
        optimizer_fn = create_optimizer_factory(
            cfg.training.optimizer, lr=cfg.training.learning_rate
        )
        trainer = create_trainer_from_config(cfg)
        logger.info(
            "Configured baseline client trainer: %s (%s)",
            cfg.algorithm,
            type(trainer).__name__,
        )

        server_address = cfg.server_address
        client_host = cfg.client_host
        advertise_host = cfg.advertise_host
        client_port = cfg.client_port
        learning_rate = cfg.training.learning_rate
        device = cfg.training.device

    ledger = StarCommLedger() if args.ledger_output else None
    logger.info("Connecting to central coordinator at %s...", server_address)
    transport = FederatedClient(
        target=server_address,
        max_message_bytes=args.max_message_bytes,
        ledger=ledger,
    )

    node = Node(
        node_id=node_id,
        model=model,
        data=dataloader,
        test_data=test_loader,
        criterion=criterion,
        optimizer_fn=optimizer_fn,
        transport=transport,
        host=client_host,
        port=client_port,
        advertise_host=advertise_host,
        trainer=trainer,
        device=device,
        lr=learning_rate,
        max_workers=args.max_workers,
        max_message_bytes=args.max_message_bytes,
        ledger=ledger,
    )
    logger.info("Listening for server RPCs on %s", node.address)

    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: object) -> None:
        logger.info("Received signal %s; initiating clean shutdown...", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    try:
        try:
            reg_response = node.register(
                retry_timeout=args.register_timeout,
                retry_interval=0.5,
            )
        except TimeoutError as err:
            logger.error("%s", err)
            sys.exit(1)

        if not reg_response or not reg_response.success:
            logger.error("Failed to register with server: %s", reg_response)
            sys.exit(1)
        logger.info(
            "Registration confirmed by server: '%s'", reg_response.message
        )
        logger.info(
            "Ready and waiting for server to trigger federated training rounds..."
        )

        if node.server is not None:
            reason = node.wait_for_stop(
                stop_event=stop_event,
                idle_timeout=args.idle_timeout,
            )
            logger.info("Client %s wait loop exited (%s).", node_id, reason)
    finally:
        node.stop(grace=2)
        transport.close()
        if ledger is not None and args.ledger_output:
            ledger.save_json(args.ledger_output)
        logger.info("Client node shutdown complete.")


if __name__ == "__main__":
    main()
