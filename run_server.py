"""Standalone central federated server runner.

Starts the central coordinator, waits for the configured number of clients to
register over gRPC, broadcasts models, and orchestrates federated
training rounds with aggregation and publication-grade evaluation.
"""

from __future__ import annotations

import argparse
import logging
import random
import signal
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

try:
    from src.config import UnifiedConfig, load_unified_config
except ImportError:
    UnifiedConfig = None  # type: ignore[assignment,misc]
    load_unified_config = None  # type: ignore[assignment]

try:
    from src.server.dispatch import dispatch_round
except ImportError:
    dispatch_round = None  # type: ignore[assignment]

from src.server.server import FederatedServer
from src.transport.grpc_options import DEFAULT_MAX_MESSAGE_BYTES
from src.transport.ledger import StarCommLedger, compute_sha256
from src.utils.hardware import get_hardware_summary, resolve_device


@dataclass
class ServerSettings:
    """Resolved settings for central federated server coordinator."""

    host: str
    port: int
    num_clients: int
    rounds: int
    epochs: int
    device: str
    seed: int
    baseline: str
    report_dir: str = "reports"
    round_timeout: float = 60.0

    @property
    def clients(self) -> int:
        """Alias for num_clients for backward compatibility."""
        return self.num_clients

    def __getitem__(self, key: str) -> Any:
        if key == "clients":
            return self.num_clients
        return getattr(self, key)


def _get_override(obj: Any, *keys: str) -> Any:
    for k in keys:
        if isinstance(obj, dict) and k in obj and obj[k] is not None:
            return obj[k]
        val = getattr(obj, k, None)
        if val is not None:
            return val
    return None


def resolve_server_settings(args: Any, u_cfg: UnifiedConfig) -> ServerSettings:
    """Resolves server configuration settings by combining CLI overrides with UnifiedConfig defaults.

    CLI arguments take precedence only when explicitly provided (non-None).
    """
    host_override = _get_override(args, "host")
    port_override = _get_override(args, "port")
    clients_override = _get_override(args, "clients", "num_clients")
    rounds_override = _get_override(args, "rounds")
    epochs_override = _get_override(args, "epochs")
    seed_override = _get_override(args, "seed")
    device_override = _get_override(args, "device")
    baseline_override = _get_override(args, "baseline")
    report_dir_override = _get_override(args, "report_dir", "reports_dir")

    host = host_override if host_override is not None else getattr(u_cfg, "server_host", "127.0.0.1")
    port = port_override if port_override is not None else getattr(u_cfg, "server_port", 50051)
    num_clients = clients_override if clients_override is not None else getattr(u_cfg, "num_clients", 3)
    rounds = rounds_override if rounds_override is not None else getattr(u_cfg, "rounds", 15)
    epochs = epochs_override if epochs_override is not None else getattr(u_cfg, "epochs", 1)
    report_dir = str(report_dir_override) if report_dir_override is not None else "reports"

    if seed_override is not None:
        seed = seed_override
    else:
        cfg_seed = getattr(u_cfg, "seed", None)
        if cfg_seed is not None:
            seed = cfg_seed
        elif hasattr(u_cfg, "model") and getattr(u_cfg.model, "seed", None) is not None:
            seed = u_cfg.model.seed
        else:
            seed = 42

    if device_override is not None:
        device_candidate = device_override
    else:
        cfg_dev = getattr(u_cfg, "device", None)
        if cfg_dev is not None:
            device_candidate = cfg_dev
        elif hasattr(u_cfg, "experiment") and getattr(u_cfg.experiment, "device", None) is not None:
            device_candidate = u_cfg.experiment.device
        else:
            device_candidate = None
    device = resolve_device(device_candidate)

    if baseline_override is not None:
        baseline = str(baseline_override).lower().strip()
    else:
        raw_b = getattr(u_cfg, "baseline", None) or getattr(u_cfg, "algorithm", "fedavg")
        baseline = str(raw_b).lower().strip()

    timeout_override = _get_override(args, "round_timeout", "timeout")
    round_timeout = float(timeout_override) if timeout_override is not None else 60.0
    if round_timeout <= 0.0:
        raise ValueError(
            f"round_timeout must be strictly positive (> 0), got {round_timeout}"
        )

    return ServerSettings(
        host=str(host),
        port=int(port),
        num_clients=int(num_clients),
        rounds=int(rounds),
        epochs=int(epochs),
        device=str(device),
        seed=int(seed),
        baseline=str(baseline),
        report_dir=str(report_dir),
        round_timeout=float(round_timeout),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Federated Learning Lab - Central Server",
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
        "--host",
        "-H",
        type=str,
        default=None,
        help="Server host address (overrides config)",
    )
    parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=None,
        help="Server port (overrides config)",
    )
    parser.add_argument(
        "--clients",
        "-c",
        type=int,
        default=None,
        help="Number of clients required before starting (overrides config)",
    )
    parser.add_argument(
        "--rounds",
        "-r",
        type=int,
        default=None,
        help="Number of federated training rounds (overrides config)",
    )
    parser.add_argument(
        "--epochs",
        "-e",
        type=int,
        default=None,
        help="Local epochs per round (overrides config)",
    )
    parser.add_argument(
        "--seed",
        "-s",
        type=int,
        default=None,
        help="Global model random seed (overrides config)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run coordinator and evaluation on (e.g. cuda, cpu)",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="Baseline aggregation strategy (default: fedavg)",
    )
    parser.add_argument(
        "--round-timeout",
        type=float,
        default=None,
        help="Per-round client response timeout in seconds (default: 60.0)",
    )
    parser.add_argument(
        "--report-dir",
        type=str,
        default=None,
        help="Directory to save baseline report artifacts (default: reports)",
    )
    parser.add_argument(
        "--no-ml",
        action="store_true",
        help="Run pure communication coordinator with dummy payloads (no ML model/eval)",
    )
    parser.add_argument(
        "--payload-bytes",
        type=int,
        default=64,
        help="Dummy byte payload size per round when --no-ml is enabled",
    )
    parser.add_argument(
        "--max-message-bytes",
        type=int,
        default=DEFAULT_MAX_MESSAGE_BYTES,
        help="Maximum gRPC send/receive message length in bytes",
    )
    parser.add_argument(
        "--register-wait-timeout",
        type=float,
        default=120.0,
        help="Maximum seconds to wait for required clients to register",
    )
    parser.add_argument(
        "--ledger-output",
        type=str,
        default=None,
        help="Optional JSON path to save server-side Star communication ledger",
    )
    parser.add_argument(
        "--allow-client-failures",
        action="store_true",
        help="Continue with surviving clients when a client fails or times out in a round",
    )
    args = parser.parse_args()

    # Load defaults from unified config file if available (skip heavy ML config imports in --no-ml mode)
    cfg_path = Path(args.config)
    if args.no_ml or load_unified_config is None or UnifiedConfig is None:
        u_cfg: Any = SimpleNamespace()
    elif cfg_path.is_file():
        u_cfg = load_unified_config(cfg_path)
    else:
        u_cfg = UnifiedConfig()

    settings = resolve_server_settings(args, u_cfg)

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [SERVER] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("server")

    ledger = StarCommLedger() if args.ledger_output else None
    server_max_workers = max(10, settings.num_clients + 4)

    if args.no_ml:
        global_model = None
        global_test_loader = None
        strategy = None
        server = FederatedServer(
            host=settings.host,
            port=settings.port,
            model=None,
            max_workers=server_max_workers,
            max_message_bytes=args.max_message_bytes,
            ledger=ledger,
        )
    else:
        import torch

        from src.baselines import create_server_strategy
        from src.datasets.transforms import resolve_num_classes
        from src.models.cnn import SimpleCNN
        from src.utils.evaluation import get_global_test_loader
        from src.utils.serialization import model_to_bytes

        server_device = torch.device(settings.device)
        hw_info = get_hardware_summary(settings.device)

        print("\n" + "=" * 65)
        print("       FEDERATED LEARNING LAB - CENTRAL COORDINATOR SERVER")
        print(f"       Baseline: {settings.baseline.upper()} | Hardware: {hw_info}")
        print(
            f"       Host: {settings.host} | Port: {settings.port} | Required Clients: {settings.num_clients} | Rounds: {settings.rounds} | Epochs: {settings.epochs}"
        )
        print(f"       Config: {args.config}")
        print("=" * 65 + "\n")

        dataset_name = u_cfg.dataset.name if hasattr(u_cfg, "dataset") else "cifar10"
        eff_num_classes = resolve_num_classes(
            dataset_name, getattr(getattr(u_cfg, "model", None), "num_classes", None)
        )
        logger.info(
            "Initializing global SimpleCNN model (dataset=%s, num_classes=%d, seed=%d) on %s...",
            dataset_name,
            eff_num_classes,
            settings.seed,
            settings.device,
        )
        global_model = SimpleCNN(num_classes=eff_num_classes, seed=settings.seed).to(server_device)
        initial_weights = model_to_bytes(global_model)
        logger.info("Global model initialized (%d bytes).", len(initial_weights))

        strategy = create_server_strategy(settings.baseline, config=u_cfg)
        logger.info(
            "Configured baseline aggregation strategy: %s (%s)",
            settings.baseline,
            strategy.__class__.__name__,
        )

        server = FederatedServer(
            host=settings.host,
            port=settings.port,
            model=global_model,
            strategy=strategy,
            max_workers=server_max_workers,
            max_message_bytes=args.max_message_bytes,
            ledger=ledger,
        )

        # Pre-load global held-out evaluation test set
        try:
            global_test_loader = get_global_test_loader(
                dataset_name=dataset_name,
                data_dir=u_cfg.dataset.data_dir if hasattr(u_cfg, "dataset") else "./data",
                batch_size=128,
                download=False,
            )
            logger.info(
                "Global benchmark evaluation set loaded (%s test batches).",
                len(global_test_loader),
            )
        except Exception as err:  # noqa: BLE001
            logger.warning(
                "Could not initialize global test dataset: %s. Global evaluation will be skipped.",
                err,
            )
            global_test_loader = None

    server.start()
    logger.info("Central Server is listening on %s:%d", settings.host, server.bound_port)

    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: object) -> None:
        logger.info("Received signal %s; stopping central server cleanly...", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    logger.info("Waiting for %d client(s) to connect and register...", settings.num_clients)
    last_count = 0
    reg_deadline = (
        time.monotonic() + args.register_wait_timeout
        if args.register_wait_timeout > 0
        else None
    )
    exit_code = 0
    while not stop_event.is_set():
        reg_map = server.servicer.get_registered_nodes()
        valid_reg = {nid: addr for nid, addr in reg_map.items() if addr}
        registered = len(valid_reg)
        if registered != last_count:
            nodes_list = sorted(valid_reg.keys())
            logger.info(
                "Registered clients (%d/%d): %s", registered, settings.num_clients, nodes_list
            )
            last_count = registered

        if registered >= settings.num_clients:
            logger.info(
                "All %d clients connected! Starting rounds...",
                settings.num_clients,
            )
            time.sleep(0.2)
            break
        if reg_deadline is not None and time.monotonic() >= reg_deadline:
            logger.error(
                "Timed out after %.1fs waiting for %d clients (registered=%d).",
                args.register_wait_timeout,
                settings.num_clients,
                registered,
            )
            exit_code = 1
            break
        stop_event.wait(timeout=0.2)

    round_summaries: list[dict[str, Any]] = []
    try:
        if exit_code == 0 and not stop_event.is_set() and args.no_ml:
            for r in range(1, settings.rounds + 1):
                if stop_event.is_set():
                    break
                payload = random.Random(settings.seed + r).randbytes(args.payload_bytes)
                expected_sha = compute_sha256(payload)
                start_time = time.monotonic()
                responses = server.trigger_round(
                    round_id=r,
                    weights=payload,
                    epochs=1,
                    timeout=settings.round_timeout,
                    aggregate=False,
                )
                elapsed = time.monotonic() - start_time
                report = server.last_round_report
                failed_clients = dict(report.failed_nodes) if report is not None else {}
                round_summaries.append({
                    "round_id": r,
                    "outcome": report.outcome if report is not None else "unknown",
                    "responded_clients": list(report.responded_nodes) if report is not None else [],
                    "failed_clients": failed_clients,
                })
                ok_resps = [
                    res for res in responses if res.success and res.weights == payload
                ]
                logger.info(
                    "Comm round %d/%d in %.2fs: matched=%d/%d expected_sha=%s | report=%s",
                    r,
                    settings.rounds,
                    elapsed,
                    len(ok_resps),
                    settings.num_clients,
                    expected_sha[:12],
                    report.summary() if report is not None else "none",
                )
                if failed_clients and not args.allow_client_failures:
                    logger.error(
                        "Aborting run in round %d due to client failure(s) (pass --allow-client-failures to continue): failed_clients=%s",
                        r,
                        failed_clients,
                    )
                    exit_code = 1
                    break
                if report is not None and report.outcome == "terminated_no_survivors":
                    logger.error("Terminating server: %s", report.summary())
                    exit_code = 1
                    break
        elif exit_code == 0 and not stop_event.is_set():
            from src.utils.evaluation import (
                aggregate_client_round_metrics,
                compute_fairness_metrics,
                evaluate_model,
            )
            from src.utils.reporting import save_baseline_report

            round_history = []
            for r in range(1, settings.rounds + 1):
                if stop_event.is_set():
                    break
                print("\n" + "-" * 55)
                logger.info(">>> STARTING FEDERATED ROUND %d / %d", r, settings.rounds)
                print("-" * 55)

                payload_desc = (
                    f"{len(server.client_weights)} client models"
                    if server.client_weights
                    else f"global model ({len(server.get_global_weights())} bytes)"
                )
                logger.info(
                    "Dispatching %s to %d clients...",
                    payload_desc,
                    len(server.servicer.get_registered_nodes()),
                )

                start_time = time.time()
                responses = dispatch_round(
                    server,
                    round_id=r,
                    epochs=settings.epochs,
                    timeout=settings.round_timeout,
                )
                elapsed = time.time() - start_time

                successful = [res for res in responses if res.success]
                total_samples = sum(res.num_samples for res in successful)

                agg_metrics = aggregate_client_round_metrics(successful, round_id=r)
                client_metrics = agg_metrics["client_metrics"]
                client_test_accs = agg_metrics["client_accs"]

                for node_id, entry in client_metrics.items():
                    loss_str = f"{entry['loss']:.4f}" if "loss" in entry else "N/A"
                    acc_str = (
                        f"{entry['test_accuracy'] * 100:.2f}%"
                        if "test_accuracy" in entry
                        else "N/A"
                    )
                    logger.info(
                        "  [Update Received] Client '%s' submitted %d samples (loss: %s, test acc: %s)",
                        node_id,
                        entry["samples"],
                        loss_str,
                        acc_str,
                    )

                round_loss = (
                    float(agg_metrics["weighted_loss"])
                    if agg_metrics["weighted_loss"] is not None
                    else 0.0
                )

                global_acc = 0.0
                global_loss = 0.0
                if global_test_loader is not None and server.global_model is not None:
                    global_metrics = evaluate_model(
                        model=server.global_model,
                        dataloader=global_test_loader,
                        criterion=getattr(server, "criterion", None),
                    )
                    global_acc = round(global_metrics.get("accuracy", 0.0), 4)
                    global_loss = round(global_metrics.get("loss", 0.0), 4)

                fairness = compute_fairness_metrics(client_test_accs)
                report = server.last_round_report
                failed_clients = dict(report.failed_nodes) if report is not None else {}

                round_history.append({
                    "round": r,
                    "duration_seconds": round(elapsed, 2),
                    "total_samples": total_samples,
                    "weighted_loss": round(round_loss, 4),
                    "global_test_accuracy": global_acc,
                    "global_test_loss": global_loss,
                    "mean_local_test_accuracy": round(fairness["mean"], 4),
                    "std_local_test_accuracy": round(fairness["std"], 4),
                    "worst_10_local_accuracy": round(fairness["worst_10"], 4),
                    "client_metrics": client_metrics,
                    "failed_clients": failed_clients,
                })
                round_summaries.append({
                    "round_id": r,
                    "outcome": report.outcome if report is not None else "unknown",
                    "responded_clients": list(report.responded_nodes) if report is not None else [],
                    "failed_clients": failed_clients,
                })

                logger.info(
                    "Round %d completed in %.2fs: %d/%d clients | Loss: %.4f | Global Test Acc: %.2f%% | Mean Local Acc: %.2f%% (±%.2f%%, Worst 10%%: %.2f%%).",
                    r,
                    elapsed,
                    len(successful),
                    settings.num_clients,
                    round_loss,
                    global_acc * 100,
                    fairness["mean"] * 100,
                    fairness["std"] * 100,
                    fairness["worst_10"] * 100,
                )
                if failed_clients and not args.allow_client_failures:
                    logger.error(
                        "Aborting run in round %d due to client failure(s) (pass --allow-client-failures to continue): failed_clients=%s",
                        r,
                        failed_clients,
                    )
                    exit_code = 1
                    break
                if report is not None and report.outcome == "terminated_no_survivors":
                    logger.error("Terminating server in round %d: %s", r, report.summary())
                    exit_code = 1
                    break
                logger.info(
                    "%s aggregation complete. Global model updated for round %d.",
                    strategy.__class__.__name__,
                    r,
                )

            if round_history:
                if exit_code == 0:
                    print("\n" + "=" * 65)
                    logger.info(
                        "All %d federated training rounds completed successfully!", settings.rounds
                    )
                    print("=" * 65 + "\n")

                artifacts = save_baseline_report(
                    baseline_name=settings.baseline,
                    round_history=round_history,
                    output_dir=settings.report_dir,
                    configured_device=resolve_device(settings.device),
                )
                logger.info("Baseline report artifacts generated successfully:")
                logger.info("  [Metrics JSON]    %s", artifacts["metrics_json"])
                logger.info("  [Loss Curve]          %s", artifacts["loss_curve"])
                logger.info("  [Accuracy Curves]     %s", artifacts["accuracy_curves"])
                logger.info("  [Client Dispersion]   %s", artifacts["client_dispersion"])
                logger.info("  [Round Duration]      %s", artifacts["round_duration"])

    except KeyboardInterrupt:
        logger.info("Stopping server...")
    finally:
        server.stop(grace=2)
        if ledger is not None and args.ledger_output:
            ledger.save_json(args.ledger_output, rounds=round_summaries)
        logger.info("Server shutdown complete.")
    if exit_code != 0:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
