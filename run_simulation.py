#!/usr/bin/env python3
"""Federated Learning Lab: Unified Multi-Client Simulation Orchestrator.

Consolidates all baseline execution logic (FedAvg, FedProx, Ditto, Per-FedAvg, pFedGraph, DFedPGP)
into a single modular orchestrator. Spawns the central coordinator server and N client nodes,
coordinates synchronous rounds via gRPC, evaluates global and personalized models, and logs telemetry.
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from fl_data_generator import FederatedDataset

from src.baselines import create_server_strategy
from src.client import create_client_node
from src.datasets.transforms import get_default_transform, resolve_num_classes
from src.models.cnn import SimpleCNN
from src.server.dispatch import dispatch_round
from src.server.server import FederatedServer
from src.utils.config import load_unified_config
from src.utils.evaluation import (
    aggregate_client_round_metrics,
    evaluate_model,
    get_global_test_loader,
)
from src.utils.hardware import resolve_device
from src.utils.reporting import resolve_run_reports_dir, save_config_snapshot
from src.utils.serialization import model_to_bytes

logger = logging.getLogger("simulation")


def run_federated_simulation(
    num_clients: int | None = None,
    rounds: int | None = None,
    epochs: int | None = None,
    algorithm: str | None = None,
    config_path: str = "configs/config.yaml",
    reports_dir: str | Path = "reports",
    server_port: int = 0,
    synthetic: bool = False,
    device: str | None = None,
    seed: int | None = None,
    partition_seed: int | None = None,
    dataset: str | None = None,
    # FedProx
    mu: float | None = None,
    # Ditto
    lambda_penalty: float | None = None,
    personalized_epochs: int | None = None,
    # Per-FedAvg
    alpha_lr: float | None = None,
    beta_lr: float | None = None,
    outer_momentum: float | None = None,
    # pFedGraph
    graph_alpha: float | None = None,
    graph_lam: float | None = None,
    # DFedPGP
    out_degree: int | None = None,
    time_varying: bool | None = None,
    lr_backbone: float | None = None,
    lr_head: float | None = None,
    head_epochs: int | None = None,
    backbone_epochs: int | None = None,
    # DFPL
    lambda_proto: float | None = None,
    loss_type: str | None = None,
    report_seed: int | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Runs a complete federated training simulation across any supported baseline.

    Args:
        num_clients: Total number of participating clients.
        rounds: Number of federated training rounds.
        epochs: Local training epochs per client per round.
        algorithm: Selected algorithm ('fedavg', 'fedprox', 'ditto', 'perfedavg', 'pfedgraph', 'dfedpgp', 'dfpl').
        config_path: Path to unified YAML configuration file.
        reports_dir: Directory where baseline report artifacts will be saved.
        server_port: Port for coordinator gRPC server (0 for ephemeral OS port).
        synthetic: If True, uses fast synthetic tensors instead of real dataset.
        device: Target compute device ('cuda' or 'cpu').
        mu: FedProx proximal regularization parameter.
        lambda_penalty: Ditto personalized model proximal penalty.
        personalized_epochs: Ditto personalized model local epochs.
        alpha_lr: Per-FedAvg inner-loop adaptation learning rate.
        beta_lr: Per-FedAvg outer-loop meta-update learning rate.
        graph_alpha: pFedGraph graph learning rate / step size.
        graph_lam: pFedGraph graph sparsity / regularization parameter.
        out_degree: DFedPGP peer out-degree per round.
        time_varying: DFedPGP whether directed topology varies per round.
        lr_backbone: DFedPGP shared_backbone learning rate override.
        lr_head: DFedPGP personal_head learning rate override.
        head_epochs: DFedPGP personal_head local epochs override.
        backbone_epochs: DFedPGP shared_backbone local epochs override.
        lambda_proto: DFPL prototype alignment loss weight override.
        loss_type: DFPL prototype alignment loss type ('mse' or 'cosine').

    Returns:
        Dictionary summarizing simulation results, metrics, and round history.
    """
    u_cfg = load_unified_config(config_path)
    eff_clients = num_clients if num_clients is not None else u_cfg.num_clients
    eff_rounds = rounds if rounds is not None else u_cfg.rounds
    eff_epochs = epochs if epochs is not None else u_cfg.epochs
    eff_algo = (algorithm or u_cfg.algorithm or u_cfg.baseline or "fedavg").lower().strip()
    device_name = resolve_device(device if device is not None else u_cfg.device)
    target_device = torch.device(device_name)
    eff_seed = seed if seed is not None else (u_cfg.seed or 42)
    eff_partition_seed = partition_seed if partition_seed is not None else (u_cfg.seed or 42)
    eff_dataset = (dataset if dataset is not None else u_cfg.dataset.name).lower().strip()
    eff_num_classes = resolve_num_classes(
        eff_dataset, getattr(u_cfg.model, "num_classes", None)
    )
    run_dir = resolve_run_reports_dir(reports_dir)
    save_config_snapshot(
        run_dir,
        config_path=config_path,
        overrides={
            "algorithm": eff_algo,
            "num_clients": eff_clients,
            "rounds": eff_rounds,
            "epochs": eff_epochs,
            "device": device_name,
            "seed": eff_seed,
            "dataset_name": eff_dataset,
            "num_classes": eff_num_classes,
        },
    )

    algo_dir = run_dir / eff_algo
    algo_dir.mkdir(parents=True, exist_ok=True)
    log_filename = (
        f"{eff_algo}_seed{report_seed}_run.log"
        if report_seed is not None
        else f"{eff_algo}_run.log"
    )
    run_log_handler = logging.FileHandler(algo_dir / log_filename, encoding="utf-8")
    run_log_handler.setFormatter(
        logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    )
    root_logger = logging.getLogger()
    root_logger.addHandler(run_log_handler)

    logger.info("=" * 70)
    logger.info(
        "Starting %s Simulation (clients=%d, rounds=%d, epochs=%d, device=%s, seed=%d)",
        eff_algo.upper(),
        eff_clients,
        eff_rounds,
        eff_epochs,
        device_name,
        eff_seed,
    )
    logger.info("=" * 70)

    # 1. Instantiate Strategy
    strategy = create_server_strategy(
        eff_algo,
        config=u_cfg,
        seed=eff_seed,
        graph_alpha=graph_alpha,
        graph_lam=graph_lam,
        out_degree=out_degree,
        time_varying=time_varying,
    )

    # 2. Setup Central Coordinator Server
    global_model = SimpleCNN(num_classes=eff_num_classes, seed=eff_seed).to(target_device)
    initial_weights = model_to_bytes(global_model)

    server = FederatedServer(
        host="127.0.0.1", port=server_port, model=global_model, strategy=strategy
    )
    server.start()
    server_addr = f"127.0.0.1:{server.bound_port}"
    logger.info("FederatedServer started at %s with strategy %s", server_addr, strategy.__class__.__name__)

    # 3. Base Client Configuration with Overrides
    base_cfg = u_cfg.to_client_config(client_id=0)
    base_cfg.server_address = server_addr
    base_cfg.dataset.name = eff_dataset
    base_cfg.dataset.num_clients = eff_clients
    base_cfg.dataset.seed = eff_partition_seed
    base_cfg.dataset.shuffle_seed = eff_seed
    base_cfg.model.seed = eff_seed
    base_cfg.model.num_classes = eff_num_classes
    base_cfg.algorithm = eff_algo
    base_cfg.training.device = device_name

    # Apply algorithm-specific hyperparameter overrides
    if eff_algo in ("fedprox", "prox"):
        eff_mu = mu if mu is not None else getattr(u_cfg.baselines.fedprox, "mu", 0.01)
        base_cfg.fedprox.mu = float(eff_mu)
    elif eff_algo in ("ditto",):
        eff_lambda = lambda_penalty if lambda_penalty is not None else getattr(u_cfg.baselines.ditto, "lambda_penalty", 0.1)
        eff_pe = personalized_epochs if personalized_epochs is not None else getattr(u_cfg.baselines.ditto, "personalized_epochs", 1)
        base_cfg.ditto.lambda_penalty = float(eff_lambda)
        base_cfg.ditto.personalized_epochs = int(eff_pe)
    elif eff_algo in ("perfedavg", "per_fedavg", "fomaml"):
        eff_alpha_lr = alpha_lr if alpha_lr is not None else getattr(u_cfg.baselines.perfedavg, "alpha_lr", 0.01)
        eff_beta_lr = beta_lr if beta_lr is not None else getattr(u_cfg.baselines.perfedavg, "beta_lr", 0.005)
        eff_outer_mom = (
            outer_momentum
            if outer_momentum is not None
            else getattr(u_cfg.baselines.perfedavg, "outer_momentum", 0.0)
        )
        base_cfg.perfedavg.alpha_lr = float(eff_alpha_lr)
        base_cfg.perfedavg.beta_lr = float(eff_beta_lr)
        base_cfg.perfedavg.outer_momentum = float(eff_outer_mom)
    elif eff_algo in ("pfedgraph", "graph"):
        eff_graph_alpha = graph_alpha if graph_alpha is not None else getattr(u_cfg.baselines.pfedgraph, "alpha", 0.1)
        eff_graph_lam = graph_lam if graph_lam is not None else getattr(u_cfg.baselines.pfedgraph, "lam", 0.01)
        base_cfg.pfedgraph.alpha = float(eff_graph_alpha)
        base_cfg.pfedgraph.lam = float(eff_graph_lam)
    elif eff_algo in ("dfedpgp",):
        if lr_backbone is not None:
            base_cfg.dfedpgp.lr_backbone = float(lr_backbone)
        if lr_head is not None:
            base_cfg.dfedpgp.lr_head = float(lr_head)
        if head_epochs is not None:
            base_cfg.dfedpgp.head_epochs = int(head_epochs)
        if backbone_epochs is not None:
            base_cfg.dfedpgp.backbone_epochs = int(backbone_epochs)
    elif eff_algo in ("dfpl",):
        if lambda_proto is not None:
            base_cfg.dfpl.lambda_proto = float(lambda_proto)
        if loss_type is not None:
            base_cfg.dfpl.loss_type = str(loss_type)

    # 4. Data Preparation
    fed_dataset = None
    synthetic_loaders = []
    if synthetic:
        logger.info(
            "Using synthetic data partition (%d classes) for %d clients...",
            eff_num_classes,
            eff_clients,
        )
        synth_gen = torch.Generator().manual_seed(eff_partition_seed)
        for idx in range(eff_clients):
            inputs = torch.randn(32, 3, 32, 32, generator=synth_gen)
            targets = torch.randint(0, eff_num_classes, (32,), generator=synth_gen)
            loader_gen = torch.Generator().manual_seed(eff_seed + idx)
            synthetic_loaders.append(
                DataLoader(
                    TensorDataset(inputs, targets),
                    batch_size=base_cfg.dataset.batch_size,
                    shuffle=True,
                    generator=loader_gen,
                )
            )
        global_test_loader = None
    else:
        logger.info(
            "Loading '%s' partition (%s, alpha=%.2f) across %d clients via fl-data-generator...",
            base_cfg.dataset.name,
            base_cfg.dataset.partition,
            base_cfg.dataset.alpha,
            eff_clients,
        )
        transform = get_default_transform(base_cfg.dataset.name)
        fed_dataset = FederatedDataset(
            dataset=base_cfg.dataset.name,
            data_dir=base_cfg.dataset.data_dir,
            num_clients=eff_clients,
            partition=base_cfg.dataset.partition,
            alpha=base_cfg.dataset.alpha,
            seed=base_cfg.dataset.seed,
            transform=transform,
        )
        global_test_loader = get_global_test_loader(
            dataset_name=base_cfg.dataset.name,
            data_dir=base_cfg.dataset.data_dir,
            batch_size=128,
            download=False,
        )

    # 5. Initialize and Register Client Nodes
    nodes = []
    try:
        for i in range(eff_clients):
            node_id = f"client_{i}"
            if synthetic:
                node = create_client_node(
                    base_cfg,
                    load_dataset=False,
                    client_id=i,
                    num_clients=eff_clients,
                    node_id=node_id,
                )
                node.data = synthetic_loaders[i]
                node.test_data = synthetic_loaders[i]
            else:
                node = create_client_node(
                    base_cfg,
                    load_dataset=True,
                    client_id=i,
                    num_clients=eff_clients,
                    node_id=node_id,
                    fed_dataset=fed_dataset,
                )
            reg = node.register()
            if not reg or not reg.success:
                raise RuntimeError(f"Client {node_id} registration failed: {reg}")
            nodes.append(node)

        logger.info("All %d client nodes successfully registered.", len(nodes))
        client_majority_floors = [node.compute_majority_floor() for node in nodes]
        majority_class_acc = (
            float(np.mean(client_majority_floors)) if client_majority_floors else 0.0
        )
        logger.info(
            "Majority-Class Predictor local floor: %.2f%% (clients: %s)",
            majority_class_acc * 100,
            [round(m * 100, 2) for m in client_majority_floors],
        )

        # 6. Execute Federated Rounds
        local_acc_type = (
            "personalized_pre_agg"
            if eff_algo in ("ditto", "perfedavg", "pfedgraph", "dfedpgp", "dfpl", "local_only")
            else "local_pre_agg"
        )
        round_history = []
        for r in range(1, eff_rounds + 1):
            t_start = time.time()
            responses = dispatch_round(server, round_id=r, epochs=eff_epochs)
            elapsed = time.time() - t_start

            successful = [res for res in responses if res.success]
            total_samples = sum(res.num_samples for res in successful)

            agg_metrics = aggregate_client_round_metrics(successful, round_id=r)
            client_accs = agg_metrics["client_accs"]

            avg_client_loss = (
                float(agg_metrics["mean_loss"])
                if agg_metrics["mean_loss"] is not None
                else 0.0
            )
            mean_local_acc = (
                float(agg_metrics["mean_local_acc"])
                if agg_metrics["mean_local_acc"] is not None
                else 0.0
            )

            global_acc: float | None = None
            mean_global_on_local_acc: float | None = None
            if eff_algo != "local_only":
                global_acc = 0.0
                if global_test_loader is not None and server.global_model is not None:
                    eval_metrics = evaluate_model(
                        model=server.global_model,
                        dataloader=global_test_loader,
                        device=target_device,
                    )
                    global_acc = float(eval_metrics.get("accuracy", 0.0))

                global_on_local_accs: list[float] = []
                agg_global_bytes = server.get_global_weights()
                if agg_global_bytes:
                    for node in nodes:
                        gol_metrics = node.evaluate_weights_on_local(agg_global_bytes)
                        if gol_metrics.get("total", 0) > 0:
                            global_on_local_accs.append(float(gol_metrics["accuracy"]))
                mean_global_on_local_acc = (
                    float(sum(global_on_local_accs) / len(global_on_local_accs))
                    if global_on_local_accs
                    else 0.0
                )

            acc_label = (
                "Personalized Local Acc (pre-agg)"
                if local_acc_type == "personalized_pre_agg"
                else "Local Acc (pre-agg)"
            )
            global_str = f"{global_acc * 100:.2f}%" if global_acc is not None else "N/A"
            gol_str = (
                f"{mean_global_on_local_acc * 100:.2f}%"
                if mean_global_on_local_acc is not None
                else "N/A"
            )
            logger.info(
                "Round %d/%d completed in %.2fs: Global Acc: %s | Global-on-Local: %s | Mean %s: %.2f%% | Majority Floor: %.2f%% | Client Accs: %s",
                r,
                eff_rounds,
                elapsed,
                global_str,
                gol_str,
                acc_label,
                mean_local_acc * 100,
                majority_class_acc * 100,
                [round(a * 100, 2) for a in client_accs],
            )

            round_record: dict[str, Any] = {
                "round_id": r,
                "elapsed_sec": round(elapsed, 2),
                "num_responses": len(successful),
                "total_samples": total_samples,
                "avg_client_loss": round(avg_client_loss, 4),
                "round_loss": round(avg_client_loss, 4),
                "global_accuracy": round(global_acc * 100, 2) if global_acc is not None else None,
                "global_acc": round(global_acc * 100, 2) if global_acc is not None else None,
                "global_on_local_accuracy": (
                    round(mean_global_on_local_acc * 100, 2)
                    if mean_global_on_local_acc is not None
                    else None
                ),
                "mean_local_accuracy": round(mean_local_acc * 100, 2),
                "mean_local_acc": round(mean_local_acc * 100, 2),
                "local_test_accuracy": round(mean_local_acc * 100, 2),
                "local_accuracy_type": local_acc_type,
                "majority_class_accuracy": round(majority_class_acc * 100, 2),
                "client_accuracies": [round(a * 100, 2) for a in client_accs],
                "client_metrics": {
                    nid: {"test_accuracy": entry["test_accuracy"]}
                    for nid, entry in sorted(agg_metrics["client_metrics"].items())
                    if "test_accuracy" in entry
                },
            }

            # If pFedGraph, record adjacency matrix
            if eff_algo == "pfedgraph" and hasattr(strategy, "adjacency_matrix") and strategy.adjacency_matrix is not None:
                round_record["adjacency_matrix"] = strategy.adjacency_matrix.cpu().numpy().tolist()

            round_history.append(round_record)

        final_weights = server.get_global_weights()
        logger.info("%s federated simulation completed successfully across %d rounds.", eff_algo.upper(), eff_rounds)

        # Build standardized reporting history and save baseline artifacts
        reporting_history = []
        for r_rec in round_history:
            c_accs = [a / 100.0 for a in r_rec.get("client_accuracies", [])]
            local_val = r_rec.get("local_test_accuracy", r_rec.get("mean_local_accuracy", 0.0)) / 100.0
            raw_global = r_rec.get("global_accuracy")
            raw_gol = r_rec.get("global_on_local_accuracy")
            rep_item = {
                "round": r_rec.get("round_id", 1),
                "duration_seconds": r_rec.get("elapsed_sec", 0.0),
                "total_samples": r_rec.get("total_samples", 0),
                "weighted_loss": r_rec.get("avg_client_loss", 0.0),
                "global_test_accuracy": (raw_global / 100.0) if raw_global is not None else None,
                "global_on_local_accuracy": (raw_gol / 100.0) if raw_gol is not None else None,
                "local_test_accuracy": local_val,
                "mean_local_test_accuracy": local_val,
                "local_accuracy_type": r_rec.get("local_accuracy_type", local_acc_type),
                "majority_class_accuracy": r_rec.get("majority_class_accuracy", 0.0) / 100.0,
                "std_local_test_accuracy": float(np.std(c_accs)) if c_accs else 0.0,
                "worst_10_local_accuracy": float(np.percentile(c_accs, 10)) if c_accs else local_val,
                "client_metrics": r_rec.get("client_metrics")
                or {
                    f"client_{idx}": {"test_accuracy": ca}
                    for idx, ca in enumerate(c_accs)
                },
            }
            if "adjacency_matrix" in r_rec:
                rep_item["adjacency_matrix"] = r_rec["adjacency_matrix"]
            reporting_history.append(rep_item)

        try:
            from src.utils.reporting import save_baseline_report
            artifacts = save_baseline_report(
                baseline_name=eff_algo,
                round_history=reporting_history,
                output_dir=str(run_dir),
                configured_device=device_name,
                seed=report_seed,
            )
        except Exception as rep_err:
            logger.warning("Could not save baseline report: %s", rep_err)
            artifacts = {}

        result: dict[str, Any] = {
            "algorithm": eff_algo,
            "num_clients": eff_clients,
            "rounds_completed": eff_rounds,
            "reports_dir": str(run_dir),
            "round_history": round_history,
            "initial_model_weights": initial_weights,
            "final_model_weights": final_weights,
            "artifacts": artifacts,
        }

        if eff_algo == "pfedgraph" and hasattr(strategy, "adjacency_matrix") and strategy.adjacency_matrix is not None:
            w_np = strategy.adjacency_matrix.cpu().numpy()
            result["final_adjacency_matrix"] = w_np.tolist()
            print("\n" + "=" * 50)
            print("FINAL LEARNED GRAPH ADJACENCY MATRIX W (pFedGraph):")
            print("=" * 50)
            print(np.round(w_np, 4))
            print("=" * 50 + "\n")

        return result

    finally:
        root_logger.removeHandler(run_log_handler)
        run_log_handler.close()
        for node in nodes:
            try:
                node.stop(grace=0)
                if node.transport is not None:
                    node.transport.close()
            except Exception:
                pass
        server.stop(grace=0)


# Backward-compatible convenience aliases
run_simulation = run_federated_simulation
run_fedprox_simulation = lambda **kw: run_federated_simulation(algorithm="fedprox", **kw)
run_ditto_simulation = lambda **kw: run_federated_simulation(algorithm="ditto", **kw)
run_perfedavg_simulation = lambda **kw: run_federated_simulation(algorithm="perfedavg", **kw)
run_pfedgraph_simulation = lambda **kw: run_federated_simulation(algorithm="pfedgraph", **kw)
run_dfedpgp_simulation = lambda **kw: run_federated_simulation(algorithm="dfedpgp", **kw)
run_dfpl_simulation = lambda **kw: run_federated_simulation(algorithm="dfpl", **kw)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Federated Learning Lab - Unified Simulation Orchestrator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Core experiment parameters
    parser.add_argument(
        "--algorithm",
        "-a",
        type=str,
        default=None,
        choices=["fedavg", "fedprox", "ditto", "perfedavg", "pfedgraph", "dfedpgp", "dfpl", "local_only"],
        help="Federated optimization algorithm baseline",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Training/initialization random seed override",
    )
    parser.add_argument(
        "--clients",
        "-c",
        type=int,
        default=None,
        help="Number of client nodes in the simulation",
    )
    parser.add_argument(
        "--rounds",
        "-r",
        type=int,
        default=None,
        help="Number of federated aggregation rounds",
    )
    parser.add_argument(
        "--epochs",
        "-e",
        type=int,
        default=None,
        help="Number of local client training epochs per round",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to unified YAML configuration file",
    )
    parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=0,
        help="Coordinator gRPC server port (0 for ephemeral OS-assigned port)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device ('cuda' or 'cpu')",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run using fast synthetic tensors (bypasses data downloading)",
    )
    parser.add_argument(
        "--dataset",
        "-d",
        type=str,
        default=None,
        help="Dataset name override ('cifar10', 'cifar100', 'mnist', 'fashionmnist')",
    )
    parser.add_argument(
        "--reports-dir",
        type=str,
        default="reports",
        help="Directory to save baseline reports and plots (default: reports)",
    )

    # Algorithm-specific hyperparameters
    parser.add_argument(
        "--mu",
        type=float,
        default=None,
        help="[FedProx] Proximal regularization penalty parameter mu (default: 0.01)",
    )
    parser.add_argument(
        "--lambda-penalty",
        "-l",
        dest="lambda_penalty",
        type=float,
        default=None,
        help="[Ditto] Personalized model proximal penalty parameter lambda (default: 0.1)",
    )
    parser.add_argument(
        "--pers-epochs",
        dest="personalized_epochs",
        type=int,
        default=None,
        help="[Ditto] Personalized model local training epochs (default: 1)",
    )
    parser.add_argument(
        "--alpha-lr",
        dest="alpha_lr",
        type=float,
        default=None,
        help="[Per-FedAvg] Inner-loop adaptation learning rate alpha (default: 0.01)",
    )
    parser.add_argument(
        "--beta-lr",
        dest="beta_lr",
        type=float,
        default=None,
        help="[Per-FedAvg] Outer-loop meta-update learning rate beta (default: 0.005)",
    )
    parser.add_argument(
        "--outer-momentum",
        dest="outer_momentum",
        type=float,
        default=None,
        help="[Per-FedAvg] Outer-loop SGD momentum factor (default: 0.0)",
    )
    parser.add_argument(
        "--graph-alpha",
        dest="graph_alpha",
        type=float,
        default=None,
        help="[pFedGraph] Graph learning rate / step size alpha (default: 0.1)",
    )
    parser.add_argument(
        "--graph-lam",
        dest="graph_lam",
        type=float,
        default=None,
        help="[pFedGraph] Graph sparsity / regularization parameter lambda (default: 0.01)",
    )
    parser.add_argument(
        "--out-degree",
        dest="out_degree",
        type=int,
        default=None,
        help="[DFedPGP] Directed peer out-degree per round (default: 1)",
    )
    parser.add_argument(
        "--time-varying",
        dest="time_varying",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="[DFedPGP] Whether directed mixing topology varies across rounds",
    )
    parser.add_argument(
        "--lr-backbone",
        dest="lr_backbone",
        type=float,
        default=None,
        help="[DFedPGP] Learning rate override for shared_backbone updates",
    )
    parser.add_argument(
        "--lr-head",
        dest="lr_head",
        type=float,
        default=None,
        help="[DFedPGP] Learning rate override for personal_head updates",
    )
    parser.add_argument(
        "--head-epochs",
        dest="head_epochs",
        type=int,
        default=None,
        help="[DFedPGP] Local epochs override for personal_head updates",
    )
    parser.add_argument(
        "--backbone-epochs",
        dest="backbone_epochs",
        type=int,
        default=None,
        help="[DFedPGP] Local epochs override for shared_backbone updates",
    )
    parser.add_argument(
        "--lambda-proto",
        dest="lambda_proto",
        type=float,
        default=None,
        help="[DFPL] Prototype alignment loss regularization weight (default: 0.1)",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    run_federated_simulation(
        num_clients=args.clients,
        rounds=args.rounds,
        epochs=args.epochs,
        algorithm=args.algorithm,
        config_path=args.config,
        reports_dir=args.reports_dir,
        server_port=args.port,
        synthetic=args.synthetic,
        device=args.device,
        seed=args.seed,
        dataset=args.dataset,
        mu=args.mu,
        lambda_penalty=args.lambda_penalty,
        personalized_epochs=args.personalized_epochs,
        alpha_lr=args.alpha_lr,
        beta_lr=args.beta_lr,
        outer_momentum=args.outer_momentum,
        graph_alpha=args.graph_alpha,
        graph_lam=args.graph_lam,
        out_degree=args.out_degree,
        time_varying=args.time_varying,
        lr_backbone=args.lr_backbone,
        lr_head=args.lr_head,
        head_epochs=args.head_epochs,
        backbone_epochs=args.backbone_epochs,
        lambda_proto=args.lambda_proto,
    )


if __name__ == "__main__":
    main()
