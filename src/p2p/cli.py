"""CLI entrypoints for P2P nodes, control harness, matrix generation, and docker-compose."""

import argparse
import json
import logging
from pathlib import Path
import signal
import sys

from src.p2p.compose import write_compose_file
from src.p2p.harness import RoundHarness, run_harness_session
from src.p2p.ledger import MessageLedger
from src.p2p.matrix import (
    TopologyMatrix,
    generate_fully_connected_matrix,
    generate_random_fixed_matrix,
    generate_ring_matrix,
    load_matrix,
    save_matrix,
    validate_learning_topology,
)
from src.p2p.node import PeerNode
from src.p2p.scalar import ScalarAveragingHandler, unpack_float32

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [P2P] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)


def docker_address_book(matrix: TopologyMatrix, port: int) -> dict[str, str]:
    """Maps each node_id to its Docker Compose DNS name `<node_id>:<port>`."""
    return {nid: f"{nid}:{port}" for nid in matrix.node_ids}


def format_ledger_table(ledger: MessageLedger) -> str:
    """Formats merged round rows into an ASCII table for visual verification."""
    rows = ledger.merged_round_rows()
    header = (
        f"{'round':>5} | {'sender':<6} | {'receiver':<8} | {'bytes':>5} | "
        f"{'sent_sha256':<12} | {'recv_sha256':<12} | {'match'}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in rows:
        s_hash = (r["sent_sha256"] or "-")[:12]
        r_hash = (r["received_sha256"] or "-")[:12]
        lines.append(
            f"{r['round']:>5} | {r['sender']:<6} | {r['receiver']:<8} | "
            f"{r['num_bytes']:>5} | {s_hash:<12} | {r_hash:<12} | {r['hash_match']}"
        )
    return "\n".join(lines)


def _cmd_node(args: argparse.Namespace) -> None:
    matrix = load_matrix(args.matrix)
    if args.peers_json:
        with open(args.peers_json, "r", encoding="utf-8") as f:
            address_book = json.load(f)
    else:
        address_book = docker_address_book(matrix, args.port)

    state_handler = (
        ScalarAveragingHandler(initial_value=args.scalar_init)
        if args.scalar_init is not None
        else None
    )
    node = PeerNode(
        node_id=args.node_id,
        matrix=matrix,
        address_book=address_book,
        host=args.host,
        port=args.port,
        seed=args.seed,
        payload_bytes=args.payload_bytes,
        state_handler=state_handler,
        wait_timeout=args.wait_timeout,
        rpc_timeout=args.rpc_timeout,
        idle_timeout=args.idle_timeout,
        max_workers=args.max_workers,
        churn_mode=args.churn_mode,
    )
    node.start()

    def _shutdown(_signum: int, _frame: object) -> None:
        node.request_shutdown()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    exit_code = node.serve_until_shutdown(grace=5.0)
    sys.exit(exit_code)


def _cmd_harness(args: argparse.Namespace) -> None:
    matrix = load_matrix(args.matrix)
    if args.peers_json:
        with open(args.peers_json, "r", encoding="utf-8") as f:
            address_book = json.load(f)
    else:
        address_book = docker_address_book(matrix, args.port)

    harness = RoundHarness(
        matrix=matrix,
        address_book=address_book,
        rpc_timeout=args.rpc_timeout,
    )
    try:
        ledger, states = run_harness_session(
            harness=harness,
            matrix=matrix,
            rounds=args.rounds,
            output_path=args.output,
            ready_timeout=args.ready_timeout,
            shutdown_timeout=15.0,
        )
    except Exception as err:  # noqa: BLE001
        logging.error("Harness run failed: %s", err)
        sys.exit(1)

    rows = ledger.merged_round_rows()
    if len(rows) <= 32:
        print(format_ledger_table(ledger))
    else:
        print(
            f"Ledger summary: {len(rows)} directed edges, "
            f"{sum(r['num_bytes'] for r in rows)} total bytes, "
            f"all_hash_match={all(r['hash_match'] for r in rows)}, "
            f"rejected={len(ledger.rejected_events)}, churn={len(ledger.churn_events)}"
        )
    for r_id, secs in sorted(harness.round_durations.items()):
        print(f"Round {r_id} duration: {secs:.4f}s")

    if any(len(v) == 4 for v in states.values()):
        print("\nnode | observed_float32")
        print("-----------------------")
        for nid in matrix.node_ids:
            raw = states.get(nid, b"")
            val_str = f"{unpack_float32(raw):.6f}" if len(raw) == 4 else "-"
            print(f"{nid:<4} | {val_str}")

    print(f"\nSaved ledger to {args.output}")


def _cmd_gen_matrix(args: argparse.Namespace) -> None:
    if args.kind == "ring":
        topo = generate_ring_matrix(
            args.num_nodes, directed=not args.undirected, seed=args.seed
        )
    elif args.kind == "fully_connected":
        topo = generate_fully_connected_matrix(args.num_nodes, seed=args.seed)
    elif args.kind == "random_fixed":
        topo = generate_random_fixed_matrix(
            args.num_nodes,
            out_degree=args.out_degree,
            seed=args.seed,
            directed=not args.undirected,
            ensure_connected=args.ensure_connected,
        )
    else:
        raise ValueError(f"Unsupported kind '{args.kind}'.")
    if args.validate_learning:
        validate_learning_topology(topo)
    dest = save_matrix(topo, args.output)
    print(f"Wrote {topo.name} ({topo.num_nodes} nodes) to {dest}")


def _cmd_gen_compose(args: argparse.Namespace) -> None:
    matrix = load_matrix(args.matrix)
    scalar_vals = (
        [float(x.strip()) for x in args.scalar_init.split(",") if x.strip()]
        if args.scalar_init
        else None
    )
    dest = write_compose_file(
        matrix=matrix,
        matrix_path=args.matrix,
        dest_path=args.output,
        rounds=args.rounds,
        node_port=args.port,
        payload_bytes=args.payload_bytes,
        scalar_values=scalar_vals,
        wait_timeout=args.wait_timeout,
        rpc_timeout=args.rpc_timeout,
        ready_timeout=args.ready_timeout,
        idle_timeout=args.idle_timeout,
        max_workers=args.max_workers,
        churn_mode=args.churn_mode,
    )
    print(f"Wrote docker-compose for {matrix.num_nodes} nodes to {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="P2P gRPC communication layer CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_node = sub.add_parser("node", help="Run a single gRPC PeerNode")
    p_node.add_argument("--matrix", required=True)
    p_node.add_argument("--node-id", required=True)
    p_node.add_argument("--host", default="0.0.0.0")
    p_node.add_argument("--port", type=int, default=50051)
    p_node.add_argument("--seed", type=int, default=42)
    p_node.add_argument("--payload-bytes", type=int, default=None)
    p_node.add_argument("--scalar-init", type=float, default=None)
    p_node.add_argument("--wait-timeout", type=float, default=30.0)
    p_node.add_argument("--rpc-timeout", type=float, default=60.0)
    p_node.add_argument("--idle-timeout", type=float, default=300.0)
    p_node.add_argument("--max-workers", type=int, default=None)
    p_node.add_argument("--churn-mode", action="store_true")
    p_node.add_argument("--peers-json", default=None)
    p_node.set_defaults(func=_cmd_node)

    p_harness = sub.add_parser("harness", help="Run control harness against peers")
    p_harness.add_argument("--matrix", required=True)
    p_harness.add_argument("--rounds", type=int, default=2)
    p_harness.add_argument("--port", type=int, default=50051)
    p_harness.add_argument("--ready-timeout", type=float, default=30.0)
    p_harness.add_argument("--rpc-timeout", type=float, default=60.0)
    p_harness.add_argument("--peers-json", default=None)
    p_harness.add_argument("--output", default="reports/p2p/comm_ledger.json")
    p_harness.set_defaults(func=_cmd_harness)

    p_gen_m = sub.add_parser("gen-matrix", help="Generate adjacency matrix JSON")
    p_gen_m.add_argument(
        "--kind", choices=["ring", "fully_connected", "random_fixed"], required=True
    )
    p_gen_m.add_argument("--num-nodes", type=int, required=True)
    p_gen_m.add_argument("--out-degree", type=int, default=2)
    p_gen_m.add_argument("--seed", type=int, default=42)
    p_gen_m.add_argument("--undirected", action="store_true")
    p_gen_m.add_argument("--ensure-connected", action="store_true")
    p_gen_m.add_argument("--validate-learning", action="store_true")
    p_gen_m.add_argument("--output", required=True)
    p_gen_m.set_defaults(func=_cmd_gen_matrix)

    p_gen_c = sub.add_parser("gen-compose", help="Generate docker-compose.yml from matrix")
    p_gen_c.add_argument("--matrix", required=True)
    p_gen_c.add_argument("--rounds", type=int, default=2)
    p_gen_c.add_argument("--port", type=int, default=50051)
    p_gen_c.add_argument("--payload-bytes", type=int, default=None)
    p_gen_c.add_argument("--scalar-init", default=None, help="Comma-separated initial floats")
    p_gen_c.add_argument("--wait-timeout", type=float, default=30.0)
    p_gen_c.add_argument("--rpc-timeout", type=float, default=60.0)
    p_gen_c.add_argument("--ready-timeout", type=float, default=60.0)
    p_gen_c.add_argument("--idle-timeout", type=float, default=300.0)
    p_gen_c.add_argument("--max-workers", type=int, default=None)
    p_gen_c.add_argument("--churn-mode", action="store_true")
    p_gen_c.add_argument("--output", default="docker-compose.yml")
    p_gen_c.set_defaults(func=_cmd_gen_compose)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
