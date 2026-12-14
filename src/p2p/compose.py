"""Docker Compose generator launching N isolated gRPC PeerNode containers from a matrix."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from src.p2p.matrix import TopologyMatrix


def build_compose_dict(
    matrix: TopologyMatrix,
    matrix_container_path: str,
    rounds: int = 2,
    node_port: int = 50051,
    output_ledger: str = "/app/reports/p2p/comm_ledger.json",
    payload_bytes: int | None = None,
    scalar_values: Sequence[float] | None = None,
    wait_timeout: float = 30.0,
    rpc_timeout: float = 60.0,
    ready_timeout: float = 60.0,
    idle_timeout: float = 300.0,
    max_workers: int | None = None,
    churn_mode: bool = False,
) -> dict[str, Any]:
    """Builds a docker-compose specification with N node services + 1 control harness."""
    if scalar_values is not None and len(scalar_values) != matrix.num_nodes:
        raise ValueError(
            f"scalar_values length ({len(scalar_values)}) must match num_nodes ({matrix.num_nodes})."
        )

    services: dict[str, Any] = {}
    node_service_names: list[str] = []

    for idx, nid in enumerate(matrix.node_ids):
        svc_name = nid
        node_service_names.append(svc_name)
        node_cmd = [
            "node",
            "--matrix",
            matrix_container_path,
            "--node-id",
            nid,
            "--host",
            "0.0.0.0",
            "--port",
            str(node_port),
            "--seed",
            str(matrix.seed),
            "--wait-timeout",
            str(float(wait_timeout)),
            "--rpc-timeout",
            str(float(rpc_timeout)),
            "--idle-timeout",
            str(float(idle_timeout)),
        ]
        if max_workers is not None:
            node_cmd.extend(["--max-workers", str(int(max_workers))])
        if churn_mode:
            node_cmd.append("--churn-mode")
        if payload_bytes is not None:
            node_cmd.extend(["--payload-bytes", str(int(payload_bytes))])
        if scalar_values is not None:
            node_cmd.extend(["--scalar-init", str(float(scalar_values[idx]))])

        services[svc_name] = {
            "build": {"context": ".", "dockerfile": "Dockerfile"},
            "container_name": f"p2p_{nid}",
            "init": True,
            "restart": "no",
            "command": node_cmd,
            "volumes": ["./configs:/app/configs:ro"],
            "networks": ["p2p_net"],
        }

    services["harness"] = {
        "build": {"context": ".", "dockerfile": "Dockerfile"},
        "container_name": "p2p_harness",
        "init": True,
        "restart": "no",
        "depends_on": node_service_names,
        "command": [
            "harness",
            "--matrix",
            matrix_container_path,
            "--rounds",
            str(rounds),
            "--port",
            str(node_port),
            "--ready-timeout",
            str(float(ready_timeout)),
            "--rpc-timeout",
            str(float(rpc_timeout)),
            "--output",
            output_ledger,
        ],
        "volumes": [
            "./configs:/app/configs:ro",
            "./reports:/app/reports",
        ],
        "networks": ["p2p_net"],
    }

    return {
        "services": services,
        "networks": {
            "p2p_net": {"driver": "bridge"},
        },
    }


def write_compose_file(
    matrix: TopologyMatrix,
    matrix_path: str | Path,
    dest_path: str | Path = "docker-compose.yml",
    rounds: int = 2,
    node_port: int = 50051,
    payload_bytes: int | None = None,
    scalar_values: Sequence[float] | None = None,
    wait_timeout: float = 30.0,
    rpc_timeout: float = 60.0,
    ready_timeout: float = 60.0,
    idle_timeout: float = 300.0,
    max_workers: int | None = None,
    churn_mode: bool = False,
) -> Path:
    """Generates and writes a docker-compose YAML file from a matrix file."""
    rel_posix = Path(matrix_path).as_posix()
    if not rel_posix.startswith("/app/"):
        container_path = f"/app/{rel_posix.lstrip('./')}"
    else:
        container_path = rel_posix

    compose_data = build_compose_dict(
        matrix=matrix,
        matrix_container_path=container_path,
        rounds=rounds,
        node_port=node_port,
        payload_bytes=payload_bytes,
        scalar_values=scalar_values,
        wait_timeout=wait_timeout,
        rpc_timeout=rpc_timeout,
        ready_timeout=ready_timeout,
        idle_timeout=idle_timeout,
        max_workers=max_workers,
        churn_mode=churn_mode,
    )
    dest = Path(dest_path)
    with open(dest, "w", encoding="utf-8") as f:
        yaml.safe_dump(compose_data, f, sort_keys=False)
    return dest
