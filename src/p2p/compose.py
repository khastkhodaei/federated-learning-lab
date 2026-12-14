"""Docker Compose generator launching N isolated gRPC PeerNode containers from a matrix."""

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
) -> dict[str, Any]:
    """Builds a docker-compose specification with N node services + 1 control harness."""
    services: dict[str, Any] = {}
    node_service_names: list[str] = []

    for nid in matrix.node_ids:
        svc_name = nid
        node_service_names.append(svc_name)
        node_cmd = [
            "python",
            "-m",
            "src.p2p.cli",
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
        ]
        if payload_bytes is not None:
            node_cmd.extend(["--payload-bytes", str(int(payload_bytes))])

        services[svc_name] = {
            "build": {"context": ".", "dockerfile": "Dockerfile"},
            "container_name": f"p2p_{nid}",
            "command": node_cmd,
            "volumes": ["./configs:/app/configs:ro"],
            "networks": ["p2p_net"],
        }

    services["harness"] = {
        "build": {"context": ".", "dockerfile": "Dockerfile"},
        "container_name": "p2p_harness",
        "depends_on": node_service_names,
        "command": [
            "python",
            "-m",
            "src.p2p.cli",
            "harness",
            "--matrix",
            matrix_container_path,
            "--rounds",
            str(rounds),
            "--port",
            str(node_port),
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
    )
    dest = Path(dest_path)
    with open(dest, "w", encoding="utf-8") as f:
        yaml.safe_dump(compose_data, f, sort_keys=False)
    return dest
