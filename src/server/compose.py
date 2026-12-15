"""Docker Compose generator launching 1 central coordinator + N client containers."""

from pathlib import Path
from typing import Any

import yaml

from src.transport.grpc_options import DEFAULT_MAX_MESSAGE_BYTES

DEFAULT_CENTRALIZED_IMAGE = "federated-learning-lab-centralized:latest"


def build_centralized_compose_dict(
    num_clients: int,
    rounds: int = 3,
    payload_bytes: int = 4096,
    server_port: int = 50051,
    client_port: int = 50051,
    round_timeout: float = 30.0,
    register_wait_timeout: float = 120.0,
    register_timeout: float = 45.0,
    idle_timeout: float = 300.0,
    max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
    seed: int = 42,
    ledger_host_dir: str = "./reports/centralized",
    ledger_container_dir: str = "/app/ledgers",
    image_name: str = DEFAULT_CENTRALIZED_IMAGE,
    depends_on_server: bool = False,
    isolate_clients: bool = True,
    allow_client_failures: bool = False,
) -> dict[str, Any]:
    """Builds a Docker Compose dictionary for centralized Star infrastructure runs."""
    if num_clients < 1:
        raise ValueError(f"num_clients must be >= 1, got {num_clients}.")
    if isolate_clients and num_clients > 30:
        raise ValueError(
            f"isolate_clients=True requires {num_clients} bridge networks, which can exceed "
            "Docker's default ~31-network address-pool limit for N > 30. Configure larger "
            "default-address-pools in Docker daemon.json or pass isolate_clients=False."
        )

    if isolate_clients:
        server_networks = [f"star_net_{i}" for i in range(num_clients)]
        networks_cfg: dict[str, Any] = {
            f"star_net_{i}": {"driver": "bridge", "internal": True}
            for i in range(num_clients)
        }
    else:
        server_networks = ["central_net"]
        networks_cfg = {"central_net": {"driver": "bridge"}}

    server_cmd = [
        "run_server.py",
        "--no-ml",
        "--host",
        "0.0.0.0",
        "--port",
        str(int(server_port)),
        "--clients",
        str(int(num_clients)),
        "--rounds",
        str(int(rounds)),
        "--payload-bytes",
        str(int(payload_bytes)),
        "--round-timeout",
        str(float(round_timeout)),
        "--register-wait-timeout",
        str(float(register_wait_timeout)),
        "--max-message-bytes",
        str(int(max_message_bytes)),
        "--seed",
        str(int(seed)),
        "--ledger-output",
        f"{ledger_container_dir}/server_ledger.json",
    ]
    if allow_client_failures:
        server_cmd.append("--allow-client-failures")

    services: dict[str, Any] = {
        "server": {
            "image": image_name,
            "container_name": "central_server",
            "hostname": "server",
            "init": True,
            "restart": "no",
            "command": server_cmd,
            "volumes": [f"{ledger_host_dir}:{ledger_container_dir}"],
            "networks": server_networks,
        }
    }

    client_max_workers = max(5, 8)
    for i in range(num_clients):
        svc_name = f"client_{i}"
        cli_nets = [f"star_net_{i}"] if isolate_clients else ["central_net"]
        svc_cfg: dict[str, Any] = {
            "image": image_name,
            "container_name": f"central_{svc_name}",
            "hostname": svc_name,
            "init": True,
            "restart": "no",
            "command": [
                "run_client.py",
                "--no-ml",
                "--id",
                str(i),
                "--clients",
                str(int(num_clients)),
                "--server",
                f"server:{int(server_port)}",
                "--host",
                "0.0.0.0",
                "--advertise-host",
                svc_name,
                "--port",
                str(int(client_port)),
                "--register-timeout",
                str(float(register_timeout)),
                "--idle-timeout",
                str(float(idle_timeout)),
                "--max-workers",
                str(client_max_workers),
                "--max-message-bytes",
                str(int(max_message_bytes)),
                "--ledger-output",
                f"{ledger_container_dir}/{svc_name}_ledger.json",
            ],
            "volumes": [f"{ledger_host_dir}:{ledger_container_dir}"],
            "networks": cli_nets,
        }
        if depends_on_server:
            svc_cfg["depends_on"] = ["server"]
        services[svc_name] = svc_cfg

    return {
        "services": services,
        "networks": networks_cfg,
    }


def write_centralized_compose_file(
    dest_path: str | Path,
    num_clients: int,
    rounds: int = 3,
    payload_bytes: int = 4096,
    server_port: int = 50051,
    client_port: int = 50051,
    round_timeout: float = 30.0,
    register_wait_timeout: float = 120.0,
    register_timeout: float = 45.0,
    idle_timeout: float = 300.0,
    max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
    seed: int = 42,
    ledger_host_dir: str = "./reports/centralized",
    ledger_container_dir: str = "/app/ledgers",
    image_name: str = DEFAULT_CENTRALIZED_IMAGE,
    depends_on_server: bool = False,
    isolate_clients: bool = True,
    allow_client_failures: bool = False,
) -> Path:
    """Writes a centralized Star Docker Compose YAML file to disk."""
    compose_data = build_centralized_compose_dict(
        num_clients=num_clients,
        rounds=rounds,
        payload_bytes=payload_bytes,
        server_port=server_port,
        client_port=client_port,
        round_timeout=round_timeout,
        register_wait_timeout=register_wait_timeout,
        register_timeout=register_timeout,
        idle_timeout=idle_timeout,
        max_message_bytes=max_message_bytes,
        seed=seed,
        ledger_host_dir=ledger_host_dir,
        ledger_container_dir=ledger_container_dir,
        image_name=image_name,
        depends_on_server=depends_on_server,
        isolate_clients=isolate_clients,
        allow_client_failures=allow_client_failures,
    )
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", encoding="utf-8") as f:
        yaml.safe_dump(compose_data, f, sort_keys=False)
    return dest
