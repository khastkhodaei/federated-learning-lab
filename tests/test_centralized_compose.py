"""Tests for centralized Star Docker Compose generation and network isolation."""

from pathlib import Path

import yaml

from src.server.compose import build_centralized_compose_dict, write_centralized_compose_file


def test_centralized_compose_star_isolation_and_advertise_host(tmp_path: Path) -> None:
    """Compose spec must give each client --advertise-host, --server server:50051, and zero peer addresses."""
    dest = write_centralized_compose_file(
        dest_path=tmp_path / "compose_central.yml",
        num_clients=4,
        rounds=3,
        payload_bytes=1024,
        ledger_host_dir="./reports/test_run",
    )
    data = yaml.safe_load(dest.read_text(encoding="utf-8"))
    services = data["services"]
    assert "server" in services
    assert set(services.keys()) == {"server", "client_0", "client_1", "client_2", "client_3"}
    assert "central_net" in data["networks"]

    srv = services["server"]
    assert srv["init"] is True
    assert srv["restart"] == "no"
    assert "--no-ml" in srv["command"]
    assert "--host" in srv["command"] and "0.0.0.0" in srv["command"]

    for i in range(4):
        cid = f"client_{i}"
        cli = services[cid]
        assert cli["init"] is True
        assert cli["restart"] == "no"
        assert cli["networks"] == ["central_net"]
        cmd = " ".join(str(x) for x in cli["command"])
        assert "--server server:50051" in cmd
        assert "--host 0.0.0.0" in cmd
        assert f"--advertise-host {cid}" in cmd
        for j in range(4):
            if j != i:
                assert f"client_{j}" not in cmd
