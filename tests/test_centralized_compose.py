"""Tests for centralized Star Docker Compose generation and network isolation."""

from pathlib import Path

import yaml

from src.server.compose import build_centralized_compose_dict, write_centralized_compose_file


def test_centralized_compose_star_isolation_and_advertise_host(tmp_path: Path) -> None:
    """Default compose must isolate every client on its own internal bridge network."""
    dest = write_centralized_compose_file(
        dest_path=tmp_path / "compose_central.yml",
        num_clients=4,
        rounds=3,
        payload_bytes=1024,
        ledger_host_dir="./reports/test_run",
    )
    data = yaml.safe_load(dest.read_text(encoding="utf-8"))
    services = data["services"]
    assert set(services.keys()) == {"server", "client_0", "client_1", "client_2", "client_3"}
    assert set(data["networks"].keys()) == {"star_net_0", "star_net_1", "star_net_2", "star_net_3"}

    srv = services["server"]
    assert srv["init"] is True
    assert srv["restart"] == "no"
    assert srv["networks"] == ["star_net_0", "star_net_1", "star_net_2", "star_net_3"]
    assert "--no-ml" in srv["command"]
    assert "--host" in srv["command"] and "0.0.0.0" in srv["command"]

    for i in range(4):
        cid = f"client_{i}"
        net = f"star_net_{i}"
        assert data["networks"][net] == {"driver": "bridge", "internal": True}
        cli = services[cid]
        assert cli["init"] is True
        assert cli["restart"] == "no"
        assert cli["networks"] == [net]
        cmd = " ".join(str(x) for x in cli["command"])
        assert "--server server:50051" in cmd
        assert "--host 0.0.0.0" in cmd
        assert f"--advertise-host {cid}" in cmd
        for j in range(4):
            if j != i:
                assert f"client_{j}" not in cmd


def test_centralized_compose_shared_bridge_opt_out() -> None:
    """Explicit isolate_clients=False uses shared central_net (negative comparison baseline)."""
    data = build_centralized_compose_dict(num_clients=2, isolate_clients=False)
    assert list(data["networks"].keys()) == ["central_net"]
    assert data["services"]["server"]["networks"] == ["central_net"]
    assert data["services"]["client_0"]["networks"] == ["central_net"]
    assert data["services"]["client_1"]["networks"] == ["central_net"]


def test_centralized_compose_strict_default_and_pool_limit() -> None:
    """Strict failure policy must be default; >30 isolated clients must fail with pool guidance."""
    import pytest

    strict = build_centralized_compose_dict(num_clients=2)
    assert "--allow-client-failures" not in strict["services"]["server"]["command"]

    permissive = build_centralized_compose_dict(num_clients=2, allow_client_failures=True)
    assert "--allow-client-failures" in permissive["services"]["server"]["command"]

    with pytest.raises(ValueError, match="default-address-pools"):
        build_centralized_compose_dict(num_clients=31, isolate_clients=True)

    # Non-isolated bridge opt-out is not blocked at 31 clients
    non_iso = build_centralized_compose_dict(num_clients=31, isolate_clients=False)
    assert len(non_iso["services"]) == 32
