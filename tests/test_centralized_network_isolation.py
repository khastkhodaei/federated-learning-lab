"""Negative and positive Docker L3 network-isolation tests for centralized Star compose."""

from pathlib import Path
import shutil
import subprocess
import time

import pytest

from src.server.compose import DEFAULT_CENTRALIZED_IMAGE, write_centralized_compose_file


def _docker_image_available() -> bool:
    proc = subprocess.run(
        ["docker", "image", "inspect", DEFAULT_CENTRALIZED_IMAGE],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


@pytest.mark.skipif(
    not _docker_image_available(),
    reason=f"Docker image {DEFAULT_CENTRALIZED_IMAGE} not built locally.",
)
def test_docker_segmented_star_blocks_direct_client_to_client_tcp(tmp_path: Path) -> None:
    """Negative test: with default segmented internal Star networks, client_0 cannot reach client_1."""
    ledger_dir = tmp_path / "ledgers"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    compose_path = tmp_path / "compose_iso_neg.yml"
    write_centralized_compose_file(
        dest_path=compose_path,
        num_clients=2,
        rounds=10,
        payload_bytes=1024 * 1024,
        round_timeout=10.0,
        idle_timeout=30.0,
        ledger_host_dir=str(ledger_dir),
        depends_on_server=True,
        isolate_clients=True,
    )
    repo_root = Path(__file__).resolve().parent.parent
    project = f"pytest_iso_{tmp_path.name[-8:]}"
    try:
        subprocess.run(
            ["docker", "compose", "-p", project, "--project-directory", ".", "-f", str(compose_path), "up", "-d"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            logs = subprocess.run(
                ["docker", "logs", "central_server"],
                capture_output=True,
                text=True,
            )
            if "All 2 clients connected" in (logs.stdout + logs.stderr):
                break
            time.sleep(0.25)
        else:
            pytest.fail("Timed out waiting for both isolated Docker clients to register.")

        c1_ip = subprocess.check_output(
            [
                "docker",
                "inspect",
                "-f",
                "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}",
                "central_client_1",
            ],
            text=True,
        ).strip()
        assert c1_ip

        # 1. DNS lookup for sibling client must fail
        dns_probe = subprocess.run(
            [
                "docker",
                "exec",
                "central_client_0",
                "python",
                "-c",
                "import socket; socket.create_connection(('client_1', 50051), timeout=2)",
            ],
            capture_output=True,
            text=True,
        )
        assert dns_probe.returncode != 0, f"client_0 resolved client_1 unexpectedly: {dns_probe.stdout}"

        # 2. Direct TCP connection to sibling client IP:port must be blocked (ENETUNREACH)
        ip_probe = subprocess.run(
            [
                "docker",
                "exec",
                "central_client_0",
                "python",
                "-c",
                f"import socket; socket.create_connection(({c1_ip!r}, 50051), timeout=2)",
            ],
            capture_output=True,
            text=True,
        )
        assert ip_probe.returncode != 0, f"client_0 reached client_1 TCP {c1_ip}:50051 unexpectedly!"
    finally:
        subprocess.run(
            ["docker", "compose", "-p", project, "--project-directory", ".", "-f", str(compose_path), "down", "--remove-orphans"],
            cwd=repo_root,
            capture_output=True,
            text=True,
        )
        shutil.rmtree(ledger_dir, ignore_errors=True)
