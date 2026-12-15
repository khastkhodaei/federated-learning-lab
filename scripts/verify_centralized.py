"""End-to-end verification suite for the Centralized Star topology infrastructure."""

from dataclasses import dataclass
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.server.compose import DEFAULT_CENTRALIZED_IMAGE, write_centralized_compose_file
from src.transport.ledger import (
    StarLedgerEntry,
    load_star_ledger,
    verify_round_integrity,
    verify_star_edges,
)

WORK_DIR = ROOT_DIR / "reports" / "verify_centralized"
REPORT_PATH = ROOT_DIR / "reports" / "centralized_verification.md"

CENTRALIZED_PYTEST_FILES = [
    "tests/test_centralized_infra.py",
    "tests/test_centralized_ledger.py",
    "tests/test_centralized_lifecycle.py",
    "tests/test_centralized_compose.py",
    "tests/test_centralized_network_isolation.py",
    "tests/test_grpc_integration.py",
    "tests/test_server_lifecycle.py",
    "tests/test_server_service.py",
    "tests/test_run_server.py",
    "tests/test_client_node.py",
    "tests/test_client_transport.py",
    "tests/test_dispatch.py",
    "tests/test_chaos_fault_injection.py",
    "tests/test_stateful_resilience.py",
]


@dataclass
class CheckResult:
    name: str
    status: str  # PASS, FAIL, BLOCKED
    detail: str
    commands: list[str]


def _fmt_cmd(cmd: list[str]) -> str:
    return " ".join(shlex.quote(c) for c in cmd)


def _run_cmd(
    cmd: list[str],
    cmds_log: list[str] | None = None,
    timeout: float = 300.0,
) -> subprocess.CompletedProcess[str]:
    if cmds_log is not None:
        cmds_log.append(_fmt_cmd(cmd))
    return subprocess.run(
        cmd,
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _compose_base(compose_file: Path, project_name: str = "central_verify") -> list[str]:
    return [
        "docker",
        "compose",
        "-p",
        project_name,
        "--project-directory",
        ".",
        "-f",
        str(compose_file),
    ]


def _compose_ps(compose_file: Path, cmds: list[str]) -> list[dict[str, Any]]:
    proc = _run_cmd([*_compose_base(compose_file), "ps", "-a", "--format", "json"], cmds)
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    text = proc.stdout.strip()
    if text.startswith("["):
        return list(json.loads(text))
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _compose_down(compose_file: Path, cmds: list[str]) -> None:
    _run_cmd([*_compose_base(compose_file), "down", "--remove-orphans"], cmds)


def _merge_ledgers(ledger_dir: Path, num_clients: int) -> list[StarLedgerEntry]:
    srv_path = ledger_dir / "server_ledger.json"
    if not srv_path.is_file():
        return []
    merged = load_star_ledger(srv_path)
    for i in range(num_clients):
        p = ledger_dir / f"client_{i}_ledger.json"
        if p.is_file():
            merged.extend(load_star_ledger(p))
    return merged


def _wait_for_server_log(container_name: str, substring: str, timeout: float = 45.0) -> str:
    deadline = time.monotonic() + timeout
    last_logs = ""
    while time.monotonic() < deadline:
        proc = subprocess.run(
            ["docker", "logs", container_name],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        last_logs = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if substring in last_logs:
            return last_logs
        time.sleep(0.3)
    raise TimeoutError(f"Timed out waiting for {substring!r} in {container_name} logs:\n{last_logs}")


def _live_container_network(container_name: str, cmds: list[str]) -> str:
    proc = _run_cmd(
        ["docker", "inspect", "-f", "{{json .NetworkSettings.Networks}}", container_name],
        cmds,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"docker inspect failed for {container_name}: {proc.stderr}")
    nets = list(json.loads(proc.stdout).keys())
    if not nets:
        raise RuntimeError(f"Container {container_name} has no attached networks.")
    return nets[0]


def check_a_docker_build() -> CheckResult:
    cmds: list[str] = []
    build_args = [
        "docker",
        "build",
        "--pull=false",
        "-f",
        "Dockerfile.centralized",
        "-t",
        DEFAULT_CENTRALIZED_IMAGE,
        ".",
    ]
    proc = _run_cmd(
        build_args,
        cmds,
        timeout=300.0,
    )
    ok = proc.returncode == 0
    flags_str = " ".join(build_args[2:])
    detail = f"image={DEFAULT_CENTRALIZED_IMAGE}, flags='{flags_str}', rc={proc.returncode}"
    if not ok:
        detail += f", stderr={proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else ''}"
    return CheckResult("a. Build dedicated centralized Docker image", "PASS" if ok else "FAIL", detail, cmds)


def check_b_pytest_suite() -> CheckResult:
    cmds: list[str] = []
    proc = _run_cmd([sys.executable, "-m", "pytest", *CENTRALIZED_PYTEST_FILES, "-q"], cmds, timeout=300.0)
    summary_line = ""
    for line in reversed(proc.stdout.splitlines()):
        if "passed" in line or "failed" in line or "error" in line or "skipped" in line:
            summary_line = line.strip()
            break
    has_skipped = "skipped" in summary_line.lower()
    ok = proc.returncode == 0 and not has_skipped
    detail = summary_line or f"rc={proc.returncode}"
    if has_skipped:
        detail += " (0 skipped required)"
    return CheckResult(
        "b. Centralized pytest infrastructure & chaos suites",
        "PASS" if ok else "FAIL",
        detail,
        cmds,
    )


def _run_docker_scale_case(
    name: str,
    num_clients: int,
    rounds: int,
    payload_bytes: int,
    round_timeout: float = 30.0,
) -> tuple[bool, str, list[str]]:
    cmds: list[str] = []
    run_dir = WORK_DIR / name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    compose_file = run_dir / f"compose_{name}.yml"
    write_centralized_compose_file(
        dest_path=compose_file,
        num_clients=num_clients,
        rounds=rounds,
        payload_bytes=payload_bytes,
        round_timeout=round_timeout,
        register_wait_timeout=120.0,
        register_timeout=60.0,
        idle_timeout=180.0,
        ledger_host_dir=f"./reports/verify_centralized/{name}",
        depends_on_server=True,
    )

    t0 = time.monotonic()
    try:
        up = _run_cmd(
            [*_compose_base(compose_file), "up", "--abort-on-container-exit", "--exit-code-from", "server"],
            cmds,
            timeout=300.0,
        )
        elapsed = time.monotonic() - t0
        ps_records = _compose_ps(compose_file, cmds)
        all_zero = len(ps_records) == num_clients + 1 and all(
            r.get("State") == "exited" and r.get("ExitCode") == 0 for r in ps_records
        )

        if up.returncode != 0 and not (run_dir / "server_ledger.json").is_file():
            err_tail = up.stderr.strip().splitlines()[-1] if up.stderr.strip() else ""
            return False, f"{num_clients}c/{rounds}r/{payload_bytes}B: up_rc={up.returncode}, stderr={err_tail}", cmds

        merged = _merge_ledgers(run_dir, num_clients)
        allowed = {f"client_{i}" for i in range(num_clients)}
        edge_errs = verify_star_edges(merged, allowed_clients=allowed)
        integ_errs = verify_round_integrity(
            merged,
            clients=sorted(allowed),
            rounds=list(range(1, rounds + 1)),
            require_client_observers=True,
        )
        ok = up.returncode == 0 and all_zero and not edge_errs and not integ_errs
        detail = (
            f"{num_clients}c/{rounds}r/{payload_bytes}B: rc={up.returncode}, "
            f"all_exit0={all_zero} ({len(ps_records)}/{num_clients + 1}), "
            f"edges_ok={not edge_errs}, sha_ok={not integ_errs}, time={elapsed:.2f}s"
        )
        if edge_errs:
            detail += f", edge_err={edge_errs[0]}"
        if integ_errs:
            detail += f", integ_err={integ_errs[0]}"
        return ok, detail, cmds
    finally:
        _compose_down(compose_file, cmds)


def check_c_multi_client_docker() -> CheckResult:
    all_cmds: list[str] = []
    details: list[str] = []
    all_ok = True
    for name, nc, rnd, size in [
        ("scale_4c", 4, 3, 4096),
        ("scale_8c", 8, 3, 65536),
        ("stress_20c_1mb", 20, 3, 1024 * 1024),
    ]:
        ok, det, cmds = _run_docker_scale_case(name, nc, rnd, size, round_timeout=60.0)
        all_ok = all_ok and ok
        details.append(det)
        all_cmds.extend(cmds)
    return CheckResult("c. Docker Star runs (4, 8, 20 clients w/ 1 MB)", "PASS" if all_ok else "FAIL", "; ".join(details), all_cmds)


def check_d_startup_race_clients_before_server() -> CheckResult:
    cmds: list[str] = []
    run_dir = WORK_DIR / "startup_race"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    compose_file = run_dir / "compose_race.yml"
    write_centralized_compose_file(
        dest_path=compose_file,
        num_clients=4,
        rounds=2,
        payload_bytes=4096,
        register_timeout=45.0,
        register_wait_timeout=60.0,
        ledger_host_dir="./reports/verify_centralized/startup_race",
        depends_on_server=False,
    )
    try:
        # Start clients BEFORE server
        _run_cmd([*_compose_base(compose_file), "up", "-d", "client_0", "client_1", "client_2", "client_3"], cmds)
        time.sleep(2.5)
        pre_ps = _compose_ps(compose_file, cmds)
        pre_running = len(pre_ps) == 4 and all(r.get("State") == "running" for r in pre_ps)

        # Now start server cleanly
        up_srv = _run_cmd(
            [*_compose_base(compose_file), "up", "--abort-on-container-exit", "--exit-code-from", "server"],
            cmds,
        )
        post_ps = _compose_ps(compose_file, cmds)
        all_zero = len(post_ps) == 5 and all(
            r.get("State") == "exited" and r.get("ExitCode") == 0 for r in post_ps
        )
        merged = _merge_ledgers(run_dir, 4)
        allowed = {f"client_{i}" for i in range(4)}
        edge_ok = not verify_star_edges(merged, allowed_clients=allowed)
        sha_ok = not verify_round_integrity(merged, clients=sorted(allowed), rounds=[1, 2], require_client_observers=True)
        ok = pre_running and up_srv.returncode == 0 and all_zero and edge_ok and sha_ok
        detail = (
            f"clients_survived_pre_server={pre_running}, up_rc={up_srv.returncode}, "
            f"all_exit0={all_zero}, edges_ok={edge_ok}, sha_ok={sha_ok}"
        )
        return CheckResult("d. Docker startup race (clients start before server)", "PASS" if ok else "FAIL", detail, cmds)
    finally:
        _compose_down(compose_file, cmds)


def check_e_large_payloads_docker() -> CheckResult:
    all_cmds: list[str] = []
    details: list[str] = []
    all_ok = True
    for size_mb in (1, 10, 50):
        ok, det, cmds = _run_docker_scale_case(
            f"payload_{size_mb}mb",
            num_clients=2,
            rounds=1,
            payload_bytes=size_mb * 1024 * 1024,
            round_timeout=90.0,
        )
        all_ok = all_ok and ok
        details.append(f"{size_mb}MB[{det}]")
        all_cmds.extend(cmds)
    return CheckResult("e. Docker large payloads (1 MB, 10 MB, 50 MB SHA-256)", "PASS" if all_ok else "FAIL", "; ".join(details), all_cmds)


def check_f_docker_network_and_isolation_audit() -> CheckResult:
    cmds: list[str] = []
    try:
        return _run_check_f_impl(cmds)
    except Exception as err:  # noqa: BLE001
        return CheckResult("f. Docker network L3 & Star isolation audit", "FAIL", f"{type(err).__name__}: {err}", cmds)


def _run_check_f_impl(cmds: list[str]) -> CheckResult:

    # f1: Negative contrast on unsegmented shared bridge (proves bridge_icc allows client->client TCP)
    shared_dir = WORK_DIR / "iso_shared_baseline"
    if shared_dir.exists():
        shutil.rmtree(shared_dir)
    shared_dir.mkdir(parents=True, exist_ok=True)
    compose_shared = shared_dir / "compose_shared.yml"
    write_centralized_compose_file(
        dest_path=compose_shared,
        num_clients=2,
        rounds=20,
        payload_bytes=1024 * 1024,
        idle_timeout=30.0,
        ledger_host_dir="./reports/verify_centralized/iso_shared_baseline",
        depends_on_server=True,
        isolate_clients=False,
    )
    try:
        _run_cmd([*_compose_base(compose_shared), "up", "-d"], cmds)
        _wait_for_server_log("central_server", "All 2 clients connected", timeout=30.0)
        shared_probe = _run_cmd(
            [
                "docker",
                "exec",
                "central_client_0",
                "python",
                "-c",
                "import socket; s=socket.create_connection(('client_1', 50051), timeout=2); s.close(); print('REACHABLE')",
            ],
            cmds,
        )
        shared_bridge_leaks = shared_probe.returncode == 0 and "REACHABLE" in shared_probe.stdout
    finally:
        _compose_down(compose_shared, cmds)

    # f2: Enforced per-client internal bridge Star networks (blocks client_0 -> client_1 DNS + IP TCP)
    run_dir = WORK_DIR / "iso_audit"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    compose_file = run_dir / "compose_iso.yml"
    write_centralized_compose_file(
        dest_path=compose_file,
        num_clients=4,
        rounds=8,
        payload_bytes=2 * 1024 * 1024,
        ledger_host_dir="./reports/verify_centralized/iso_audit",
        depends_on_server=True,
        isolate_clients=True,
    )
    try:
        _run_cmd([*_compose_base(compose_file), "up", "-d"], cmds)
        _wait_for_server_log("central_server", "All 4 clients connected", timeout=30.0)

        all_internal = True
        per_net_isolated = True
        for i in range(4):
            net_name = f"central_verify_star_net_{i}"
            net_proc = _run_cmd(["docker", "network", "inspect", net_name], cmds)
            net_data = json.loads(net_proc.stdout)[0]
            if not net_data.get("Internal", False):
                all_internal = False
            attached = sorted(c["Name"] for c in net_data.get("Containers", {}).values())
            if attached != sorted([f"central_client_{i}", "central_server"]):
                per_net_isolated = False

        c1_ip = _run_cmd(
            [
                "docker",
                "inspect",
                "-f",
                "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}",
                "central_client_1",
            ],
            cmds,
        ).stdout.strip()

        dns_probe = _run_cmd(
            [
                "docker",
                "exec",
                "central_client_0",
                "python",
                "-c",
                "import socket; socket.create_connection(('client_1', 50051), timeout=2)",
            ],
            cmds,
        )
        ip_probe = _run_cmd(
            [
                "docker",
                "exec",
                "central_client_0",
                "python",
                "-c",
                f"import socket; socket.create_connection(({c1_ip!r}, 50051), timeout=2)",
            ],
            cmds,
        )
        dns_blocked = dns_probe.returncode != 0
        ip_blocked = ip_probe.returncode != 0

        client_cmds_star_only = True
        for i in range(4):
            cname = f"central_client_{i}"
            insp = _run_cmd(["docker", "inspect", cname], cmds)
            cdata = json.loads(insp.stdout)[0]
            cmd_args = " ".join(cdata["Config"]["Cmd"])
            if "--server server:50051" not in cmd_args or f"--advertise-host client_{i}" not in cmd_args:
                client_cmds_star_only = False
            for j in range(4):
                if j != i and f"client_{j}" in cmd_args:
                    client_cmds_star_only = False

        wait_proc = _run_cmd(["docker", "wait", "central_server"], cmds, timeout=60.0)
        srv_rc = int(wait_proc.stdout.strip() or "-1")
        _run_cmd([*_compose_base(compose_file), "stop", "-t", "5"], cmds)

        merged = _merge_ledgers(run_dir, 4)
        allowed = {f"client_{i}" for i in range(4)}
        edge_errs = verify_star_edges(merged, allowed_clients=allowed)
        ok = (
            shared_bridge_leaks
            and all_internal
            and per_net_isolated
            and dns_blocked
            and ip_blocked
            and client_cmds_star_only
            and srv_rc == 0
            and not edge_errs
        )
        detail = (
            f"shared_bridge_leaked={shared_bridge_leaks}, segmented_internal={all_internal}, "
            f"per_client_subnets_strict={per_net_isolated}, dns_blocked={dns_blocked}, "
            f"raw_ip_tcp_blocked={ip_blocked} (target={c1_ip}:50051), "
            f"client_cmds_star_only={client_cmds_star_only}, ledger_edges_ok={not edge_errs}"
        )
        return CheckResult("f. Docker network L3 & Star isolation audit", "PASS" if ok else "FAIL", detail, cmds)
    finally:
        _compose_down(compose_file, cmds)


def _load_failed_clients_by_round(ledger_dir: Path) -> list[dict[str, str]]:
    ledger_path = ledger_dir / "server_ledger.json"
    if not ledger_path.is_file():
        return []
    raw = json.loads(ledger_path.read_text(encoding="utf-8"))
    return [dict(r.get("failed_clients", {})) for r in raw.get("rounds", [])]


def check_g_client_failures_and_unresponsive_pause() -> CheckResult:
    cmds: list[str] = []
    try:
        return _run_check_g_impl(cmds)
    except Exception as err:  # noqa: BLE001
        return CheckResult("g. Docker client failures (strict abort + allow-failures)", "FAIL", f"{type(err).__name__}: {err}", cmds)


def _run_check_g_impl(cmds: list[str]) -> CheckResult:

    # g0: strict default (no --allow-client-failures) must abort non-zero on killed client
    run_dir_0 = WORK_DIR / "strict_abort_client"
    if run_dir_0.exists():
        shutil.rmtree(run_dir_0)
    run_dir_0.mkdir(parents=True, exist_ok=True)
    compose_0 = run_dir_0 / "compose_strict_abort.yml"
    write_centralized_compose_file(
        dest_path=compose_0,
        num_clients=4,
        rounds=10,
        payload_bytes=8 * 1024 * 1024,
        round_timeout=2.5,
        idle_timeout=120.0,
        ledger_host_dir="./reports/verify_centralized/strict_abort_client",
        depends_on_server=True,
        allow_client_failures=False,
    )
    try:
        _run_cmd([*_compose_base(compose_0), "up", "-d"], cmds)
        _wait_for_server_log("central_server", "Comm round 1/10", timeout=45.0)
        _run_cmd(["docker", "kill", "central_client_2"], cmds)

        wait_proc_0 = _run_cmd(["docker", "wait", "central_server"], cmds, timeout=60.0)
        srv_rc_0 = int(wait_proc_0.stdout.strip() or "-1")
        logs_0 = _run_cmd(["docker", "logs", "central_server"], cmds)
        srv_logs_0 = (logs_0.stdout or "") + "\n" + (logs_0.stderr or "")
        _run_cmd([*_compose_base(compose_0), "stop", "-t", "5"], cmds)
        ps_0 = _compose_ps(compose_0, cmds)
        statuses_0 = {r.get("Name"): f"{r.get('State')}({r.get('ExitCode')})" for r in ps_0}
        any_running_0 = any(r.get("State") == "running" for r in ps_0)
        fc_0 = _load_failed_clients_by_round(run_dir_0)
        g0_ok = (
            srv_rc_0 != 0
            and not any_running_0
            and "Aborting run in round" in srv_logs_0
            and "client_2" in srv_logs_0
            and any("client_2" in fc for fc in fc_0)
        )
    finally:
        _compose_down(compose_0, cmds)

    # g1: explicit --allow-client-failures with kill, stop, and network disconnect
    run_dir_1 = WORK_DIR / "fail_clients"
    if run_dir_1.exists():
        shutil.rmtree(run_dir_1)
    run_dir_1.mkdir(parents=True, exist_ok=True)
    compose_1 = run_dir_1 / "compose_fail_clients.yml"
    write_centralized_compose_file(
        dest_path=compose_1,
        num_clients=4,
        rounds=6,
        payload_bytes=8 * 1024 * 1024,
        round_timeout=2.5,
        idle_timeout=120.0,
        ledger_host_dir="./reports/verify_centralized/fail_clients",
        depends_on_server=True,
        allow_client_failures=True,
    )
    try:
        _run_cmd([*_compose_base(compose_1), "up", "-d"], cmds)
        _wait_for_server_log("central_server", "Comm round 1/6", timeout=45.0)
        c3_net_name = _live_container_network("central_client_3", cmds)

        _run_cmd(["docker", "kill", "central_client_2"], cmds)
        _run_cmd(["docker", "stop", "-t", "3", "central_client_1"], cmds)
        _run_cmd(["docker", "network", "disconnect", c3_net_name, "central_client_3"], cmds)

        wait_proc = _run_cmd(["docker", "wait", "central_server"], cmds, timeout=90.0)
        srv_rc_1 = int(wait_proc.stdout.strip() or "-1")
        logs_proc = _run_cmd(["docker", "logs", "central_server"], cmds)
        srv_logs_1 = (logs_proc.stdout or "") + "\n" + (logs_proc.stderr or "")

        _run_cmd([*_compose_base(compose_1), "stop", "-t", "5"], cmds)
        ps_1 = _compose_ps(compose_1, cmds)
        statuses_1 = {r.get("Name"): f"{r.get('State')}({r.get('ExitCode')})" for r in ps_1}
        any_running_1 = any(r.get("State") == "running" for r in ps_1)
        fc_1 = _load_failed_clients_by_round(run_dir_1)
        recorded_failed_1 = {k for fc in fc_1 for k in fc}
        g1_reported = (
            "continued_with_survivors" in srv_logs_1
            and "client_0" in srv_logs_1
            and {"client_1", "client_2", "client_3"}.issubset(recorded_failed_1)
        )
        g1_ok = srv_rc_1 == 0 and not any_running_1 and g1_reported
    finally:
        _compose_down(compose_1, cmds)

    # g2: explicit --allow-client-failures with unresponsive alive client via docker pause
    run_dir_2 = WORK_DIR / "pause_client"
    if run_dir_2.exists():
        shutil.rmtree(run_dir_2)
    run_dir_2.mkdir(parents=True, exist_ok=True)
    compose_2 = run_dir_2 / "compose_pause.yml"
    write_centralized_compose_file(
        dest_path=compose_2,
        num_clients=4,
        rounds=8,
        payload_bytes=8 * 1024 * 1024,
        round_timeout=1.5,
        idle_timeout=120.0,
        ledger_host_dir="./reports/verify_centralized/pause_client",
        depends_on_server=True,
        allow_client_failures=True,
    )
    paused = False
    try:
        _run_cmd([*_compose_base(compose_2), "up", "-d"], cmds)
        _wait_for_server_log("central_server", "Comm round 1/8", timeout=45.0)
        _run_cmd(["docker", "pause", "central_client_1"], cmds)
        paused = True

        t_wait = time.monotonic()
        wait_proc_2 = _run_cmd(["docker", "wait", "central_server"], cmds, timeout=60.0)
        pause_wait_sec = time.monotonic() - t_wait
        srv_rc_2 = int(wait_proc_2.stdout.strip() or "-1")
        logs_2 = _run_cmd(["docker", "logs", "central_server"], cmds)
        srv_logs_2 = (logs_2.stdout or "") + "\n" + (logs_2.stderr or "")

        _run_cmd(["docker", "unpause", "central_client_1"], cmds)
        paused = False
        _run_cmd([*_compose_base(compose_2), "stop", "-t", "5"], cmds)
        ps_2 = _compose_ps(compose_2, cmds)
        statuses_2 = {r.get("Name"): f"{r.get('State')}({r.get('ExitCode')})" for r in ps_2}
        any_running_2 = any(r.get("State") == "running" for r in ps_2)
        fc_2 = _load_failed_clients_by_round(run_dir_2)

        g2_ok = (
            srv_rc_2 == 0
            and not any_running_2
            and pause_wait_sec < 25.0
            and "client_1" in srv_logs_2
            and "DEADLINE_EXCEEDED" in srv_logs_2
            and "continued_with_survivors" in srv_logs_2
            and any("client_1" in fc for fc in fc_2)
        )
    finally:
        if paused:
            _run_cmd(["docker", "unpause", "central_client_1"], cmds)
        _compose_down(compose_2, cmds)

    ok = g0_ok and g1_ok and g2_ok
    detail = (
        f"g0(strict_default_abort rc={srv_rc_0}): ok={g0_ok}, statuses={statuses_0}; "
        f"g1(allow_fail kill+stop+disconnect): ok={g1_ok}, statuses={statuses_1}; "
        f"g2(allow_fail pause timeout={pause_wait_sec:.1f}s): ok={g2_ok}, statuses={statuses_2}"
    )
    return CheckResult("g. Docker client failures (strict abort + allow-failures)", "PASS" if ok else "FAIL", detail, cmds)


def check_h_server_failures_and_shutdown() -> CheckResult:
    cmds: list[str] = []
    try:
        return _run_check_h_impl(cmds)
    except Exception as err:  # noqa: BLE001
        return CheckResult("h. Docker server failure (kill+idle exit, graceful SIGTERM)", "FAIL", f"{type(err).__name__}: {err}", cmds)


def _run_check_h_impl(cmds: list[str]) -> CheckResult:
    # h1: abrupt kill of server + idle client self-exit without hanging
    run_dir = WORK_DIR / "fail_server"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    compose_file = run_dir / "compose_fail_server.yml"
    write_centralized_compose_file(
        dest_path=compose_file,
        num_clients=4,
        rounds=15,
        payload_bytes=4 * 1024 * 1024,
        round_timeout=5.0,
        idle_timeout=3.0,
        ledger_host_dir="./reports/verify_centralized/fail_server",
        depends_on_server=True,
    )
    try:
        _run_cmd([*_compose_base(compose_file), "up", "-d"], cmds)
        _wait_for_server_log("central_server", "Comm round 1/15", timeout=45.0)
        _run_cmd(["docker", "kill", "central_server"], cmds)
        # Clients have idle_timeout=3.0s so they should exit 0 on their own cleanly
        time.sleep(4.5)
        ps_kill = _compose_ps(compose_file, cmds)
        statuses_kill = {r.get("Name"): f"{r.get('State')}({r.get('ExitCode')})" for r in ps_kill}
        clients_idle_zero = all(
            r.get("State") == "exited" and r.get("ExitCode") == 0
            for r in ps_kill
            if r.get("Service") != "server"
        )
    finally:
        _compose_down(compose_file, cmds)

    # h2: graceful server stop (SIGTERM -> Exited 0) + clients SIGTERM -> Exited 0
    run_dir_2 = WORK_DIR / "graceful_server"
    if run_dir_2.exists():
        shutil.rmtree(run_dir_2)
    run_dir_2.mkdir(parents=True, exist_ok=True)
    compose_2 = run_dir_2 / "compose_graceful_server.yml"
    write_centralized_compose_file(
        dest_path=compose_2,
        num_clients=4,
        rounds=20,
        payload_bytes=2 * 1024 * 1024,
        round_timeout=5.0,
        idle_timeout=120.0,
        ledger_host_dir="./reports/verify_centralized/graceful_server",
        depends_on_server=True,
    )
    try:
        _run_cmd([*_compose_base(compose_2), "up", "-d"], cmds)
        _wait_for_server_log("central_server", "Comm round 1/20", timeout=45.0)
        _run_cmd(["docker", "stop", "-t", "5", "central_server"], cmds)
        _run_cmd([*_compose_base(compose_2), "stop", "-t", "5"], cmds)
        ps_grace = _compose_ps(compose_2, cmds)
        statuses_grace = {r.get("Name"): f"{r.get('State')}({r.get('ExitCode')})" for r in ps_grace}
        all_grace_zero = len(ps_grace) == 5 and all(
            r.get("State") == "exited" and r.get("ExitCode") == 0 for r in ps_grace
        )
    finally:
        _compose_down(compose_2, cmds)

    ok = clients_idle_zero and all_grace_zero
    detail = (
        f"kill_server_idle_exit={clients_idle_zero} ({statuses_kill}); "
        f"graceful_server_and_clients_exit0={all_grace_zero} ({statuses_grace}); "
        f"mid_run_server_restart=NOT_SUPPORTED (documented limitation in docs/backlog.md)"
    )
    return CheckResult("h. Docker server failure (kill+idle exit, graceful SIGTERM)", "PASS" if ok else "FAIL", detail, cmds)


def check_i_docker_cleanup_audit() -> CheckResult:
    cmds: list[str] = []
    c_proc = _run_cmd(["docker", "ps", "-a", "--filter", "name=central_", "--format", "{{.Names}}"], cmds)
    n_proc = _run_cmd(["docker", "network", "ls", "--filter", "name=central_verify", "--format", "{{.Name}}"], cmds)
    if c_proc.returncode != 0 or n_proc.returncode != 0:
        err = (c_proc.stderr or n_proc.stderr or "Docker daemon unreachable").strip().splitlines()[-1]
        return CheckResult(
            "i. No leftover centralized Docker containers/networks",
            "UNKNOWN/FAIL",
            f"Docker daemon unreachable (ps_rc={c_proc.returncode}, net_rc={n_proc.returncode}): {err}",
            cmds,
        )
    leftover_c = [line.strip() for line in c_proc.stdout.splitlines() if line.strip()]
    leftover_n = [line.strip() for line in n_proc.stdout.splitlines() if line.strip()]
    ok = not leftover_c and not leftover_n
    return CheckResult(
        "i. No leftover centralized Docker containers/networks",
        "PASS" if ok else "FAIL",
        f"containers={leftover_c}, networks={leftover_n}",
        cmds,
    )


def _save_report(results: list[CheckResult]) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Centralized Star Infrastructure Verification Report",
        "",
        "| Check | Status | Details |",
        "| :--- | :---: | :--- |",
    ]
    for item in results:
        lines.append(f"| {item.name} | **{item.status}** | {item.detail} |")
    lines.extend(["", "## Commands Executed", ""])
    for item in results:
        lines.append(f"### {item.name}")
        lines.append("```bash")
        lines.extend(item.commands)
        lines.append("```")
        lines.append("")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    results = [
        check_a_docker_build(),
        check_b_pytest_suite(),
        check_c_multi_client_docker(),
        check_d_startup_race_clients_before_server(),
        check_e_large_payloads_docker(),
        check_f_docker_network_and_isolation_audit(),
        check_g_client_failures_and_unresponsive_pause(),
        check_h_server_failures_and_shutdown(),
        check_i_docker_cleanup_audit(),
    ]

    for item in results:
        for cmd in item.commands:
            print(f"$ {cmd}")
    print("\n" + "=" * 88)
    print(f"{'Check':<55} | {'Status':<7} | Details")
    print("-" * 88)
    for item in results:
        print(f"{item.name:<55} | {item.status:<7} | {item.detail}")
    print("=" * 88)

    _save_report(results)
    print(f"Saved report to {REPORT_PATH}")
    return 0 if all(item.status == "PASS" for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
