"""End-to-end verification script for the Phase 1 P2P communication infrastructure."""

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = ROOT / "reports" / "infra_verification.md"
WORK_DIR = ROOT / "reports" / "verify_infra"
LEDGER_PATH = ROOT / "reports" / "p2p" / "comm_ledger.json"


@dataclass
class CheckResult:
    name: str
    passed: bool
    details: str
    commands: list[str]


def _run_cmd(cmd: list[str], check: bool = False) -> subprocess.CompletedProcess[str]:
    printable = " ".join(shlex.quote(part) for part in cmd)
    print(f"$ {printable}")
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {printable}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _independent_numpy_propagate(matrix_path: Path, x0: list[float], rounds: int) -> np.ndarray:
    raw = json.loads(matrix_path.read_text(encoding="utf-8"))
    A = np.array(raw["matrix"], dtype=np.float64)
    n = A.shape[0]
    W_raw = A.T + np.eye(n, dtype=np.float64)
    W = W_raw / W_raw.sum(axis=1, keepdims=True)
    return np.linalg.matrix_power(W, rounds) @ np.array(x0, dtype=np.float64)


def _parse_observed_floats(stdout: str) -> dict[str, float]:
    observed: dict[str, float] = {}
    pattern = re.compile(r"^\s*(?:p2p_harness\s+\|\s+)?(n\d+)\s+\|\s+([-+]?\d+\.\d+)\s*$")
    for line in stdout.splitlines():
        m = pattern.match(line)
        if m:
            observed[m.group(1)] = float(m.group(2))
    return observed


def _compose_ps_records(compose_file: Path, cmds: list[str]) -> list[dict[str, Any]]:
    ps_cmd = [
        "docker",
        "compose",
        "--project-directory",
        ".",
        "-f",
        str(compose_file),
        "ps",
        "-a",
        "--format",
        "json",
    ]
    cmds.append(" ".join(shlex.quote(c) for c in ps_cmd))
    proc = _run_cmd(ps_cmd, check=True)
    records: list[dict[str, Any]] = []
    text = proc.stdout.strip()
    if not text:
        return records
    if text.startswith("["):
        records = json.loads(text)
    else:
        for line in text.splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _compose_down(compose_file: Path, cmds: list[str]) -> None:
    down_cmd = [
        "docker",
        "compose",
        "--project-directory",
        ".",
        "-f",
        str(compose_file),
        "down",
    ]
    cmds.append(" ".join(shlex.quote(c) for c in down_cmd))
    _run_cmd(down_cmd)


def check_a_git_clean_and_tagged() -> CheckResult:
    cmds: list[str] = []
    status_cmd = ["git", "status", "--porcelain"]
    tag_list_cmd = ["git", "tag", "--list", "p2p-infra*", "--sort=-v:refname"]
    cmds.extend([" ".join(status_cmd), " ".join(tag_list_cmd)])

    status_proc = _run_cmd(status_cmd)
    tag_proc = _run_cmd(tag_list_cmd)
    dirty_lines = [line for line in status_proc.stdout.splitlines() if line.strip()]
    p2p_tags = [t.strip() for t in tag_proc.stdout.splitlines() if t.strip()]

    latest_tag = p2p_tags[0] if p2p_tags else ""
    is_ancestor = False
    diff_lines: list[str] = []
    if latest_tag:
        anc_cmd = ["git", "merge-base", "--is-ancestor", latest_tag, "HEAD"]
        diff_cmd = [
            "git",
            "diff",
            "--stat",
            latest_tag,
            "HEAD",
            "--",
            "src/p2p",
            "tests/test_p2p_*.py",
            "Dockerfile",
            "docker-compose.yml",
        ]
        cmds.extend([" ".join(anc_cmd), " ".join(diff_cmd)])
        is_ancestor = _run_cmd(anc_cmd).returncode == 0
        diff_proc = _run_cmd(diff_cmd)
        diff_lines = [line for line in diff_proc.stdout.splitlines() if line.strip()]

    passed = (
        len(dirty_lines) == 0
        and bool(latest_tag)
        and is_ancestor
        and len(diff_lines) == 0
    )
    details = (
        f"dirty={len(dirty_lines)}, latest_tag={latest_tag!r}, "
        f"ancestor={is_ancestor}, p2p_diff_lines={len(diff_lines)}"
    )
    return CheckResult("a. Git clean & ancestor p2p-infra tag", passed, details, cmds)


def check_b_pytest_p2p() -> CheckResult:
    test_files = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "tests").glob("test_p2p_*.py"))
    cmd = [sys.executable, "-m", "pytest", *test_files, "-q"]
    cmds = [" ".join(shlex.quote(c) for c in cmd)]
    proc = _run_cmd(cmd)
    summary_line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else f"rc={proc.returncode}"
    return CheckResult("b. pytest tests/test_p2p_*.py", proc.returncode == 0, summary_line, cmds)


def _run_docker_scalar_case(
    matrix_rel: str,
    x0: list[float],
    rounds: int,
    compose_name: str,
    build: bool = True,
) -> tuple[bool, str, list[str], dict[str, float]]:
    cmds: list[str] = []
    compose_file = WORK_DIR / compose_name
    scalar_arg = ",".join(str(v) for v in x0)

    gen_cmd = [
        sys.executable,
        "-m",
        "src.p2p.cli",
        "gen-compose",
        "--matrix",
        matrix_rel,
        "--rounds",
        str(rounds),
        "--scalar-init",
        scalar_arg,
        "--output",
        str(compose_file),
    ]
    cmds.append(" ".join(shlex.quote(c) for c in gen_cmd))
    _run_cmd(gen_cmd, check=True)

    up_cmd = [
        "docker",
        "compose",
        "--project-directory",
        ".",
        "-f",
        str(compose_file),
        "up",
    ]
    if build:
        up_cmd.append("--build")
    cmds.append(" ".join(shlex.quote(c) for c in up_cmd))

    try:
        up_proc = _run_cmd(up_cmd)
        ps_records = _compose_ps_records(compose_file, cmds)
        harness_rec = [r for r in ps_records if r.get("Service") == "harness"]
        harness_exit = harness_rec[0].get("ExitCode") if harness_rec else None
        all_exited_zero = bool(ps_records) and all(
            r.get("State") == "exited" and r.get("ExitCode") == 0 for r in ps_records
        )
        observed = _parse_observed_floats(up_proc.stdout)
        ok = up_proc.returncode == 0 and harness_exit == 0 and all_exited_zero
        detail = (
            f"up_rc={up_proc.returncode}, harness_exit={harness_exit}, "
            f"all_exited_zero={all_exited_zero} ({len(ps_records)} containers)"
        )
        if up_proc.returncode != 0 and up_proc.stderr:
            err_lines = [line.strip() for line in up_proc.stderr.splitlines() if line.strip()]
            if err_lines:
                detail += f"; stderr={err_lines[-1]}"
        return ok, detail, cmds, observed
    finally:
        _compose_down(compose_file, cmds)


def check_c_docker_success_ring4() -> CheckResult:
    matrix_rel = "configs/topologies/ring_4_undirected.json"
    x0 = [1.0, 2.0, 5.0, 4.0]
    ok_containers, detail, cmds, observed = _run_docker_scalar_case(
        matrix_rel=matrix_rel,
        x0=x0,
        rounds=3,
        compose_name="compose_ring4_c.yml",
        build=True,
    )
    expected = _independent_numpy_propagate(ROOT / matrix_rel, x0, rounds=3)
    node_ids = ["n0", "n1", "n2", "n3"]
    max_diff = max(
        abs(observed.get(nid, float("nan")) - float(expected[i]))
        for i, nid in enumerate(node_ids)
    )
    values_match = len(observed) == 4 and max_diff < 1e-5
    passed = ok_containers and values_match
    return CheckResult(
        "c. Docker success (ring_4_undirected, 3r)",
        passed,
        f"{detail}, max_numpy_diff={max_diff:.2e}",
        cmds,
    )


def check_d_docker_failure_kill() -> CheckResult:
    cmds: list[str] = []
    compose_file = WORK_DIR / "compose_fail_d.yml"
    gen_cmd = [
        sys.executable,
        "-m",
        "src.p2p.cli",
        "gen-compose",
        "--matrix",
        "configs/topologies/ring_4.json",
        "--rounds",
        "25",
        "--payload-bytes",
        "10485760",
        "--wait-timeout",
        "5.0",
        "--rpc-timeout",
        "5.0",
        "--ready-timeout",
        "30.0",
        "--output",
        str(compose_file),
    ]
    up_cmd = [
        "docker",
        "compose",
        "--project-directory",
        ".",
        "-f",
        str(compose_file),
        "up",
        "-d",
    ]
    kill_cmd = ["docker", "kill", "p2p_n2"]
    wait_cmd = ["docker", "wait", "p2p_harness"]
    cmds.extend(
        " ".join(shlex.quote(c) for c in cmd)
        for cmd in (gen_cmd, up_cmd, kill_cmd, wait_cmd)
    )

    try:
        _run_cmd(gen_cmd, check=True)
        _run_cmd(up_cmd, check=True)
        time.sleep(3.0)
        _run_cmd(kill_cmd, check=True)
        wait_proc = _run_cmd(wait_cmd, check=True)
        harness_exit = int(wait_proc.stdout.strip().splitlines()[-1])
        time.sleep(2.0)

        ps_records = _compose_ps_records(compose_file, cmds)
        any_running = any(r.get("State") == "running" for r in ps_records)
        statuses = {r.get("Name"): f"{r.get('State')}({r.get('ExitCode')})" for r in ps_records}
        passed = (harness_exit != 0) and (not any_running) and bool(ps_records)
        details = f"harness_exit={harness_exit}, any_running={any_running}, statuses={statuses}"
        return CheckResult("d. Docker failure (kill p2p_n2)", passed, details, cmds)
    finally:
        _compose_down(compose_file, cmds)


def check_e_no_leftover_docker_resources() -> CheckResult:
    ps_cmd = ["docker", "ps", "-a", "--filter", "name=p2p_", "--format", "{{.Names}}"]
    net_cmd = ["docker", "network", "ls", "--filter", "name=p2p_net", "--format", "{{.Name}}"]
    cmds = [" ".join(shlex.quote(c) for c in ps_cmd), " ".join(shlex.quote(c) for c in net_cmd)]
    ps_proc = _run_cmd(ps_cmd, check=True)
    net_proc = _run_cmd(net_cmd, check=True)
    leftover_containers = [l.strip() for l in ps_proc.stdout.splitlines() if l.strip()]
    leftover_networks = [l.strip() for l in net_proc.stdout.splitlines() if l.strip()]
    passed = (len(leftover_containers) == 0) and (len(leftover_networks) == 0)
    details = f"containers={leftover_containers}, networks={leftover_networks}"
    return CheckResult("e. No leftover p2p containers/networks", passed, details, cmds)


def check_f_docker_multi_graph_matrix_ledger_numpy() -> CheckResult:
    specs = [
        ("configs/topologies/ring_4_undirected.json", [1.0, 2.0, 5.0, 4.0], 3),
        ("configs/topologies/complete_4.json", [1.0, 2.0, 5.0, 4.0], 3),
        ("configs/topologies/random_8_sym_s42.json", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 3),
    ]
    all_cmds: list[str] = []
    summaries: list[str] = []
    all_ok = True

    for idx, (matrix_rel, x0, rounds) in enumerate(specs, start=1):
        matrix_path = ROOT / matrix_rel
        raw_topo = json.loads(matrix_path.read_text(encoding="utf-8"))
        node_ids: list[str] = raw_topo["node_ids"]
        adj = raw_topo["matrix"]
        idx_map = {nid: i for i, nid in enumerate(node_ids)}
        expected_edges = {
            (node_ids[i], node_ids[j])
            for i in range(len(node_ids))
            for j in range(len(node_ids))
            if adj[i][j] == 1
        }

        ok_run, run_detail, run_cmds, observed = _run_docker_scalar_case(
            matrix_rel=matrix_rel,
            x0=x0,
            rounds=rounds,
            compose_name=f"compose_f_{idx}.yml",
            build=True,
        )
        all_cmds.extend(run_cmds)

        ledger_data = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
        entries = ledger_data["entries"]
        edge_ok = all(
            adj[idx_map[e["sender"]]][idx_map[e["receiver"]]] == 1 for e in entries
        )

        sent_entries = [e for e in entries if e["direction"] == "sent"]
        recv_entries = [e for e in entries if e["direction"] == "received"]
        sent_counts = Counter((e["round_id"], e["sender"], e["receiver"]) for e in sent_entries)
        recv_counts = Counter((e["round_id"], e["sender"], e["receiver"]) for e in recv_entries)
        expected_keys = {
            (r, u, v) for r in range(1, rounds + 1) for (u, v) in expected_edges
        }
        sent_map = {(e["round_id"], e["sender"], e["receiver"]): e for e in sent_entries}
        recv_map = {(e["round_id"], e["sender"], e["receiver"]): e for e in recv_entries}
        exactly_once_hash_ok = (
            set(sent_counts.keys()) == expected_keys
            and set(recv_counts.keys()) == expected_keys
            and all(v == 1 for v in sent_counts.values())
            and all(v == 1 for v in recv_counts.values())
            and all(
                sent_map[k]["sha256"] == recv_map[k]["sha256"]
                and sent_map[k]["num_bytes"] == recv_map[k]["num_bytes"] == 4
                for k in expected_keys
            )
        )

        expected_vals = _independent_numpy_propagate(matrix_path, x0, rounds=rounds)
        max_diff = max(
            abs(observed.get(nid, float("nan")) - float(expected_vals[i]))
            for i, nid in enumerate(node_ids)
        )
        numpy_ok = len(observed) == len(node_ids) and max_diff < 1e-5

        case_ok = ok_run and edge_ok and exactly_once_hash_ok and numpy_ok
        all_ok = all_ok and case_ok
        summaries.append(
            f"{matrix_path.stem}: ok={case_ok} (edges={edge_ok}, hash1x={exactly_once_hash_ok}, "
            f"numpy_diff={max_diff:.2e}, {run_detail})"
        )

    return CheckResult("f. Multi-graph Docker + ledger + numpy W^k x0", all_ok, "; ".join(summaries), all_cmds)


def _render_markdown(results: list[CheckResult]) -> str:
    lines = [
        "# P2P Infrastructure Verification Report",
        "",
        "| Check | Status | Details |",
        "| :--- | :---: | :--- |",
    ]
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        lines.append(f"| {r.name} | **{status}** | {r.details} |")

    lines.extend(["", "## Commands Executed", ""])
    for r in results:
        lines.append(f"### {r.name}")
        lines.append("```bash")
        lines.extend(r.commands)
        lines.append("```")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    results = [
        check_a_git_clean_and_tagged(),
        check_b_pytest_p2p(),
        check_c_docker_success_ring4(),
        check_d_docker_failure_kill(),
        check_e_no_leftover_docker_resources(),
        check_f_docker_multi_graph_matrix_ledger_numpy(),
    ]

    report_md = _render_markdown(results)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_md, encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"{'Check':<46} | {'Status':<6} | Details")
    print("-" * 72)
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        print(f"{r.name:<46} | {status:<6} | {r.details}")
    print("=" * 72)
    print(f"Saved report to {REPORT_PATH}")

    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
