# Centralized Star Infrastructure Verification Report

- **Date:** `2026-12-15`
- **Verified Commit:** `ebb7088` (`fix(p2p): verify p2p-infra ancestor tag and empty p2p diff`)
- **Branch:** `p2p-phase1`
- **Centralized Tag Reference:** `centralized-infra-v1.2`
- **Script:** `python scripts/verify_centralized.py` (exit code `0`)

| Check | Status | Details |
| :--- | :---: | :--- |
| a. Build dedicated centralized Docker image | **PASS** | image=federated-learning-lab-centralized:latest, flags='--pull=false -f Dockerfile.centralized -t federated-learning-lab-centralized:latest .', rc=0 |
| b. Centralized pytest infrastructure & chaos suites | **PASS** | 75 passed, 2 warnings in 66.11s (0:01:06) |
| c. Docker Star runs (4, 8, 20 clients w/ 1 MB) | **PASS** | 4c/3r/4096B: rc=0, all_exit0=True (5/5), edges_ok=True, sha_ok=True, time=3.06s; 8c/3r/65536B: rc=0, all_exit0=True (9/9), edges_ok=True, sha_ok=True, time=6.13s; 20c/3r/1048576B: rc=0, all_exit0=True (21/21), edges_ok=True, sha_ok=True, time=10.39s |
| d. Docker startup race (clients start before server) | **PASS** | clients_survived_pre_server=True, up_rc=0, all_exit0=True, edges_ok=True, sha_ok=True |
| e. Docker large payloads (1 MB, 10 MB, 50 MB SHA-256) | **PASS** | 1MB[2c/1r/1048576B: rc=0, all_exit0=True (3/3), edges_ok=True, sha_ok=True, time=2.02s]; 10MB[2c/1r/10485760B: rc=0, all_exit0=True (3/3), edges_ok=True, sha_ok=True, time=2.44s]; 50MB[2c/1r/52428800B: rc=0, all_exit0=True (3/3), edges_ok=True, sha_ok=True, time=3.78s] |
| f. Docker network L3 & Star isolation audit | **PASS** | shared_bridge_leaked=True, segmented_internal=True, per_client_subnets_strict=True, dns_blocked=True, raw_ip_tcp_blocked=True (target=172.20.0.3:50051), client_cmds_star_only=True, ledger_edges_ok=True |
| g. Docker client failures (strict abort + allow-failures) | **PASS** | g0(strict_default_abort rc=1): ok=True, statuses={'central_client_0': 'exited(0)', 'central_client_1': 'exited(0)', 'central_client_2': 'exited(137)', 'central_client_3': 'exited(0)', 'central_server': 'exited(1)'}; g1(allow_fail kill+stop+disconnect): ok=True, statuses={'central_client_0': 'exited(0)', 'central_client_1': 'exited(0)', 'central_client_2': 'exited(137)', 'central_client_3': 'exited(0)', 'central_server': 'exited(0)'}; g2(allow_fail pause timeout=13.4s): ok=True, statuses={'central_client_0': 'exited(0)', 'central_client_1': 'exited(0)', 'central_client_2': 'exited(0)', 'central_client_3': 'exited(0)', 'central_server': 'exited(0)'} |
| h. Docker server failure (kill+idle exit, graceful SIGTERM) | **PASS** | kill_server_idle_exit=True ({'central_client_0': 'exited(0)', 'central_client_1': 'exited(0)', 'central_client_2': 'exited(0)', 'central_client_3': 'exited(0)', 'central_server': 'exited(137)'}); graceful_server_and_clients_exit0=True ({'central_client_0': 'exited(0)', 'central_client_1': 'exited(0)', 'central_client_2': 'exited(0)', 'central_client_3': 'exited(0)', 'central_server': 'exited(0)'}); mid_run_server_restart=NOT_SUPPORTED (documented limitation in docs/backlog.md) |
| i. No leftover centralized Docker containers/networks | **PASS** | containers=[], networks=[] |

## Commands Executed

### a. Build dedicated centralized Docker image
```bash
docker build --pull=false -f Dockerfile.centralized -t federated-learning-lab-centralized:latest .
```

### b. Centralized pytest infrastructure & chaos suites
```bash
'C:\Users\Mostafa\AppData\Local\Programs\Python\Python313\python.exe' -m pytest tests/test_centralized_infra.py tests/test_centralized_ledger.py tests/test_centralized_lifecycle.py tests/test_centralized_compose.py tests/test_centralized_network_isolation.py tests/test_grpc_integration.py tests/test_server_lifecycle.py tests/test_server_service.py tests/test_run_server.py tests/test_client_node.py tests/test_client_transport.py tests/test_dispatch.py tests/test_chaos_fault_injection.py tests/test_stateful_resilience.py -q
```

### c. Docker Star runs (4, 8, 20 clients w/ 1 MB)
```bash
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\scale_4c\compose_scale_4c.yml' up --abort-on-container-exit --exit-code-from server
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\scale_4c\compose_scale_4c.yml' ps -a --format json
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\scale_4c\compose_scale_4c.yml' down --remove-orphans
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\scale_8c\compose_scale_8c.yml' up --abort-on-container-exit --exit-code-from server
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\scale_8c\compose_scale_8c.yml' ps -a --format json
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\scale_8c\compose_scale_8c.yml' down --remove-orphans
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\stress_20c_1mb\compose_stress_20c_1mb.yml' up --abort-on-container-exit --exit-code-from server
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\stress_20c_1mb\compose_stress_20c_1mb.yml' ps -a --format json
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\stress_20c_1mb\compose_stress_20c_1mb.yml' down --remove-orphans
```

### d. Docker startup race (clients start before server)
```bash
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\startup_race\compose_race.yml' up -d client_0 client_1 client_2 client_3
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\startup_race\compose_race.yml' ps -a --format json
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\startup_race\compose_race.yml' up --abort-on-container-exit --exit-code-from server
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\startup_race\compose_race.yml' ps -a --format json
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\startup_race\compose_race.yml' down --remove-orphans
```

### e. Docker large payloads (1 MB, 10 MB, 50 MB SHA-256)
```bash
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\payload_1mb\compose_payload_1mb.yml' up --abort-on-container-exit --exit-code-from server
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\payload_1mb\compose_payload_1mb.yml' ps -a --format json
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\payload_1mb\compose_payload_1mb.yml' down --remove-orphans
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\payload_10mb\compose_payload_10mb.yml' up --abort-on-container-exit --exit-code-from server
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\payload_10mb\compose_payload_10mb.yml' ps -a --format json
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\payload_10mb\compose_payload_10mb.yml' down --remove-orphans
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\payload_50mb\compose_payload_50mb.yml' up --abort-on-container-exit --exit-code-from server
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\payload_50mb\compose_payload_50mb.yml' ps -a --format json
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\payload_50mb\compose_payload_50mb.yml' down --remove-orphans
```

### f. Docker network L3 & Star isolation audit
```bash
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\iso_shared_baseline\compose_shared.yml' up -d
docker exec central_client_0 python -c 'import socket; s=socket.create_connection(('"'"'client_1'"'"', 50051), timeout=2); s.close(); print('"'"'REACHABLE'"'"')'
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\iso_shared_baseline\compose_shared.yml' down --remove-orphans
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\iso_audit\compose_iso.yml' up -d
docker network inspect central_verify_star_net_0
docker network inspect central_verify_star_net_1
docker network inspect central_verify_star_net_2
docker network inspect central_verify_star_net_3
docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' central_client_1
docker exec central_client_0 python -c 'import socket; socket.create_connection(('"'"'client_1'"'"', 50051), timeout=2)'
docker exec central_client_0 python -c 'import socket; socket.create_connection(('"'"'172.20.0.3'"'"', 50051), timeout=2)'
docker inspect central_client_0
docker inspect central_client_1
docker inspect central_client_2
docker inspect central_client_3
docker wait central_server
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\iso_audit\compose_iso.yml' stop -t 5
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\iso_audit\compose_iso.yml' down --remove-orphans
```

### g. Docker client failures (strict abort + allow-failures)
```bash
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\strict_abort_client\compose_strict_abort.yml' up -d
docker kill central_client_2
docker wait central_server
docker logs central_server
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\strict_abort_client\compose_strict_abort.yml' stop -t 5
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\strict_abort_client\compose_strict_abort.yml' ps -a --format json
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\strict_abort_client\compose_strict_abort.yml' down --remove-orphans
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\fail_clients\compose_fail_clients.yml' up -d
docker inspect -f '{{json .NetworkSettings.Networks}}' central_client_3
docker kill central_client_2
docker stop -t 3 central_client_1
docker network disconnect central_verify_star_net_3 central_client_3
docker wait central_server
docker logs central_server
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\fail_clients\compose_fail_clients.yml' stop -t 5
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\fail_clients\compose_fail_clients.yml' ps -a --format json
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\fail_clients\compose_fail_clients.yml' down --remove-orphans
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\pause_client\compose_pause.yml' up -d
docker pause central_client_1
docker wait central_server
docker logs central_server
docker unpause central_client_1
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\pause_client\compose_pause.yml' stop -t 5
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\pause_client\compose_pause.yml' ps -a --format json
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\pause_client\compose_pause.yml' down --remove-orphans
```

### h. Docker server failure (kill+idle exit, graceful SIGTERM)
```bash
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\fail_server\compose_fail_server.yml' up -d
docker kill central_server
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\fail_server\compose_fail_server.yml' ps -a --format json
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\fail_server\compose_fail_server.yml' down --remove-orphans
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\graceful_server\compose_graceful_server.yml' up -d
docker stop -t 5 central_server
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\graceful_server\compose_graceful_server.yml' stop -t 5
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\graceful_server\compose_graceful_server.yml' ps -a --format json
docker compose -p central_verify --project-directory . -f 'D:\Dev\federated-learning-lab\reports\verify_centralized\graceful_server\compose_graceful_server.yml' down --remove-orphans
```

### i. No leftover centralized Docker containers/networks
```bash
docker ps -a --filter name=central_ --format '{{.Names}}'
docker network ls --filter name=central_verify --format '{{.Name}}'
```
