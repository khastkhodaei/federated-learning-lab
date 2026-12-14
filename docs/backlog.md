# P2P Infrastructure Backlog (Deferred / Not Fixed Now)

Items noticed during Phase 1 close-out, recorded intentionally for later work without scope creep:

1. **Per-Run Ledger Output Paths in Compose:** `src/p2p/compose.py` defaults `--output` to `/app/reports/p2p/comm_ledger.json`, so consecutive Docker runs overwrite the same ledger file unless `--output` is customized per run.
2. **Persist Final Node States in Ledger JSON:** `PeerNode` / `RoundHarness` returns `GetState` bytes and prints `observed_float32` to stdout, but `comm_ledger.json` currently stores only message/churn/rejection entries without a `final_states` section.
3. **Node/Round Context on `collect_states` & `collect_ledger` Errors:** `RoundHarness._run_coarse_round` wraps `grpc.RpcError` with `node <id> unreachable in round <r>`, whereas `collect_states` and `collect_ledger` still let raw `grpc.RpcError` propagate without naming the failing node.
4. **Windows Loopback TCP Refused Delay:** Polling a dead node in `RoundHarness.wait_until_ready` on Windows `127.0.0.1` blocks ~1–2s per refused TCP connection (`WSAGetOverlappedResult`), slowing failure tests when a node is already down before `wait_until_ready`.
5. **Straggler Rounds vs. `idle_timeout`:** When one fast node exits `StartRound` early while a straggler node continues training/waiting for the coarse barrier, the fast node's idle clock ticks; `idle_timeout` must exceed worst-case round duration unless periodic harness heartbeats are added.
6. **Large-Scale (~400 Nodes) Async Redesign:** Blocking `StartRound` + thread-per-RPC + ephemeral `grpc.insecure_channel` creation does not scale to ~400 nodes (see `docs/p2p_known_limitations.md`).
7. **Phase 2 ML & Policy Integration:** Wire PyTorch model weights/training handlers behind `NodeStateHandler` and implement bandwidth/latency limits in `TransportPolicy`.

## Centralized Star Infrastructure Backlog (Observed During Validation)

8. **Mid-Run Server Restart & Client Re-Registration:** `FederatedServerServicer.registered_nodes` is stored only in memory, and `Node.register()` runs once at client startup. If the central server is restarted mid-experiment, already-running clients remain listening without automatically re-registering unless client heartbeat/re-registration or persisted registration state is added.
9. **Lightweight Container vs. ML Dependencies (`Dockerfile.centralized`):** Downloading CPU `torch` (`~210 MB` from `download-r2.pytorch.org`) inside Docker timed out on this host's connection, so `Dockerfile.centralized` installs only communication dependencies (`grpcio`, `grpcio-tools`, `pyyaml`) for `--no-ml` infrastructure validation. Running full ML workloads in containers will require pre-baked/mirrored PyTorch wheels.
10. **Strict L3 Docker Network Segmentation:** All services in `src/server/compose.py` share a single bridge network (`central_net` with Docker default `enable_icc=true`). Application configuration and `StarCommLedger` enforce Star-only RPCs, while L3 inter-client isolation (e.g. per-client bridge subnets within Docker address pool limits) remains optional for adversarial threat models.
11. **`FederatedServer` Optional Fail-Fast Policy:** Default `trigger_round` preserves survivor-tolerant continuation (logging `RoundReport` with all 5 failure fields) for chaos resilience; an optional fail-fast config can be added later if strict synchronous barriers are needed for centralized benchmarks.
12. **`test_client_node.py` `runpy` Warning:** `tests/test_client_node.py` standalone script tests emit a `RuntimeWarning` when executing `src.client.node` via `runpy.run_module` after prior package import.
