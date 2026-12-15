# Infrastructure Validation Document

**Validated version:** tag `freeze-infra-v1`; validated code: commit `ebb7088`; date 2026-12-15; Docker Engine 29.8.0.

**Scope:** two separate infrastructures: P2P (decentralized, gRPC, adjacency matrix) and Client-Server (star). Both were validated without ML algorithms, using opaque payloads and simple values.

## 1. What is validation?

Evidence that the system does what we claim, coming from something other than the system's own report. Three principles:

1. **Independent:** compute the expected answer separately from the code (by hand or with numpy).
2. **Falsifiable:** every test must be able to turn red when a bug is injected on purpose (mutation test). A test that cannot fail is not evidence.
3. **Repeatable:** one command, on a specific commit, with a saved report.

## 2. Validation layers

| Layer | What it catches | Example in this project |
|---|---|---|
| 1. Hand-computed example | Semantic errors | 4-node ring with values [1, 2, 5, 4]: round 1 = [7/3, 8/3, 11/3, 10/3]; round 3 = [79/27, 80/27, 83/27, 82/27] |
| 2. Independent computation | Implementation errors | numpy: x_k = W^k x_0, max difference 3e-07 (float32 precision) |
| 3. Invariants | Unintended behaviour | messages only along matrix edges; every message delivered exactly once with equal hash at sender and receiver |
| 4. Mutation tests | Tests that cannot fail | node sending to a non-neighbour, averaging without own value, silent node, killed client |
| 5. Before/after (golden master) | Hidden behaviour change | SHA-256 of final weights and per-round loss bit-identical to commit `0f50681` after refactoring |
| 6. Failure paths | Leaks and hanging processes | kill, stop, network disconnect, pause, server death; no container or network is left behind |
| 7. Agreement of two independent systems | Shared errors | (algorithm stage) centralized FedAvg must equal DFedAvg on the complete graph |
| 8. One command and versioning | Unrepeatable claims | verify scripts, committed reports, tags |

## 3. Results on the frozen version

### P2P (`scripts/verify_infra.py`, 0 skipped)

| Check | Result | Evidence |
|---|---|---|
| a. Version | PASS | latest tag `p2p-infra-v1.4` is an ancestor of HEAD and the diff of P2P files is empty |
| b. pytest | PASS | 31 tests |
| c. Success path | PASS | 4-node ring, 3 rounds: all containers Exited (0); difference to numpy 7.41e-08 |
| d. Failure path | PASS | node n2 killed mid-run: harness exit 1, n2 exit 137, others 0, no container left Up |
| e. Cleanup | PASS | no container or network left after down |
| f. Multiple graphs | PASS | ring 7.41e-08; complete graph with 4 nodes exactly 0; symmetric random graph with 8 nodes 2.96e-07; edges in matrix and equal sent/received hashes in all three |

Side evidence: payloads of 1, 10 and 50 MiB with equal hashes; 20 fully connected nodes with 1 MiB payloads: 380 edges, 398,458,880 bytes, all hashes equal.

### Client-Server (`scripts/verify_centralized.py`, 0 skipped)

| Check | Result | Evidence |
|---|---|---|
| a. Image build | PASS | recorded flags, `--pull=false` |
| b. pytest | PASS | 75 tests |
| c. Star runs | PASS | 4, 8 and 20 clients, 3 rounds: all Exited (0), star-only edges, equal hashes |
| d. Clients start before server | PASS | registration with retry, no errors |
| e. Large payloads | PASS | 1, 10 and 50 MB with equal SHA-256 |
| f. Network isolation | PASS | on a shared bridge, leakage really occurs (shared_bridge_leaked=True); on per-client networks DNS and direct IP connections are blocked |
| g. Client failures | PASS | strict default: killed client makes the server abort with exit 1; with `--allow-client-failures`: kill, stop, disconnect and pause with the server continuing |
| h. Server failure | PASS | on server kill, clients exit 0 via idle-timeout; clean SIGTERM; mid-run server restart is not supported (documented) |
| i. Cleanup | PASS | no container or network left; the check FAILS if the Docker daemon is unreachable |

### Golden master (production ML code untouched)

SHA-256 of final weights and per-round loss for `fedavg` and `local_only` are bit-identical between commit `0f50681` and HEAD, and across two HEAD runs. Per-client accuracy matched by client id is identical across runs, and for `local_only` it equals an independent recomputation from each client's own model.

## 4. Mistakes found by validation

| Problem | How it was found |
|---|---|
| `dfpl` prototypes never reached the clients (loss_proto = 0) | asking for the value of loss_proto in every round |
| `BENCHMARK_CONFIGS` silently overrode `config.yaml` | comparing the hyperparameters actually used with the config file |
| Per-client accuracies were collected in thread-completion order and mislabelled | comparing round 1 of two algorithms (same values, different order) and two identical runs |
| Clients could connect to each other in Docker although isolation was reported as PASS | a real connection attempt from client 0 to client 1 |
| gRPC rejected 10 MB messages (default limit 4 MiB) | red test with a large payload |
| A node did not know which in-neighbours to wait for; only the harness decided | design question about where the waiting happens |
| Nodes killed themselves with idle-timeout in the middle of a long round | red test with a round longer than the timeout |
| The fixed random graph had two nodes without in-neighbours | independent numpy computation and connectivity check |
| The cleanup check passed while Docker was down | asking how this check could fail |

## 5. What is not proven (claim boundary)

- Correctness of the ML algorithms. Only communication and simple numbers were validated.
- Time and bandwidth. All runs were on a single machine; timings are sanity checks only. Byte counts are exact.
- Scale of 100 to 400 nodes.
- Time-varying topologies and dynamic overlays. Only fixed topologies were validated.
- Numerical equivalence of the standalone ML path (`run_client`, `run_server`) with `run_federated_simulation`.
- Agreement of each algorithm with its reference paper.
- Absence of bugs in general. Only error classes that the tests can see were checked.

## 6. Known limitations

- Network isolation is applied only in Client-Server. In P2P all nodes share one network; adherence to the matrix is checked with a two-sided ledger and mutation tests. Whether the receiving node rejects messages from a non-neighbour is not verified.
- Docker network cap: per-client isolation creates one network per client and Docker's default address pools allow roughly 31 networks. More than 30 clients with isolation fails with a clear error. Fix: configure `default-address-pools`, or use one shared network for large runs.
- P2P: `StartRound` blocks inside the RPC, so the worker count grows with N. About 400 nodes need a redesign (grpc.aio, non-blocking StartRound, channel pooling).
- Mid-run server restart is not supported in Client-Server.
- Image builds with `--pull=false` need the base images to be present locally.
- Old JSON files (before commit `3d2eb8f`): the per-client accuracy labels are permuted and must not be used for per-client analysis. Mean, standard deviation and P10 are unchanged.
- "Worst-10%" in the code is `np.percentile(..., 10)`, i.e. the 10th percentile, and must be called P10.
- The two ledgers have different columns. Before comparing communication they must be mapped to one schema, with payload bytes and wire bytes defined separately.

## 7. Re-running the validation

Run `python scripts/verify_infra.py` and `python scripts/verify_centralized.py`.

Prerequisites: Docker Desktop running (`docker info` without errors), a clean git tree, base images present locally, and the computer not going to sleep. Each script prints a PASS/FAIL table, exits with 0 on success and saves a report under `docs/verification/` with the commit hash. Any FAIL or skip means the validation is incomplete.

## 8. Change rule

- Any change in `src/p2p`, `src/server`, `src/client`, `src/transport` or a Dockerfile requires re-running both scripts and a new tag. Never move an existing tag.
- Red test first, then code. Every new feature gets a mutation test.
- After any change in the ML path, compare the golden master again.
- No push without explicit permission.
- Side findings go to `docs/backlog.md` and are not fixed on the spot.

## 9. Five standing questions

1. What can this test catch? Show me that it turns red.
2. Where does the expected answer come from, and is it independent of the code?
3. If Docker or a dependency is unavailable, does this check FAIL or silently PASS?
4. Run twice: are the results identical?
5. What have we not proven?

## 10. Suggested text for the paper

Infrastructure validation. Before running any learning algorithm, we validated the communication layer in isolation, using opaque payloads and scalar values only. Every check compares system behaviour against evidence not produced by the system under test: hand-computed expected values, independent NumPy computations, and a message ledger recorded at both sender and receiver. We inject faults (killed, paused and disconnected nodes) and seeded bugs (mutation tests), and require the corresponding checks to fail. Byte counts are exact; timings were collected on a single host and are reported only as sanity checks.
