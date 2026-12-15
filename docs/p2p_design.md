# P2P & Federated Infrastructure Design Specification

**Status:** Draft for Review (No code changes until approved)  
**Design Principles:** Deep Modules, explicit Seams, two-adapter verification (`codebase-design`), Seam-first `TDD` with mutation checks.  
**Citation Rule:** Every claim about existing code cites `file:line` observed directly; anything not inspected is marked `NOT VERIFIED`.

---

## 1. Scope & Non-Goals

### In Scope (Phase 1 & Phase 2 Validation)
Infrastructure validation uses **only** three minimal, well-defined algorithms:
1. **`local_only`**: Pure private local SGD with zero cross-node communication.
2. **`fedavg` (Star topology)**: Canonical centralized FedAvg (sample-weighted averaging via coordinator/center node).
3. **`dfedavg` / plain gossip mixing (Fixed Graphs)**: Decentralized Federated Averaging on fixed, deterministic graphs (Complete, Ring, $k$-Regular Random) with configurable mixing convention (uniform or sample-weighted).

### Explicit Non-Goals
- **`dfpl` is PARKED**: Its algorithmic identity vs. the DPFL / DFPL papers is unresolved. Do **not** build, fix, or migrate `dfpl` in this refactor.
- **No other baselines yet**: `fedprox`, `ditto`, `perfedavg`, `pfedgraph`, and `dfedpgp` will not be refactored or tuned until the infrastructure passes all invariants on `local_only`, `fedavg`, and `dfedavg`.
- **No premature evaluation/metric redesign**: Reporting/plotting (`src/utils/reporting.py`, `src/utils/benchmark_plotting.py` — `NOT VERIFIED`) is untouched beyond emitting the unified evaluation schema and communication ledger/manifest.

### Current Codebase Baseline (Verified Gaps)
- Only one transport exists: gRPC Hub-and-Spoke (`src/transport/federated.proto:6-14`, `src/server/server.py:29-67`, `src/client/node.py:31-95`).
- `TrainRequest` / `TrainResponse` carry only flat `weights: bytes` and a string `message` (`src/transport/federated.proto:37-49`).
- `Node.on_train_round` creates a fresh optimizer every round (`src/client/node.py:278`) and evaluates local test data *before* aggregation (`src/client/node.py:301-306`, `run_simulation.py:332-336`).
- `run_simulation.py:372-383` evaluates `server.get_global_weights()` for `global_on_local_accuracy` even when strategies store per-client weights in `server.client_weights` (`src/server/server.py:266-267`).
- `run_benchmark.py:41-74` defines `BENCHMARK_CONFIGS` that silently override `configs/config.yaml:42-67`.

---

## 2. Message Contract (Algorithm-Agnostic Transport Seam)

The transport layer must know **nothing** about PyTorch, tensors, models, or FL/DFL algorithms.

### Wire / Memory Envelope
```python
@dataclass(frozen=True)
class Message:
    sender: str          # canonical node id, e.g. "node_0" or "server"
    receiver: str        # canonical node id, e.g. "node_1" or "server"
    round_id: int        # 1-indexed synchronous round
    msg_type: str        # opaque tag owned by algorithm, e.g. "weights", "control"
    payload_bytes: bytes # opaque serialized bytes owned by algorithm
```

### Ownership & Isolation Rules
1. **Algorithms own schema & (de)serialization:** `PeerTransport` / `Transport` only accepts and delivers `Message`. Algorithms pack/unpack `payload_bytes` (e.g., via `vector_to_bytes` / `bytes_to_vector` in `src/utils/serialization.py:19-27` or structured `struct`/JSON+bytes headers for multi-tensor payloads).
2. **Mandatory byte serialization in `InMemoryPeerTransport`:** Even in-memory, `send(msg)` **must** validate `isinstance(msg.payload_bytes, bytes)` and deliver a fresh `bytes(msg.payload_bytes)` copy so no tensor, `nn.Module`, or mutable Python object is ever shared by reference between nodes.
3. **Byte accounting boundary:** `len(msg.payload_bytes)` is measured inside `Transport.send` / `Transport.deliver` at the exact seam boundary—never estimated inside the algorithm.

---

## 3. Communication Ledger

Every `Transport` instance maintains an append-only **Communication Ledger** recorded per round and saved with every run (`comm_ledger.jsonl` or `comm_ledger.json` in the run directory).

### Record Schema
Per `(round_id, sender, receiver, msg_type)`:
```json
{
  "round_id": 1,
  "sender": "node_0",
  "receiver": "node_1",
  "msg_type": "weights",
  "num_bytes": 4096,
  "payload_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "delivered": true
}
```
- **`payload_sha256`**: `hashlib.sha256(msg.payload_bytes).hexdigest()` computed on send and verified on delivery.
- **Ledger Invariant:** Every delivered message has a matching send entry with identical `(round_id, sender, receiver, msg_type, num_bytes, payload_sha256)`.

---

## 4. Topology Contract

### Interface
```python
@dataclass(frozen=True)
class TopologySnapshot:
    round_id: int
    node_ids: tuple[str, ...]           # canonical sorted order
    adjacency: torch.Tensor             # shape (N, N), binary {0, 1}, A[dst, src] = 1 iff src -> dst
    mixing_matrix: torch.Tensor         # shape (N, N), float32, W[dst, src] = weight of src in dst's aggregate
    stochasticity: Literal["row", "column", "none"]
```

```python
class Topology(Protocol):
    def for_round(
        self,
        num_nodes: int,
        round_id: int,
        seed: int,
        sample_counts: Sequence[int] | None = None,
    ) -> TopologySnapshot: ...
```

### Explicit Stochasticity & Weighting Convention
All matrices follow the **destination-row, source-column** convention (`M[dst, src]` = edge `src -> dst`), matching existing `src/baselines/dfedpgp/topology.py:17`:
- **Star (`fedavg`):**
  - Central coordinator (`server`) receives from all active clients (`N` edges `client_i -> server`) with **row-stochastic** server weights `w_i = n_i / sum_j n_j` (sample-weighted) or `1/N` (uniform fallback when `sum_j n_j == 0`, matching `src/server/aggregation.py:24-35`), and broadcasts `server -> client_i` with weight `1.0`.
- **Fixed Undirected Graphs (`dfedavg` / Gossip on `complete`, `ring`, `k_regular`):**
  - **Row-stochastic** (`sum_src W[dst, src] == 1.0` for every `dst`): each node `dst` averages its own state (`self_loop = 1`) and incoming neighbors `src in N_in(dst)`.
  - Weighting modes:
    - `uniform`: `W[dst, src] = 1 / deg_in(dst)` for `src in N_in(dst) ∪ {dst}`.
    - `sample_weighted`: `W[dst, src] = n_src / sum_{k in N_in(dst) ∪ {dst}} n_k`.
- **Directed Push-Sum (`dfedpgp`, future):**
  - **Column-stochastic** (`sum_dst W[dst, src] == 1.0` for every `src`), matching `src/baselines/dfedpgp/topology.py:31-32`.

### Future Extension: Protocol-Defined Dynamic Overlay (`SemanticDFL`)
Later, `SemanticDFL` will determine edges dynamically from node-emitted descriptors (e.g., class prototypes or gradient summaries) rather than a pure function of `(num_nodes, round_id, seed)`. To support this cleanly without breaking the `Topology` seam:
- `Topology.for_round(...)` remains the static/structural baseline contract.
- A second optional method or extended adapter `DynamicTopology.for_round(..., node_descriptors: Mapping[str, bytes] | None = None) -> TopologySnapshot` computes `adjacency` and `mixing_matrix` from the round's descriptors, while still emitting the exact same `TopologySnapshot` and writing the realized edges to the **Communication Ledger** so every invariant in Section 8 holds unchanged.

---

## 5. Round Semantics

### Synchronous Round Execution
1. **Control-Only Harness:** A lightweight `RoundCoordinator` triggers `round_id = 1..R` and passes `TopologySnapshot` (or per-node neighbor list + round id) to nodes/transport.
   - **Strict Isolation Assertion:** The harness **must never** inspect, hold, or pass `payload_bytes` or `nn.Module` weights. In tests, the harness receives only `(round_id, active_node_ids)` and per-round summary metrics returned *after* the round completes.
2. **Per-Round Lifecycle (Synchronous Barrier):**
   - **Phase A — Pre-training / Post-Consensus Evaluation (Round `r` start or Round `r-1` end):** Evaluate received/consensus model on local test split (and global model on global test if applicable).
   - **Phase B — Local Training:** Each active node trains locally on its `train` split for `E` epochs.
   - **Phase C — Message Exchange:** Each active node sends `Message(sender, receiver, round_id, msg_type, payload_bytes)` to its `out_neighbors` via `Transport`.
   - **Phase D — Deterministic Aggregation:** Each receiving node collects all delivered messages for `round_id`, **sorts them canonically by `msg.sender` (ascending string order)** before summing (`W[dst, src] * vec_src`), and updates its local model.
     - *Why canonical sort:* Floating-point addition is non-associative; sorting by `sender` guarantees `InMemoryPeerTransport` and `GrpcPeerTransport` (where RPCs arrive in arbitrary network order) produce **bitwise-identical** results on CPU. (Existing `FederatedServer.aggregate_responses` already does this at `src/server/server.py:253`.)

---

## 6. Unified Evaluation Protocol

### Single Shared Evaluation Function
All runners/topologies call **one** shared function: `evaluate_round(...)` (replacing scattered evaluation in `src/client/node.py:156-236` and `run_simulation.py:346-384`).

### Three Canonical Metrics
1. **`global_on_global_acc` / `loss`**: Global model (for Star `fedavg`, or optional analytical mean model in DFL—never fed back into DFL nodes) evaluated on the held-out global test set (`get_global_test_loader` in `run_simulation.py:284-289`). `None` for `local_only`.
2. **`global_on_local_acc` / `loss`**: The **pre-local-training** model (i.e., post-aggregation / post-consensus model received at the start of the round, before local SGD) evaluated on each client's private `test` split, averaged across active clients.
3. **`personal_on_local_acc` / `loss`**: The **post-local-training** (and for PFL, post-personalization) model evaluated on each client's private `test` split, averaged across active clients.

### Per-Client Data Split (`train` / `val` / `test`)
- Currently `src/client/config.py:63,535-540` only splits a client partition into `train` and `val` (`val_ratio: 0.2`) and passes `test_loader` (`NOT VERIFIED` in lines 596-653; observed `test_data=test_loader` at `src/client/config.py:654`).
- Under the new contract, each client's private partition is deterministically split (seeded by `partition_seed + client_id`) into disjoint **`train` / `val` / `test`** subsets (e.g., `70% / 10% / 20%`, configurable in `configs/config.yaml`), with `val` reserved for hyperparameter/early-stopping checks and `test` used exclusively by `evaluate_round`.

### Unified Runner vs. Two Runners
- **Decision:** Use **one unified `SimulationRunner`** parameterized by `(Algorithm, Topology, Transport)`.
  - Centralized `fedavg` is modeled on the **Star topology** (`server` node + `client_0..N-1` nodes) using the exact same `Message` envelope, `Transport`, `CommunicationLedger`, and `evaluate_round` function.
  - `local_only` uses an **Empty/Self-Only topology** (`A = I`, `W = I`, zero peer messages sent).
  - `dfedavg` uses a **Fixed Graph topology** (`Complete`, `Ring`, `k_regular`).
- **Justification:** Eliminates duplicated round loops, guarantees identical evaluation timing, and ensures Star `fedavg` vs. Complete-graph `dfedavg` are compared on equal footing.

---

## 7. Single Config Source & Run Manifest

### Single Source of Truth
- `configs/config.yaml` (`configs/config.yaml:1-67`) + explicit CLI flags are the **only** configuration sources.
- **Remove silent overrides:** Delete `BENCHMARK_CONFIGS` (`run_benchmark.py:41-74`) or convert it strictly into an explicit preset file/CLI profile that fails loudly if it conflicts with user-supplied config. No hidden parameter injection.

### Run Manifest (`run_manifest.json`)
Saved automatically at the start of every run in the run's output directory:
```json
{
  "run_id": "2026-12-14_11-45-00_dfedavg",
  "git_commit": "0f50681",
  "git_dirty": true,
  "seed": 42,
  "partition_seed": 42,
  "partition_sha256": "<sha256 of sorted (client_id, sample_indices) across all clients>",
  "resolved_config": { "...": "..." },
  "transport": "in_memory",
  "topology": "complete"
}
```

---

## 8. Invariants, Failure Modes & Mutation Tests

Every test below lives at a public seam (`Topology`, `Transport`, `SimulationRunner`). Each includes a **Mutation Test** (an injected bug that **must** turn the test red).

| ID | Invariant & What It Checks | How It Could Fail | Mutation Test (Injected Bug → Expected Red) |
| :--- | :--- | :--- | :--- |
| **(a)** | **Edge Confinement:** For every round `r`, set of `(sender, receiver)` pairs in `comm_ledger` is a subset of non-zero edges in `topology.for_round(..., r).adjacency`. | Node broadcasts to all nodes or reads a non-neighbor. | **Mutant A:** Node sends/reads from a non-neighbor `node_k` not in `N_in(dst)`. Test fails on ledger edge diff. |
| **(b)** | **Exactly-Once Delivery & Hash Integrity:** Every sent `Message` appears in `comm_ledger` with `delivered=True`, count `== 1`, and `sha256(delivered) == sha256(sent)`. | Dropped message, duplicate delivery, or byte corruption. | **Mutant B1:** Transport drops 1 message. **Mutant B2:** Transport flips 1 byte in `payload_bytes`. Both fail hash/count check. |
| **(c)** | **State Isolation:** Mutating node `i`'s model/tensors after `send()` does not alter what node `j` receives, and node `j`'s state changes *only* via `receive()`. | Shared tensor reference in `InMemoryPeerTransport` or direct attribute read across nodes. | **Mutant C:** `InMemoryPeerTransport` passes raw tensor/object reference instead of `bytes` copy; mutating sender tensor mutates receiver input. Test fails. |
| **(d)** | **Byte Accounting:** Sum of `num_bytes` in `comm_ledger` per `(round_id, sender, receiver)` equals `sum(len(m.payload_bytes))` observed at `Transport`. | Algorithm reports estimated bytes or forgets header/metadata bytes. | **Mutant D:** Hardcode/omit payload size in reporter or skip logging a message. Ledger sum != transport byte counter. |
| **(e)** | **Star FedAvg == Complete-Graph Uniform/Sample-Weighted Averaging:** On CPU with identical initial weights, 1 round of Star `fedavg` equals 1 round of Complete-graph `dfedavg` (all-to-all sample-weighted) within `1e-6`. | Wrong stochasticity convention, missing self-loop, or wrong denominator. | **Mutant E:** Drop self-loop (`W[i, i] = 0`) or swap row/column normalization on asymmetric sample counts. Max parameter diff > `1e-6`. |
| **(f)** | **Determinism:** Two runs with identical `seed`, `partition_seed`, and config produce bitwise-identical `comm_ledger` hashes and final model bytes on CPU. | Unseeded RNG, `set` iteration order, or async race condition in aggregation. | **Mutant F:** Disable canonical `sender` sort in aggregation + randomize delivery order. Final weights/hashes diverge. |
| **(g)** | **Down-Node Exclusion:** When `node_k` is marked down for round `r`, `comm_ledger` has zero sent and zero received messages involving `node_k`, and remaining nodes' weights still sum to `1.0` (renormalized). | Down node still receives broadcast or leaves unnormalized `W` row summing to `< 1`. | **Mutant G:** Include down node in `W` denominator without renormalization (`sum < 1`). Parameter norm shrinks and test fails. |
| **(h)** | **Control-Only Harness:** `RoundCoordinator` never accesses `payload_bytes` or `nn.Module` state. | Harness caches or inspects `weights` directly. | **Mutant H:** Wrap `Message` with a spy/proxy or pass empty stub to harness; test fails if harness reads `payload_bytes`. |

---

## 9. Tiny-World Fixtures (Hand-Computed Expected Values)

Use a 1D linear scalar model `w in R^1` (`bias=False`), 3 nodes (`n0, n1, n2`), deterministic initial weights after local training in Round 1:
- `w0_local = 1.0` (`n_0 = 10` samples)
- `w1_local = 2.0` (`n_1 = 20` samples)
- `w2_local = 5.0` (`n_2 = 30` samples)

### Case 1: `local_only` (Empty Topology, `W = I`)
- Messages sent: `0` (`0` bytes).
- Post-round weights: `w0 = 1.0`, `w1 = 2.0`, `w2 = 5.0`.

### Case 2: `fedavg` (Star Topology, Sample-Weighted)
- Total samples `N = 10 + 20 + 30 = 60`.
- Server aggregates:  
  `w_global = (10/60)*1.0 + (20/60)*2.0 + (30/60)*5.0 = (10 + 40 + 150) / 60 = 200 / 60 = 3.3333333`
- Server broadcasts `w_global` to all 3 clients (`3` uploads + `3` downloads = `6` messages, `6 * 4 = 24` payload bytes).
- Post-round weights: `w0 = w1 = w2 = 3.3333333`.

### Case 3: `dfedavg` on Complete Graph (Uniform Row-Stochastic, `W[i, j] = 1/3`)
- All-to-all directed exchanges (excluding self-sends, `3 * 2 = 6` peer messages, `24` payload bytes).
- Each node computes `(1/3)*(1.0 + 2.0 + 5.0) = 8 / 3 = 2.6666667`.
- Post-round weights: `w0 = w1 = w2 = 2.6666667`.
- *(Note: When `dfedavg` uses `sample_weighted` on Complete Graph, `W[i, j] = n_j / 60`, giving `3.3333333` — identical to Star `fedavg`, directly proving Invariant (e).)*

### Case 4: `dfedavg` on Undirected Ring (`n0 - n1 - n2 - n0` -> here 3-node ring is complete; use **4 nodes** `n0 - n1 - n2 - n3 - n0` with `w = [1.0, 2.0, 5.0, 4.0]`, uniform `W[i, j] = 1/3` for `{left, self, right}`)
- Messages sent: `4 * 2 = 8` peer messages (`32` payload bytes).
- Expected post-round weights:
  - `w0' = (w3 + w0 + w1) / 3 = (4.0 + 1.0 + 2.0) / 3 = 7/3 = 2.3333333`
  - `w1' = (w0 + w1 + w2) / 3 = (1.0 + 2.0 + 5.0) / 3 = 8/3 = 2.6666667`
  - `w2' = (w1 + w2 + w3) / 3 = (2.0 + 5.0 + 4.0) / 3 = 11/3 = 3.6666667`
  - `w3' = (w2 + w3 + w0) / 3 = (5.0 + 4.0 + 1.0) / 3 = 10/3 = 3.3333333`

---

## 10. Golden Master (Pre-Refactor Baseline)

Recorded on commit `0f50681` using current `run_simulation.py` on CPU (`synthetic=True, num_clients=3, rounds=2, epochs=1, device='cpu', seed=42`):

### `fedavg` (`round_history`)
- **Round 1:** `total_samples=96`, `avg_client_loss=4.609`, `global_accuracy=0.0`, `global_on_local_accuracy=1.04`, `mean_local_accuracy=2.08` (`local_pre_agg`), `client_accuracies=[6.25, 0.0, 0.0]`
- **Round 2:** `total_samples=96`, `avg_client_loss=4.5947`, `global_accuracy=0.0`, `global_on_local_accuracy=3.12`, `mean_local_accuracy=3.12` (`local_pre_agg`), `client_accuracies=[3.12, 6.25, 0.0]`

### `local_only` (`round_history`)
- **Round 1:** `total_samples=96`, `avg_client_loss=4.609`, `global_accuracy=null`, `global_on_local_accuracy=null`, `mean_local_accuracy=2.08` (`personalized_pre_agg`), `client_accuracies=[0.0, 6.25, 0.0]`
- **Round 2:** `total_samples=96`, `avg_client_loss=4.5671`, `global_accuracy=null`, `global_on_local_accuracy=null`, `mean_local_accuracy=5.21` (`personalized_pre_agg`), `client_accuracies=[3.12, 0.0, 12.5]`

### Updated Golden Master (After Deterministic `node_id` Ordering Fix)
*Commit `0f50681` recorded `client_accuracies` in `as_completed` arrival order; below are the canonical `node_id`-keyed values verified deterministic across repeat runs (`final_model_weights` SHA-256 and losses unchanged bitwise from `0f50681`):*

- **`fedavg`** (`final_model_weights` SHA-256: `a41e0935606ca6782992effe614056e42a4992653a4605bd225ff047e7658c37`):
  - **Round 1:** `weighted_loss=4.609`, `client_metrics={client_0: 0.0, client_1: 0.0, client_2: 0.0625}` (`client_accuracies=[0.0, 0.0, 6.25]`)
  - **Round 2:** `weighted_loss=4.5947`, `client_metrics={client_0: 0.0312, client_1: 0.0, client_2: 0.0625}` (`client_accuracies=[3.12, 0.0, 6.25]`)
- **`local_only`** (`final_model_weights` SHA-256: `01802e08e827dfeba674451ba4b2ac47fee56375fa56ecab168ac9913592401e`):
  - **Round 1:** `weighted_loss=4.609`, `client_metrics={client_0: 0.0, client_1: 0.0, client_2: 0.0625}` (`client_accuracies=[0.0, 0.0, 6.25]`)
  - **Round 2:** `weighted_loss=4.5671`, `client_metrics={client_0: 0.0312, client_1: 0.0, client_2: 0.125}` (`client_accuracies=[3.12, 0.0, 12.5]`)

*Downstream note: The 5 reported baseline results (`fedavg`, `local_only`, `fedprox`, `dfpl`, `ditto`) are unchanged because `weighted_loss`, `global_test_accuracy`, `mean_local_test_accuracy`, `std_local_test_accuracy`, `"Worst-10%"` (computed as `np.percentile(..., 10)`, i.e., the 10th percentile, to be named `P10` in reports), dispersion boxplots, and comparison curves are all order-independent; only per-client `client_id` labels in old JSON files were permuted.*

*(Note: After the refactor, `local_only` and `fedavg` global/local accuracies will be compared against this baseline; any intentional change from fixing `pre_agg` -> `post_agg` evaluation or optimizer state must be explicitly accounted for.)*

---

## 11. Phasing Plan

### Phase 1: In-Memory Core + Full Invariant & Mutation Suite
1. Implement `Message`, `CommunicationLedger`, `Topology` (`Star`, `Empty`, `Complete`, `Ring`, `KRegular`), and `InMemoryPeerTransport` using TDD (Red -> Green per seam).
2. Implement `SimulationRunner` with `local_only`, `fedavg` (Star), and `dfedavg` (Fixed Graph), unified `evaluate_round`, `train/val/test` split, and `run_manifest.json` (removing `BENCHMARK_CONFIGS` silent overrides).
3. Pass all Tiny-World tests, Invariants (a)–(h), and all Mutation tests.

### Phase 2: gRPC / Docker Adapter + Equivalence Verification
1. Extend `src/transport/federated.proto` with an algorithm-agnostic P2P RPC (`ExchangeMessage(Envelope) returns (Ack)`).
2. Implement `GrpcPeerTransport` behind the exact same `Transport` seam.
3. Run an **In-Memory vs. gRPC Equivalence Test on CPU** for `fedavg` (Star) and `dfedavg` (Ring & Complete): assert identical `comm_ledger` hashes and final model weights within `1e-6` (bitwise-identical with canonical sender sort).
4. Package node entrypoint for Docker / EU SLICES deployment.
