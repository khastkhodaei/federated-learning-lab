# Phase 1 Plan: P2P Communication Layer

## Goal
Build and verify **only** the peer-to-peer gRPC communication layer across N Dockerized nodes, driven by an adjacency matrix file—with no ML training, no evaluation, and no FL algorithms yet.

## Components
1. **Topology Matrix File (`A[i][j]`)**
   - Input is an `N x N` JSON matrix file where `A[i][j] = 1` **always** means node `i` sends to node `j` (`i -> j`), for both directed and undirected graphs (an undirected graph is simply a symmetric matrix where `A[i][j] == A[j][i]`).
   - A helper script generates fixed matrices (fully connected, ring, or seeded random fixed graph) into this same JSON file format.
2. **Peer gRPC Node Service & Readiness Barrier**
   - Each node runs in its own Docker container, reads its row `A[i][*]` (out-neighbors) and peer address book, and exposes three gRPC endpoints:
     - `Ready()` / readiness check: before Round 1 starts, all `N` nodes must report `"ready"` to the control harness so startup races never cause flaky runs.
     - `StartRound(round_id)` (tiny control signal from the harness; carries no payload).
     - `DeliverMessage(sender, receiver, round_id, payload_bytes)` (peer-to-peer opaque bytes transfer).
   - A `TransportPolicy` hook sits right before sending/receiving (no-op in Phase 1; future home for bandwidth/data limits).
3. **Message Ledger**
   - Every sent and received message is logged to a per-run ledger with: `round`, `sender`, `receiver`, `num_bytes`, and `sha256` of `payload_bytes`.
   - The round harness only checks readiness, sends `StartRound(round_id)`, and collects round completion status + ledger records; it never touches or sees `payload_bytes`.
4. **Docker Compose**
   - A generator/template produces a `docker-compose.yml` launching `N` node containers from the matrix file on an isolated Docker network, plus a control runner container that triggers `R` synchronous rounds.
5. **Tests (with Mutation Check)**
   - **(1) Matrix Edge Confinement:** Every `(sender, receiver)` pair in the ledger has `A[sender][receiver] == 1`.
   - **(2) Exactly-Once & Hash Integrity:** Every expected edge `(i, j)` in round `r` has 1 send record and 1 receive record with matching `num_bytes` and `sha256`.
   - **(3) Seed Determinism:** Running twice with the same seed and matrix produces identical ledger records (same `num_bytes` and `sha256`).
   - **(4) Mutation Test:** A deliberately buggy node that sends to a non-neighbor (`A[i][k] == 0`) causes Test (1) to fail.

---

## 4-Node Directed Ring Example (Round 1)

**Matrix file on disk (`configs/topologies/ring_4.json`):**
`A[i][j] = 1` means node `i` sends to node `j` (`i -> j`).
```json
{
  "name": "ring_4_directed",
  "directed": true,
  "seed": 42,
  "node_ids": ["n0", "n1", "n2", "n3"],
  "matrix": [
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
    [1, 0, 0, 0]
  ]
}
```
Edges: `n0 -> n1`, `n1 -> n2`, `n2 -> n3`, `n3 -> n0`.

**Opaque Payloads (`f"{node_id}:r{round_id}:s{seed}"`, 9 bytes each for `seed=42`):**
- `n0` sends `"n0:r1:s42"` (`sha256`: `074145b96823...`)
- `n1` sends `"n1:r1:s42"` (`sha256`: `ee65152df318...`)
- `n2` sends `"n2:r1:s42"` (`sha256`: `449c9c1fc090...`)
- `n3` sends `"n3:r1:s42"` (`sha256`: `180df42134a6...`)

**Expected Communication Log Table (Round 1):**

| round | sender | receiver | num_bytes | sha256 (prefix) |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `n0` | `n1` | 9 | `074145b96823` |
| 1 | `n1` | `n2` | 9 | `ee65152df318` |
| 1 | `n2` | `n3` | 9 | `449c9c1fc090` |
| 1 | `n3` | `n0` | 9 | `180df42134a6` |
