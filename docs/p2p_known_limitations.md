# P2P Communication Layer: Known Limitations

1. **Blocking `StartRound` RPC Ties Up Server Worker Threads**
   - In `src/p2p/node.py`, `PeerNode.on_start_round` blocks inside the gRPC `StartRound` handler until all `in_neighbors` deliver their round messages (`wait_for_round_messages`).
   - Because each node's gRPC server uses a synchronous `ThreadPoolExecutor` (`max_workers`), `StartRound` consumes 1 worker thread per active round for the entire round duration.
   - If `max_workers <= 1` (or all workers are occupied by blocking RPCs), incoming `DeliverMessage` RPCs cannot execute and the node **deadlocks**.
   - To avoid thread starvation at moderate `N`, `max_workers` defaults dynamically to `max(32, 2 * num_nodes + 8)` (`src/p2p/node.py`). When `max_workers=16` on `N=20`, `DeliverMessage` still completes because `DeliverMessage` itself is non-blocking and queues across the remaining 15 free workers—not because the design is thread-bound-safe at arbitrary concurrency.

2. **Not Suitable for ~400 Nodes Without Redesign**
   - **Thread & Socket Scaling:** At `N ~ 400` (especially on dense/complete graphs with up to `400 * 399 = 159,600` directed edges per round), thread-per-RPC servers plus ephemeral `grpc.insecure_channel` creation per send (`PeerNode._send_to_peer`) will exhaust file descriptors, threads, and OS memory.
   - **Required Redesign for Large Scale (`N >= 100-400`):**
     1. Make `StartRound` **non-blocking** (acknowledge immediately, run send/wait/aggregate in an async task, and expose completion status or callback) so gRPC server workers never block waiting on network peers.
     2. Migrate to **`grpc.aio`** (asyncio event-loop I/O) instead of `ThreadPoolExecutor` threads.
     3. **Pool/reuse** persistent gRPC channels to neighbors instead of opening/closing a channel on every message.

3. **Single-Host Docker Timings Are Sanity Checks Only**
   - Timings measured across containers on a single Docker bridge network without `TransportPolicy` bandwidth/latency shaping measure local IPC/serialization overhead, not realistic WAN/edge performance.
