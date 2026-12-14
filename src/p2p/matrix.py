"""Adjacency matrix loader and deterministic fixed-graph generators.

Convention:
    A[i][j] == 1 ALWAYS means node i sends to node j (i -> j),
    for both directed and undirected graphs (undirected = symmetric matrix).
"""

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any


@dataclass(frozen=True)
class TopologyMatrix:
    """Validated N x N adjacency matrix defining directed send edges."""

    name: str
    directed: bool
    seed: int
    node_ids: tuple[str, ...]
    matrix: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        n = len(self.node_ids)
        if n == 0:
            raise ValueError("TopologyMatrix must contain at least one node.")
        if len(set(self.node_ids)) != n:
            raise ValueError("node_ids must be unique.")
        if len(self.matrix) != n:
            raise ValueError(
                f"Matrix row count ({len(self.matrix)}) must equal len(node_ids) ({n})."
            )
        for row_idx, row in enumerate(self.matrix):
            if len(row) != n:
                raise ValueError(
                    f"Matrix row {row_idx} length ({len(row)}) must equal {n}."
                )
            for col_idx, val in enumerate(row):
                if val not in (0, 1):
                    raise ValueError(
                        f"Matrix entries must be 0 or 1, got {val} at [{row_idx}][{col_idx}]."
                    )
        if not self.directed and not self.is_symmetric():
            raise ValueError(
                "Undirected topology matrix must be symmetric (A[i][j] == A[j][i])."
            )

    @property
    def num_nodes(self) -> int:
        return len(self.node_ids)

    def _index_map(self) -> dict[str, int]:
        return {nid: idx for idx, nid in enumerate(self.node_ids)}

    def is_symmetric(self) -> bool:
        n = self.num_nodes
        return all(
            self.matrix[i][j] == self.matrix[j][i]
            for i in range(n)
            for j in range(i + 1, n)
        )

    def out_neighbors(self, node_id: str) -> tuple[str, ...]:
        """Returns canonical tuple of receivers j where A[node_id][j] == 1."""
        idx_map = self._index_map()
        if node_id not in idx_map:
            raise KeyError(f"Unknown node_id '{node_id}'.")
        row = self.matrix[idx_map[node_id]]
        return tuple(
            self.node_ids[j] for j, val in enumerate(row) if val == 1
        )

    def in_neighbors(self, node_id: str) -> tuple[str, ...]:
        """Returns canonical tuple of senders i where A[i][node_id] == 1."""
        idx_map = self._index_map()
        if node_id not in idx_map:
            raise KeyError(f"Unknown node_id '{node_id}'.")
        col_idx = idx_map[node_id]
        return tuple(
            self.node_ids[i] for i in range(self.num_nodes) if self.matrix[i][col_idx] == 1
        )

    def has_edge(self, sender: str, receiver: str) -> bool:
        idx_map = self._index_map()
        if sender not in idx_map or receiver not in idx_map:
            return False
        return self.matrix[idx_map[sender]][idx_map[receiver]] == 1

    def expected_edges(self) -> tuple[tuple[str, str], ...]:
        edges: list[tuple[str, str]] = []
        for i, src in enumerate(self.node_ids):
            for j, dst in enumerate(self.node_ids):
                if self.matrix[i][j] == 1:
                    edges.append((src, dst))
        return tuple(edges)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "directed": self.directed,
            "seed": self.seed,
            "node_ids": list(self.node_ids),
            "matrix": [list(row) for row in self.matrix],
        }


def load_matrix(path: str | Path) -> TopologyMatrix:
    """Loads and validates a TopologyMatrix from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    node_ids = tuple(str(x) for x in raw["node_ids"])
    matrix = tuple(tuple(int(v) for v in row) for row in raw["matrix"])
    return TopologyMatrix(
        name=str(raw.get("name", Path(path).stem)),
        directed=bool(raw.get("directed", True)),
        seed=int(raw.get("seed", 42)),
        node_ids=node_ids,
        matrix=matrix,
    )


def save_matrix(topology: TopologyMatrix, path: str | Path) -> Path:
    """Persists a TopologyMatrix to JSON on disk."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(topology.to_dict(), f, indent=2)
    return dest


def _default_node_ids(num_nodes: int) -> tuple[str, ...]:
    if num_nodes < 1:
        raise ValueError(f"num_nodes must be >= 1, got {num_nodes}.")
    return tuple(f"n{i}" for i in range(num_nodes))


def generate_ring_matrix(
    num_nodes: int,
    directed: bool = True,
    seed: int = 42,
    name: str | None = None,
) -> TopologyMatrix:
    """Builds a ring adjacency matrix where A[i][j]=1 means i sends to j."""
    node_ids = _default_node_ids(num_nodes)
    rows = [[0] * num_nodes for _ in range(num_nodes)]
    if num_nodes > 1:
        for i in range(num_nodes):
            nxt = (i + 1) % num_nodes
            rows[i][nxt] = 1
            if not directed:
                rows[nxt][i] = 1
    return TopologyMatrix(
        name=name or f"ring_{num_nodes}_{'directed' if directed else 'undirected'}",
        directed=directed,
        seed=seed,
        node_ids=node_ids,
        matrix=tuple(tuple(r) for r in rows),
    )


def generate_fully_connected_matrix(
    num_nodes: int,
    seed: int = 42,
    name: str | None = None,
) -> TopologyMatrix:
    """Builds a symmetric complete-graph matrix (excluding self-loops)."""
    node_ids = _default_node_ids(num_nodes)
    rows = [
        [1 if i != j else 0 for j in range(num_nodes)]
        for i in range(num_nodes)
    ]
    return TopologyMatrix(
        name=name or f"fully_connected_{num_nodes}",
        directed=False,
        seed=seed,
        node_ids=node_ids,
        matrix=tuple(tuple(r) for r in rows),
    )


def _bfs_reachable(adjacency: tuple[tuple[int, ...], ...], start: int, reverse: bool = False) -> set[int]:
    n = len(adjacency)
    visited = {start}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        for nxt in range(n):
            has_edge = adjacency[nxt][cur] == 1 if reverse else adjacency[cur][nxt] == 1
            if has_edge and nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return visited


def validate_learning_topology(topology: TopologyMatrix) -> None:
    """Validates a topology for learning experiments.

    Requires:
        (a) strongly connected (if directed) or connected (if undirected), and
        (b) every node has at least one in-neighbor.

    Raises:
        ValueError: With exact node/connectivity details if invalid.
    """
    n = topology.num_nodes
    if n < 2:
        raise ValueError(
            f"Topology '{topology.name}' has {n} node(s); learning requires at least 2 nodes."
        )

    errors: list[str] = []
    zero_in = [nid for nid in topology.node_ids if not topology.in_neighbors(nid)]
    if zero_in:
        errors.append(f"node(s) with zero in-neighbors: {zero_in}")

    forward = _bfs_reachable(topology.matrix, start=0, reverse=False)
    if topology.directed:
        backward = _bfs_reachable(topology.matrix, start=0, reverse=True)
        if len(forward) != n or len(backward) != n:
            unreachable_from_0 = [
                topology.node_ids[i] for i in range(n) if i not in forward
            ]
            cannot_reach_0 = [
                topology.node_ids[i] for i in range(n) if i not in backward
            ]
            errors.append(
                "graph is not strongly connected "
                f"(unreachable_from_n0={unreachable_from_0}, cannot_reach_n0={cannot_reach_0})"
            )
    else:
        if not topology.is_symmetric():
            errors.append("undirected graph matrix is not symmetric")
        if len(forward) != n:
            unreachable = [topology.node_ids[i] for i in range(n) if i not in forward]
            errors.append(f"undirected graph is not connected (unreachable={unreachable})")

    if errors:
        raise ValueError(
            f"Invalid learning topology '{topology.name}': " + "; ".join(errors)
        )


def generate_random_fixed_matrix(
    num_nodes: int,
    out_degree: int = 2,
    seed: int = 42,
    directed: bool = True,
    ensure_connected: bool = False,
    name: str | None = None,
) -> TopologyMatrix:
    """Builds a deterministic fixed random graph matrix from seed.

    When ``ensure_connected=True``, guarantees strong connectivity (directed) or
    connectivity (undirected) and at least one in-neighbor per node.
    """
    if out_degree < 0:
        raise ValueError(f"out_degree must be >= 0, got {out_degree}.")
    node_ids = _default_node_ids(num_nodes)
    rows = [[0] * num_nodes for _ in range(num_nodes)]

    if num_nodes > 1 and out_degree > 0:
        eff_deg = min(out_degree, num_nodes - 1)
        rng = random.Random(seed)

        if ensure_connected:
            perm = list(range(num_nodes))
            rng.shuffle(perm)
            if directed or eff_deg >= 2:
                for idx in range(num_nodes):
                    u, v = perm[idx], perm[(idx + 1) % num_nodes]
                    rows[u][v] = 1
                    if not directed:
                        rows[v][u] = 1
            else:
                for idx in range(num_nodes - 1):
                    u, v = perm[idx], perm[idx + 1]
                    rows[u][v] = 1
                    rows[v][u] = 1

            for i in range(num_nodes):
                while sum(rows[i]) < eff_deg:
                    underfull = [
                        j for j in range(num_nodes)
                        if j != i and rows[i][j] == 0 and sum(rows[j]) < eff_deg
                    ]
                    candidates = underfull or [
                        j for j in range(num_nodes) if j != i and rows[i][j] == 0
                    ]
                    if not candidates:
                        break
                    j = rng.choice(candidates)
                    rows[i][j] = 1
                    if not directed:
                        rows[j][i] = 1
        else:
            for i in range(num_nodes):
                candidates = [j for j in range(num_nodes) if j != i]
                chosen = rng.sample(candidates, eff_deg)
                for j in chosen:
                    rows[i][j] = 1
                    if not directed:
                        rows[j][i] = 1

    default_kind = "random_sym" if (not directed and ensure_connected) else "random_fixed"
    topo = TopologyMatrix(
        name=name or f"{default_kind}_{num_nodes}_deg{out_degree}_s{seed}",
        directed=directed,
        seed=seed,
        node_ids=node_ids,
        matrix=tuple(tuple(r) for r in rows),
    )
    if ensure_connected:
        validate_learning_topology(topo)
    return topo
