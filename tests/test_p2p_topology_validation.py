"""TDD tests for learning topology validation and connected symmetric random graphs."""

from pathlib import Path

import pytest

from src.p2p.matrix import (
    TopologyMatrix,
    generate_random_fixed_matrix,
    load_matrix,
    validate_learning_topology,
)


def test_random_8_s42_rejected_for_learning() -> None:
    """random_8_s42 (n2, n5 have no in-neighbors; not strongly connected) must be rejected."""
    topo = load_matrix(Path("configs/topologies/random_8_s42.json"))
    with pytest.raises(ValueError) as exc_info:
        validate_learning_topology(topo)
    msg = str(exc_info.value)
    assert "n2" in msg and "n5" in msg
    assert "strongly connected" in msg.lower()


def test_disconnected_undirected_graph_with_in_neighbors_rejected() -> None:
    """Two disconnected components (each degree 1) must fail connectivity check."""
    topo = TopologyMatrix(
        name="two_pairs",
        directed=False,
        seed=1,
        node_ids=("n0", "n1", "n2", "n3"),
        matrix=(
            (0, 1, 0, 0),
            (1, 0, 0, 0),
            (0, 0, 0, 1),
            (0, 0, 1, 0),
        ),
    )
    with pytest.raises(ValueError, match="connected"):
        validate_learning_topology(topo)


def test_valid_learning_topologies_pass() -> None:
    for rel in (
        "configs/topologies/ring_4.json",
        "configs/topologies/ring_4_undirected.json",
        "configs/topologies/complete_4.json",
        "configs/topologies/random_8_sym_s42.json",
    ):
        validate_learning_topology(load_matrix(Path(rel)))


def test_generate_connected_undirected_random_graph_deterministic() -> None:
    topo_a = generate_random_fixed_matrix(
        num_nodes=8,
        out_degree=2,
        seed=42,
        directed=False,
        ensure_connected=True,
    )
    topo_b = generate_random_fixed_matrix(
        num_nodes=8,
        out_degree=2,
        seed=42,
        directed=False,
        ensure_connected=True,
    )
    assert topo_a.matrix == topo_b.matrix
    assert topo_a.directed is False
    assert topo_a.is_symmetric() is True
    validate_learning_topology(topo_a)
    for nid in topo_a.node_ids:
        assert len(topo_a.in_neighbors(nid)) >= 2
