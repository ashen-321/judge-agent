"""Salience (reverse PageRank) unit tests (§5.1a)."""

from __future__ import annotations

import numpy as np
import pytest

from judge.aggregator.salience import (
    SalienceParams,
    adjacency_from_claim_graph,
    salience_reverse_pagerank,
)


@pytest.mark.unit
def test_salience_sums_sensibly_on_3_node_dag() -> None:
    # A chain: conclusion c1 depends on c2, which depends on c3.
    # Edges: (c1, c2), (c2, c3).
    claim_ids = ["c1", "c2", "c3"]
    edges = [("c1", "c2"), ("c2", "c3")]
    adj = adjacency_from_claim_graph(claim_ids, edges)
    alpha = salience_reverse_pagerank(adj, SalienceParams())
    # Mass should be non-negative and finite.
    assert np.all(alpha > 0.0)
    assert np.all(np.isfinite(alpha))
    # Max is 1 after rescale.
    assert alpha.max() == pytest.approx(1.0, rel=1e-9)


@pytest.mark.unit
def test_leaf_conclusion_has_higher_salience_than_orphan() -> None:
    # c1 is the conclusion; c2, c3 depend on nothing (orphans).
    # c1 depends on both c2 and c3 -> c1 receives inbound mass from both.
    claim_ids = ["c1", "c2", "c3"]
    edges = [("c1", "c2"), ("c1", "c3")]
    adj = adjacency_from_claim_graph(claim_ids, edges)
    alpha = salience_reverse_pagerank(adj, SalienceParams(damping=0.85))
    c1, c2, c3 = alpha
    # c1 is the leaf conclusion accumulating mass -> should not be below c2 or c3.
    assert c1 >= max(c2, c3) - 1e-9


@pytest.mark.unit
def test_salience_invariant_under_relabelling() -> None:
    # Same graph, different node order -> same salience values (by identity).
    ids_a = ["a", "b", "c"]
    edges_a = [("a", "b"), ("b", "c")]
    ids_b = ["c", "a", "b"]
    edges_b = [("a", "b"), ("b", "c")]

    a = salience_reverse_pagerank(adjacency_from_claim_graph(ids_a, edges_a))
    b = salience_reverse_pagerank(adjacency_from_claim_graph(ids_b, edges_b))
    # Build id->alpha maps.
    m_a = dict(zip(ids_a, a))
    m_b = dict(zip(ids_b, b))
    for cid in ids_a:
        assert m_a[cid] == pytest.approx(m_b[cid], rel=1e-6)


@pytest.mark.unit
def test_empty_graph_returns_empty() -> None:
    assert salience_reverse_pagerank(np.zeros((0, 0))).shape == (0,)


@pytest.mark.unit
def test_dangling_claims_receive_nonzero_mass() -> None:
    # Single disconnected node.
    adj = np.zeros((3, 3))
    alpha = salience_reverse_pagerank(adj)
    assert np.all(alpha > 0.0)
    # All-equal by symmetry.
    assert np.allclose(alpha, alpha[0], atol=1e-9)
