"""Unit tests for Phase III — global efficiency + resilience under ablation.

Protects the locked design decision (``docs/Tracker.md`` §8): the resilience
metric is **global efficiency**, which must stay *finite* when the graph
disconnects. Also checks the targeted-vs-random sanity property from
``docs/Evaluation.md``.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import networkx as nx
import pytest

from src.pipeline.p3_analysis.criticality import (
    annotate_criticality,
    annotate_cut_structure,
    compute_betweenness,
    rank_table,
)
from src.pipeline.p3_analysis.resilience import (
    AUTO_EFFICIENCY_SAMPLES,
    EFFICIENCY_SEED,
    RANDOM_REMOVAL_SEED,
    ablation_curve,
    efficiency_sampling_policy,
    global_efficiency,
    resilience_index,
)


def _path3() -> nx.Graph:
    """Path 0—1—2 with unit-length edges."""
    g = nx.Graph()
    g.add_edge(0, 1, length_m=1.0)
    g.add_edge(1, 2, length_m=1.0)
    return g


def _barbell() -> nx.Graph:
    """Two triangles {0,1,2} and {3,4,5} joined by a single bridge edge 2—3.

    Nodes 2 and 3 are the chokepoints; node 0 is peripheral.
    """
    g = nx.Graph()
    for a, b in [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]:
        g.add_edge(a, b, length_m=1.0)
    g.add_edge(2, 3, length_m=1.0)  # the lone bridge
    return g


# --------------------------------------------------------------------------- #
# global efficiency
# --------------------------------------------------------------------------- #
def test_global_efficiency_known_value():
    # ordered pairs: (0,1),(1,0),(1,2),(2,1) at d=1 → 4·1; (0,2),(2,0) at d=2 → 2·0.5
    # sum = 4 + 1 = 5; normalised by N(N-1)=6 → 5/6
    assert global_efficiency(_path3()) == pytest.approx(5.0 / 6.0)


def test_global_efficiency_tiny_graphs():
    assert global_efficiency(nx.Graph()) == 0.0
    g = nx.Graph()
    g.add_node(0)
    assert global_efficiency(g) == 0.0


def test_global_efficiency_k_sample():
    g = _barbell()
    exact = global_efficiency(g)
    # k >= N falls back to exact
    assert global_efficiency(g, k=g.number_of_nodes()) == pytest.approx(exact)
    # k < N gives a finite, positive estimate (won't be identical to exact)
    est = global_efficiency(g, k=3, seed=1)
    assert math.isfinite(est) and est > 0


def test_global_efficiency_rejects_nonpositive_k():
    # k <= 0 would make the sample empty and the normaliser 0 → guard it
    for bad in (0, -1):
        with pytest.raises(ValueError):
            global_efficiency(_barbell(), k=bad)


def test_global_efficiency_finite_when_disconnected():
    """The whole reason we use this metric: no division by infinity."""
    g = nx.Graph()
    g.add_node(0)
    g.add_node(1)  # two nodes, no edge → unreachable pair
    eff = global_efficiency(g)
    assert eff == 0.0
    assert math.isfinite(eff)


# --------------------------------------------------------------------------- #
# resilience index
# --------------------------------------------------------------------------- #
def test_resilience_index_finite_after_split():
    """Removing the middle of a path splits it; RI must stay finite."""
    result = resilience_index(_path3(), removed_nodes=[1])
    assert math.isfinite(result["resilience_index"])
    assert result["resilience_index"] == 0.0  # 0 and 2 now have no path
    assert result["perturbed_efficiency"] == 0.0


def test_resilience_index_unchanged_input_graph():
    g = _path3()
    n_before = g.number_of_nodes()
    resilience_index(g, removed_nodes=[1])
    assert g.number_of_nodes() == n_before  # operated on a copy


def test_resilience_index_uses_baseline_node_universe():
    g = nx.Graph()
    g.add_edge(0, 1, length_m=1.0)
    g.add_node(2)  # removing this isolate used to shrink N and produce RI=3
    result = resilience_index(g, removed_nodes=[2])
    assert result["resilience_index"] == pytest.approx(1.0)
    assert result["efficiency_loss_pct"] == pytest.approx(0.0)
    assert "travel_time_delta_pct" not in result
    assert 0.0 <= result["resilience_index"] <= 1.0


def test_sampled_resilience_uses_comparable_sources():
    g = nx.path_graph(12)
    nx.set_edge_attributes(g, 1.0, "length_m")
    base = global_efficiency(g, k=4)

    result = resilience_index(g, [6], baseline_efficiency=base, k=4)

    assert result["baseline_efficiency"] == base
    assert 0.0 <= result["resilience_index"] <= 1.0


def test_targeted_removal_hurts_more_than_peripheral():
    """Removing a high-betweenness chokepoint must drop resilience further than
    removing a peripheral node — the betweenness sanity check."""
    g = _barbell()
    bc = compute_betweenness(g)
    chokepoint = max(bc, key=bc.get)            # node 2 or 3 (the bridge)
    peripheral = min(bc, key=bc.get)            # a triangle corner

    ri_choke = resilience_index(g, [chokepoint])["resilience_index"]
    ri_periph = resilience_index(g, [peripheral])["resilience_index"]

    assert ri_choke < ri_periph  # the chokepoint matters more


def test_largest_cc_fraction_reported():
    g = _barbell()
    bc = compute_betweenness(g)
    chokepoint = max(bc, key=bc.get)
    result = resilience_index(g, [chokepoint])
    # failed node remains an isolate in the baseline universe: largest CC = 3/6
    assert result["largest_cc_fraction"] == pytest.approx(3 / 6)
    # Of the five still-active nodes, three remain mutually connected.
    assert result["active_largest_cc_fraction"] == pytest.approx(3 / 5)


def test_resilience_rejects_duplicate_or_unknown_removals():
    graph = _path3()
    with pytest.raises(ValueError, match="duplicate"):
        resilience_index(graph, [1, 1])
    with pytest.raises(ValueError, match="unknown"):
        resilience_index(graph, [99])


def test_efficiency_sampling_policy_is_disclosed_and_overridable():
    small = nx.path_graph(256)
    large = nx.path_graph(300)

    assert efficiency_sampling_policy(small) == {
        "method": "exact", "k": None, "seed": 42, "active_nodes": 256,
    }
    assert efficiency_sampling_policy(large) == {
        "method": "sampled", "k": 256, "seed": 42, "active_nodes": 300,
    }
    assert efficiency_sampling_policy(large, exact=True)["method"] == "exact"


def test_sampled_ri_stays_within_preregistered_error_budget():
    from src.pipeline.p2_graph.graph_io import load_geojson_graph

    def sequences(graph):
        nodes = sorted(graph, key=lambda node: (type(node).__name__, repr(node)))
        targeted = sorted(
            nodes,
            key=lambda node: float(graph.nodes[node].get("betweenness", 0.0)),
            reverse=True,
        )[:25]
        random_order = nodes[:]
        random.Random(RANDOM_REMOVAL_SEED).shuffle(random_order)
        return targeted, random_order[:25]

    def max_error(graph, sequence):
        exact = ablation_curve(graph, sequence=sequence)
        sampled = ablation_curve(
            graph,
            sequence=sequence,
            k=AUTO_EFFICIENCY_SAMPLES,
            source_seed=EFFICIENCY_SEED,
        )
        return max(
            abs(left.resilience_index - right.resilience_index)
            for left, right in zip(exact, sampled)
        )

    sample = load_geojson_graph(
        Path(__file__).parents[1] / "data/sample/panaji_demo_graph.geojson"
    )
    for sequence in sequences(sample):
        assert max_error(sample, sequence) <= 0.02

    grid = nx.convert_node_labels_to_integers(nx.grid_2d_graph(17, 17))
    nx.set_edge_attributes(grid, 1.0, "length_m")
    for sequence in sequences(grid):
        assert max_error(grid, sequence) <= 0.02


def test_random_removal_and_efficiency_source_seeds_are_independent(monkeypatch):
    sampled_sources = []
    real = global_efficiency

    def spy(graph, weight="length_m", k=None, seed=42, sources=None):
        if sources is not None:
            sampled_sources.append(tuple(sources))
        return real(graph, weight, k=k, seed=seed, sources=sources)

    monkeypatch.setattr("src.pipeline.p3_analysis.resilience.global_efficiency", spy)
    graph = nx.path_graph(12)
    nx.set_edge_attributes(graph, 1.0, "length_m")
    ablation_curve(
        graph,
        order="random",
        steps=2,
        k=4,
        seed=RANDOM_REMOVAL_SEED,
        source_seed=EFFICIENCY_SEED,
    )

    stable_nodes = sorted(graph, key=lambda node: (type(node).__name__, repr(node)))
    expected = random.Random(EFFICIENCY_SEED).sample(stable_nodes, 4)
    assert sampled_sources and sampled_sources[0] == tuple(expected)


def test_sampled_ablation_reuses_fixed_sources(monkeypatch):
    calls = []
    real = global_efficiency

    def spy(graph, weight="length_m", k=None, seed=42, sources=None):
        calls.append(None if sources is None else tuple(sources))
        return real(graph, weight, k=k, seed=seed, sources=sources)

    monkeypatch.setattr("src.pipeline.p3_analysis.resilience.global_efficiency", spy)
    g = nx.path_graph(8)
    nx.set_edge_attributes(g, 1.0, "length_m")
    ablation_curve(g, sequence=[7, 6], k=3, seed=9)
    assert calls[0] is not None
    assert calls[0] == calls[1] == calls[2]


def test_ablation_curve_preserves_baseline_node_universe():
    g = nx.Graph()
    g.add_edge(0, 1, length_m=1.0)
    g.add_nodes_from([2, 3])

    curve = ablation_curve(g, sequence=[3, 2, 0])

    assert [point.resilience_index for point in curve] == pytest.approx(
        [1.0, 1.0, 1.0, 0.0]
    )
    assert all(math.isfinite(point.resilience_index) for point in curve)
    assert all(0.0 <= point.resilience_index <= 1.0 for point in curve)
    assert [point.largest_cc_fraction for point in curve] == pytest.approx(
        [0.5, 0.5, 0.5, 0.25]
    )
    assert [point.active_largest_cc_fraction for point in curve] == pytest.approx(
        [0.5, 2 / 3, 1.0, 1.0]
    )


def test_ablation_curve_rejects_invalid_removal_requests():
    graph = _path3()
    with pytest.raises(ValueError, match="duplicate"):
        ablation_curve(graph, sequence=[1, 1])
    with pytest.raises(ValueError, match="unknown"):
        ablation_curve(graph, sequence=[99])
    with pytest.raises(ValueError, match="steps"):
        ablation_curve(graph, sequence=[1], steps=-1)


def test_targeted_ablation_requires_betweenness():
    """A 'targeted' curve with no betweenness must fail loudly, not silently."""
    with pytest.raises(ValueError):
        ablation_curve(_barbell(), order="targeted", betweenness=None)


# --------------------------------------------------------------------------- #
# critical_fraction semantics
# --------------------------------------------------------------------------- #
def test_critical_fraction_zero_flags_none():
    g = _barbell()
    annotate_criticality(g, critical_fraction=0.0)
    assert not any(d["is_critical"] for _, d in g.nodes(data=True))


def test_critical_fraction_positive_flags_at_least_one():
    g = _barbell()
    annotate_criticality(g, critical_fraction=0.10)  # 0.10·6 rounds to 1
    assert sum(d["is_critical"] for _, d in g.nodes(data=True)) >= 1


def test_critical_fraction_out_of_range_raises():
    with pytest.raises(ValueError):
        annotate_criticality(_barbell(), critical_fraction=1.5)


# --------------------------------------------------------------------------- #
# S8 — articulation points & bridge edges
# --------------------------------------------------------------------------- #
def test_cut_structure_finds_articulation_and_bridge():
    g = _barbell()                       # two triangles joined by the single edge 2—3
    counts = annotate_cut_structure(g)
    assert counts["n_articulation"] == 2 and counts["n_bridges"] == 1
    assert g.nodes[2]["is_articulation"] and g.nodes[3]["is_articulation"]
    assert not g.nodes[0]["is_articulation"]      # a triangle corner is not a cut node
    assert g.edges[2, 3]["is_bridge"] is True     # the lone bridge edge
    assert g.edges[0, 1]["is_bridge"] is False    # a cycle edge is not a bridge


def test_cut_structure_none_in_a_cycle():
    g = nx.Graph()
    for a, b in [(0, 1), (1, 2), (0, 2)]:        # a triangle has no cut node/edge
        g.add_edge(a, b, length_m=1.0)
    counts = annotate_cut_structure(g)
    assert counts["n_articulation"] == 0 and counts["n_bridges"] == 0


def test_cut_structure_handles_disconnected():
    g = _barbell()
    g.add_edge(10, 11, length_m=1.0)             # a separate 2-node component (its edge is a bridge)
    counts = annotate_cut_structure(g)
    assert counts["n_bridges"] == 2              # 2—3 plus the isolated 10—11


def test_rank_table_includes_is_articulation():
    g = _barbell()
    for n in g.nodes:                            # rank_table needs coords
        g.nodes[n]["x"], g.nodes[n]["y"] = float(n), 0.0
    bc = compute_betweenness(g)
    annotate_criticality(g)
    annotate_cut_structure(g)
    rows = rank_table(g, bc)
    assert "is_articulation" in rows[0]
    assert sum(r["is_articulation"] for r in rows) == 2


# --------------------------------------------------------------------------- #
# S9 — betweenness caching + k-sample benchmark
# --------------------------------------------------------------------------- #
def test_betweenness_cache_memoizes_and_matches_direct():
    from src.pipeline.p3_analysis.criticality import BetweennessCache

    g = _barbell()
    cache = BetweennessCache()
    first = cache.get(g)
    assert len(cache) == 1
    second = cache.get(g)            # same graph → cache hit, no new entry
    assert len(cache) == 1
    assert first == second == compute_betweenness(g)   # exact, not approximate


def test_betweenness_cache_distinguishes_graphs():
    from src.pipeline.p3_analysis.criticality import BetweennessCache

    g = _barbell()
    cache = BetweennessCache()
    cache.get(g)
    g2 = g.copy()
    g2.remove_edge(2, 3)             # different structure → different fingerprint
    cache.get(g2)
    assert len(cache) == 2


def test_benchmark_betweenness_tracks_exact_ranking():
    import networkx as nx

    from src.pipeline.p3_analysis.criticality import benchmark_betweenness

    g = nx.convert_node_labels_to_integers(nx.grid_2d_graph(15, 15))
    for u, v in g.edges:
        g.edges[u, v]["length_m"] = 1.0
    result = benchmark_betweenness(g, k=40)
    assert set(result) >= {"speedup", "spearman", "exact_s", "ksample_s"}
    assert result["spearman"] >= 0.8   # k-sample preserves the criticality ranking


def _grid_with_pendant():
    """7x7 unit grid plus a three-junction pendant hung off corner 0 via 100.

    The grid centre (node 24) has the highest betweenness, but the grid has
    detours around it; failing corner 0 cuts the pendant off and costs more."""
    import networkx as nx

    graph = nx.MultiGraph()
    for i in range(7):
        for j in range(7):
            node = i * 7 + j
            if j < 6:
                graph.add_edge(node, node + 1, length_m=1.0)
            if i < 6:
                graph.add_edge(node, node + 7, length_m=1.0)
    for u, v in ((0, 100), (100, 101), (100, 102)):
        graph.add_edge(u, v, length_m=1.0)
    return graph


def test_worst_single_failure_is_not_the_top_betweenness_junction():
    import networkx as nx

    from src.pipeline.p3_analysis.resilience import resilience_index, worst_single_failure

    graph = _grid_with_pendant()
    betweenness = nx.betweenness_centrality(nx.Graph(graph), weight="length_m")
    top = max(betweenness, key=betweenness.get)
    worst = worst_single_failure(graph)
    top_loss = 1 - resilience_index(graph, [top])["resilience_index"]
    assert top == 24 and worst["node"] == 0
    assert worst["exhaustive"] and worst["checked"] == graph.number_of_nodes()
    assert worst["loss"] > top_loss
    assert worst["loss"] == pytest.approx(1 - resilience_index(graph, [0])["resilience_index"])


def test_bounded_worst_single_failure_checks_only_candidates():
    from src.pipeline.p3_analysis.resilience import worst_single_failure

    bounded = worst_single_failure(_grid_with_pendant(), candidates=[24, 25])
    assert bounded["node"] in {24, 25} and bounded["checked"] == 2
    assert not bounded["exhaustive"]


def test_sampled_worst_single_failure_matches_the_simulator_policy():
    from src.pipeline.p3_analysis.resilience import resilience_index, worst_single_failure

    graph = _grid_with_pendant()
    worst = worst_single_failure(graph, k=20, seed=7)
    expected = resilience_index(graph, [worst["node"]], k=20, seed=7)["resilience_index"]
    assert worst["resilience_index"] == pytest.approx(expected)
