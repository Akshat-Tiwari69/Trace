"""Unit tests for S7 APLS topology validation (offline, synthetic graphs)."""

from __future__ import annotations

import random

import networkx as nx
import pytest

from src.pipeline.p3_analysis.apls import _apls_oneway, _densify, apls

SPACING_DEG = 0.001          # ~111 m at the equator
SEG_M = SPACING_DEG * 111_320.0


def _line_graph(n: int = 5) -> nx.Graph:
    """A straight chain 0—1—…—(n-1) with lon/lat coords + metric lengths."""
    g = nx.Graph()
    for i in range(n):
        g.add_node(i, x=73.82 + i * SPACING_DEG, y=15.49)
    for i in range(n - 1):
        g.add_edge(i, i + 1, length_m=SEG_M)
    return g


def test_apls_identical_is_one():
    g = _line_graph()
    result = apls(g, g.copy(), coordinate_system="geographic", n_samples=50, tol_m=20.0)
    assert result["apls"] == pytest.approx(1.0, abs=1e-9)


def test_apls_drops_when_proposal_breaks_a_path():
    gt = _line_graph(5)
    prop = gt.copy()
    prop.remove_edge(2, 3)               # split the chain → some pairs unrouteable
    result = apls(gt, prop, coordinate_system="geographic", n_samples=300, tol_m=20.0)
    assert result["apls"] < 1.0


def test_apls_zero_without_correspondence():
    gt = _line_graph(4)
    prop = _line_graph(4)
    for n in prop.nodes:                 # move the proposal ~100 km away
        prop.nodes[n]["x"] += 1.0
    result = apls(gt, prop, coordinate_system="geographic", n_samples=50, tol_m=20.0)
    assert result["apls"] == 0.0         # nothing snaps within tolerance


def test_apls_detour_scores_between_zero_and_one():
    """A proposal that reroutes longer than truth scores a partial penalty."""
    gt = _line_graph(3)                  # 0—1—2, direct
    prop = _line_graph(3)
    # make the 1—2 leg much longer in the proposal (a detour), keep it routable
    prop.edges[1, 2]["length_m"] = SEG_M * 5
    result = apls(gt, prop, coordinate_system="geographic", n_samples=200, tol_m=20.0)
    assert 0.0 < result["apls"] < 1.0


def test_apls_penalizes_fragmented_identical_graph():
    g = nx.Graph()
    for i in range(20):
        g.add_node(i, x=73.82 + i * SPACING_DEG, y=15.49)
    g.add_edge(0, 1, length_m=SEG_M)
    result = apls(
        g, g.copy(), coordinate_system="geographic", n_samples=5000, interval_m=1000.0
    )
    assert result["apls"] < 0.05
    assert result["reachable_pair_fraction_gt"] == pytest.approx(2 / (20 * 19), abs=1e-4)


def test_densify_follows_curved_edge_geometry():
    g = nx.Graph()
    g.add_node(0, x=0.0, y=0.0)
    g.add_node(1, x=0.002, y=0.0)
    g.add_edge(0, 1, length_m=200.0,
               geometry=[[0.0, 0.0], [0.001, 0.001], [0.002, 0.0]])
    dense = _densify(g, interval_m=100.0)
    inserted = [d for n, d in dense.nodes(data=True) if n not in (0, 1)]
    assert len(inserted) == 1
    assert inserted[0]["x"] == pytest.approx(0.001)
    assert inserted[0]["y"] == pytest.approx(0.001)


def test_apls_oneway_reuses_shortest_paths_by_source(monkeypatch):
    graph = _line_graph(20)
    snap = {node: node for node in graph}
    seed, n_samples = 42, 100
    rng = random.Random(seed)
    pairs = [rng.sample(list(graph), 2) for _ in range(n_samples)]
    expected_calls = 2 * len({a for a, _ in pairs})

    original = nx.single_source_dijkstra_path_length
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(nx, "single_source_dijkstra_path_length", counted)

    assert _apls_oneway(graph, graph, snap, n_samples, "length_m", seed) == (1.0, 1.0)
    assert calls == expected_calls


def test_apls_empty_proposal_is_explicit_zero_result():
    result = apls(
        _line_graph(), nx.Graph(), coordinate_system="geographic", n_samples=20
    )
    assert result["apls"] == result["apls_gt_to_prop"] == 0.0
    assert result["apls_prop_to_gt"] == 0.0
    assert result["reachable_pair_fraction_prop"] == 0.0
    assert result["coordinate_system"] == "geographic"


def test_apls_projected_coordinates_are_not_reprojected_or_guessed():
    gt = nx.path_graph(2)
    prop = nx.path_graph(2)
    for graph, offset in ((gt, 0.0), (prop, 0.001)):
        graph.nodes[0].update(x=offset, y=0.0)
        graph.nodes[1].update(x=10.0 + offset, y=0.0)
        graph.edges[0, 1]["length_m"] = 10.0

    projected = apls(
        gt, prop, coordinate_system="projected", n_samples=20, tol_m=1.0, interval_m=100.0
    )
    geographic = apls(
        gt, prop, coordinate_system="geographic", n_samples=20, tol_m=1.0, interval_m=100.0
    )
    assert projected["apls"] == 1.0
    assert geographic["apls"] == 0.0


def test_apls_rejects_implicit_or_invalid_coordinate_mode():
    with pytest.raises(TypeError):
        apls(_line_graph(), _line_graph())
    with pytest.raises(ValueError, match="coordinate_system"):
        apls(_line_graph(), _line_graph(), coordinate_system="guess")
    for tol_m in (0.0, float("nan")):
        with pytest.raises(ValueError, match="tol_m"):
            apls(
                _line_graph(), _line_graph(),
                coordinate_system="geographic", tol_m=tol_m,
            )


def test_routable_apls_ignores_pairs_the_truth_cannot_route():
    """A fragmented truth matched exactly is a perfect answer; a broken real route is not."""
    gt = _line_graph(8)
    gt.remove_edge(3, 4)                 # the truth itself is in two pieces
    kwargs = dict(coordinate_system="geographic", n_samples=400, tol_m=20.0)
    same = apls(gt, gt.copy(), **kwargs)
    assert same["apls"] < 0.7 and same["apls_routable"] == pytest.approx(1.0)

    broken = gt.copy()
    broken.remove_edge(1, 2)
    assert apls(gt, broken, **kwargs)["apls_routable"] < 0.9


def test_routable_apls_does_not_reward_a_tiny_connected_proposal():
    gt = _line_graph(20)
    prop = gt.copy()
    prop.remove_edges_from([(i, i + 1) for i in range(2, 19)])
    result = apls(gt, prop, coordinate_system="geographic", n_samples=400, tol_m=20.0)
    assert result["apls_routable"] < 0.1
