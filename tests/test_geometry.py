"""A(r) distance (plan 4-4): inside / outside / arc / edge / vertex / degenerate cases."""

import numpy as np
import pytest

from gk_sweeper.geometry import dist_to_A, point_in_triangle

POST = 3.66
R = 6.0


def _sample_A(r, radius=R, n=4000):
    """Dense points of A(r): triangle edges and circle points, filtered into A."""
    p1, p2 = np.array([0.0, -POST]), np.array([0.0, POST])
    r = np.asarray(r, float)
    t = np.linspace(0, 1, n)[:, None]
    pts = [r + t * (p1 - r), r + t * (p2 - r), p1 + t * (p2 - p1)]
    th = np.linspace(-np.pi, np.pi, 8 * n)
    circ = radius * np.stack([np.cos(th), np.sin(th)], 1)
    pts = np.concatenate(pts + [circ])
    in_tri = point_in_triangle(pts[:, 0], pts[:, 1], r[0], r[1], 0, -POST, 0, POST, tol=1e-7)
    on_edges = np.zeros(len(pts), bool)
    on_edges[: 3 * n] = True
    keep = (np.hypot(pts[:, 0], pts[:, 1]) <= radius + 1e-9) & (in_tri | on_edges)
    return pts[keep]


def _brute(g, r, radius=R):
    a = _sample_A(r, radius)
    return np.min(np.hypot(a[:, 0] - g[0], a[:, 1] - g[1]))


def test_inside_is_zero():
    r = np.array([30.0, 0.0])
    for g in [(0.0, 0.0), (3.0, 0.0), (5.9, 0.0), (1.0, 2.0)]:
        assert dist_to_A(np.array(g), r) == 0.0


def test_arc_distance():
    r = np.array([30.0, 0.0])
    # Straight out along the axis: nearest point is on the arc (6, 0).
    assert dist_to_A(np.array([10.0, 0.0]), r) == pytest.approx(4.0, abs=1e-12)
    assert dist_to_A(np.array([20.0, 0.0]), r) == pytest.approx(14.0, abs=1e-12)


def test_edge_distance():
    r = np.array([30.0, 0.0])
    # Behind the goal line: nearest point is on the base edge.
    assert dist_to_A(np.array([-2.0, 1.0]), r) == pytest.approx(2.0, abs=1e-12)
    # Beside the triangle near the goal: nearest point is on edge r-post.
    g = np.array([2.0, 6.0])
    p2, rr = np.array([0.0, POST]), r
    d = rr - p2
    t = np.dot(g - p2, d) / np.dot(d, d)
    expect = np.linalg.norm(p2 + t * d - g)
    assert dist_to_A(g, r) == pytest.approx(expect, abs=1e-12)


def test_vertex_distance():
    r = np.array([30.0, 0.0])
    # Outside past the post: nearest point is the post (0, 3.66).
    g = np.array([-1.0, 5.0])
    assert dist_to_A(g, r) == pytest.approx(np.hypot(1.0, 5.0 - POST), abs=1e-12)


def test_vectorised_broadcast():
    r = np.array([[30.0, 0.0], [40.0, 10.0], [20.0, -15.0]])
    g = np.array([10.0, 0.0])
    out = dist_to_A(g[None, :], r)
    assert out.shape == (3,)
    for i in range(3):
        assert out[i] == dist_to_A(g, r[i])


@pytest.mark.parametrize("radius", [4.0, 6.0, 8.0])
def test_random_points_against_brute_force(radius):
    rng = np.random.default_rng(2026)
    rs = np.column_stack([rng.uniform(0.5, 60, 40), rng.uniform(-34, 34, 40)])
    gs = np.column_stack([rng.uniform(-5, 60, 40), rng.uniform(-34, 34, 40)])
    got = dist_to_A(gs, rs, radius=radius)
    for g, r, d in zip(gs, rs, got):
        assert d == pytest.approx(_brute(g, r, radius), abs=5e-3)
        assert d <= _brute(g, r, radius) + 1e-9  # candidates are points of A


def test_degenerate_shot_on_goal_line():
    r = np.array([0.0, 10.0])  # triangle collapses to x = 0, y in [-3.66, 10]
    assert dist_to_A(np.array([1.0, 0.0]), r) == pytest.approx(1.0, abs=1e-12)
    assert dist_to_A(np.array([0.0, 8.0]), r) == pytest.approx(2.0, abs=1e-12)  # disk caps at 6
    assert dist_to_A(np.array([0.0, -5.0]), r) == pytest.approx(5.0 - POST, abs=1e-12)
    assert dist_to_A(np.array([0.0, 2.0]), r) == pytest.approx(0.0, abs=1e-12)
    assert np.isfinite(dist_to_A(np.array([3.0, 3.0]), r))


def test_degenerate_shot_on_post_and_centre():
    for r in (np.array([0.0, POST]), np.array([0.0, 0.0])):
        assert dist_to_A(np.array([2.0, 0.0]), r) == pytest.approx(2.0, abs=1e-12)
        assert dist_to_A(np.array([0.0, 5.0]), r) == pytest.approx(5.0 - POST, abs=1e-12)


def test_continuity_across_boundary():
    r = np.array([35.0, 5.0])
    xs = np.linspace(0, 20, 2001)
    d = dist_to_A(np.column_stack([xs, np.full_like(xs, 1.0)]), r)
    assert np.max(np.abs(np.diff(d))) <= (xs[1] - xs[0]) + 1e-9  # 1-Lipschitz
