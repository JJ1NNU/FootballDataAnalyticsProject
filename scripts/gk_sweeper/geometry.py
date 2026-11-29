"""Normal region A(r) and the analytic GK-to-A(r) distance (plan 4-4).

A(r) = triangle(shot point r, post (0, -3.66), post (0, +3.66)) intersected with the
disk of radius R centred on the goal centre G = (0, 0). A(r) is convex, so the distance
from an outside point g is the distance to its boundary, which consists of
  * the three triangle edges clipped to the disk, and
  * the circle arc lying inside the triangle.
The nearest point on the arc is either the radial projection R * g / |g| (if it lies in
the triangle) or an arc endpoint; arc endpoints are endpoints of the clipped edges, so
taking the minimum over {clipped edges, radial projection if inside} is exact. Every
candidate is a point of A(r), so the minimum never undershoots.

Degenerate shot points (r on the goal line, r on a post) make the triangle collapse to a
segment; the same candidate set then reduces to the distance to that segment clipped to
the disk, which is the correct distance to the (zero-area) set.
"""

from __future__ import annotations

import numpy as np

from .config import A_RADIUS, GOAL_POST_Y

_EPS = 1e-12


def _cross(ax, ay, bx, by):
    return ax * by - ay * bx


def point_in_triangle(px, py, ax, ay, bx, by, cx, cy, tol: float = 1e-9):
    """Closed point-in-triangle test, orientation independent, broadcasting.

    Degenerate (zero-area) triangles return False everywhere; points on such a
    segment are handled by the edge distances in ``dist_to_A``.
    """
    d1 = _cross(bx - ax, by - ay, px - ax, py - ay)
    d2 = _cross(cx - bx, cy - by, px - bx, py - by)
    d3 = _cross(ax - cx, ay - cy, px - cx, py - cy)
    area2 = _cross(bx - ax, by - ay, cx - ax, cy - ay)
    nondegen = np.abs(area2) > _EPS
    has_neg = (d1 < -tol) | (d2 < -tol) | (d3 < -tol)
    has_pos = (d1 > tol) | (d2 > tol) | (d3 > tol)
    return nondegen & ~(has_neg & has_pos)


def _dist_to_clipped_segment(gx, gy, px, py, qx, qy, radius):
    """Distance from g to segment PQ clipped to the disk |x| <= radius (inf if empty)."""
    dx, dy = qx - px, qy - py
    a = dx * dx + dy * dy
    b = 2.0 * (px * dx + py * dy)
    c = px * px + py * py - radius * radius
    zero_len = a <= _EPS
    a_safe = np.where(zero_len, 1.0, a)
    disc = b * b - 4.0 * a_safe * c
    sq = np.sqrt(np.maximum(disc, 0.0))
    t1 = (-b - sq) / (2.0 * a_safe)
    t2 = (-b + sq) / (2.0 * a_safe)
    lo = np.maximum(t1, 0.0)
    hi = np.minimum(t2, 1.0)
    empty = (disc < 0.0) | (lo > hi)
    # Zero-length edge: the segment is the point P; it is in the disk iff c <= 0.
    lo = np.where(zero_len, 0.0, lo)
    hi = np.where(zero_len, 0.0, hi)
    empty = np.where(zero_len, c > 0.0, empty)
    t = ((gx - px) * dx + (gy - py) * dy) / a_safe
    t = np.clip(t, lo, np.maximum(lo, hi))
    ex = px + t * dx - gx
    ey = py + t * dy - gy
    d = np.hypot(ex, ey)
    return np.where(empty, np.inf, d)


def dist_to_A(g, r, radius: float = A_RADIUS, post_y: float = GOAL_POST_Y):
    """Analytic shortest distance from GK position(s) g to A(r); 0 if g is in A(r).

    g, r: array-likes with trailing dimension 2 that broadcast against each other.
    Returns an array of the broadcast shape without the trailing dimension.
    """
    g = np.asarray(g, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    gx, gy = g[..., 0], g[..., 1]
    rx, ry = r[..., 0], r[..., 1]
    p1x, p1y = 0.0, -post_y
    p2x, p2y = 0.0, post_y

    in_tri = point_in_triangle(gx, gy, rx, ry, p1x, p1y, p2x, p2y)
    gn = np.hypot(gx, gy)
    in_disk = gn <= radius + 1e-12
    # Points on a degenerate triangle are caught by the edge distance (== 0).
    inside = in_tri & in_disk

    d_e1 = _dist_to_clipped_segment(gx, gy, rx, ry, p1x, p1y, radius)
    d_e2 = _dist_to_clipped_segment(gx, gy, rx, ry, p2x, p2y, radius)
    d_e3 = _dist_to_clipped_segment(gx, gy, p1x, p1y, p2x, p2y, radius)
    d = np.minimum(np.minimum(d_e1, d_e2), d_e3)

    # Radial projection onto the circle, valid only if it lies inside the triangle.
    gn_safe = np.where(gn > _EPS, gn, 1.0)
    qx = radius * gx / gn_safe
    qy = radius * gy / gn_safe
    q_in = point_in_triangle(qx, qy, rx, ry, p1x, p1y, p2x, p2y) & (gn > _EPS)
    d_arc = np.where(q_in, np.abs(gn - radius), np.inf)
    d = np.minimum(d, d_arc)
    return np.where(inside, 0.0, d)
