"""Counterfactual GK depth grid and per-frame metrics (plan 4-1, 4-5).

This module currently holds the plan 4-5 metric functions. The batch driver (chunked,
resumable runs over frames) is added in a later step.
"""

from __future__ import annotations

import numpy as np

from . import config as cfg


def curve_metrics(depths, O, *, d_obs=None, O_obs=None,
                  tie_tol: float = cfg.TIE_TOL, delta: float = cfg.DELTA,
                  epsilon: float = cfg.EPSILON, r_floor: float = cfg.R_DENOM_FLOOR) -> dict:
    """Per-frame metrics from a curve O(d) on the grid D (plan 4-5).

    depths: increasing grid D (d_top = depths[-1]); O: O(d) on D.
    d_obs, O_obs: depth used for RQ3 and O evaluated there (optional). Which d_obs
    (raw or clipped to [1, d_max]) is passed is the caller's choice (pending G-33).
    """
    d = np.asarray(depths, dtype=np.float64)
    o = np.asarray(O, dtype=np.float64)
    if d.ndim != 1 or d.size == 0 or d.shape != o.shape:
        raise ValueError("depths and O must be non-empty 1-D arrays of equal length")
    if np.any(np.diff(d) <= 0):
        raise ValueError("depths must be strictly increasing")
    o_min = float(o.min())
    i_star = int(np.flatnonzero(o - o_min < tie_tol)[0])  # ties -> smallest d
    o_star = float(o[i_star])
    allow = max(delta * o_star, epsilon)
    ok = (o - o_star) <= allow
    i_hi = i_star
    while i_hi + 1 < d.size and ok[i_hi + 1]:
        i_hi += 1
    i_lo = i_star
    while i_lo - 1 >= 0 and ok[i_lo - 1]:
        i_lo -= 1
    if i_star == 0:
        shape = "min_at_lowest"
    elif i_star == d.size - 1:
        shape = "min_at_highest"
    else:
        shape = "interior"
    d_O = float(o.max() - o_min)
    out = {
        "d_star": float(d[i_star]),
        "d_hi": float(d[i_hi]),
        "d_lo": float(d[i_lo]),
        "d_top": float(d[-1]),
        "censored_right": bool(i_hi == d.size - 1),
        "censored_left": bool(d[i_lo] == cfg.DEPTH_GRID_START),
        "shape": shape,
        "O_star": o_star,
        "O_min": o_min,
        "delta_O": d_O,
        "R": d_O / max(o_min, r_floor),
        "delta_d": float("nan"),
        "E": float("nan"),
    }
    if d_obs is not None:
        out["delta_d"] = float(d_obs) - out["d_star"]
    if O_obs is not None:
        out["E"] = max(0.0, float(O_obs) - o_star)
    # TODO(G-21): "outside observed range" flag (d_obs 95th percentile per |B| x L bin)
    # is not implemented until the bin definition is decided.
    return out
