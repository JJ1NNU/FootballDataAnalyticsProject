"""Maximum-likelihood estimation of the return-failure parameters c and s_w (plan 4-4, S04).

Shot-moment likelihood on the intermediate sample M (plan 4-4): for every M shot
    r = shot location, g = actual GK location, |r - B| = 0, tau = 0,
    t_need  = dist(g, A(r)) / 5            (geometry.dist_to_A, same code as obso.py)
    t_avail = |r - G| / v_shot             (obso.t_available with B = r, tau = 0)
    w       = obso.return_failure_prob(t_need, t_avail, c, s_w)
    P(goal) = (1 - w) xG_set(r) + w xG_empty(r)      (no p_shot)
xG_set / xG_empty are fixed (fitted in models_sb). M is split by ``match_id`` parity:
even = estimation, odd = 5-4 validation (never read here).

Choices the plan leaves open are switches in ``CWOptions``; every switch defaults to
None and a code path that needs a None switch raises NotImplementedError.

    switch                  question  values
    optimizer               G-15      'grid_then_lbfgsb'
    boundary_rule_detail    G-14      'r2_recommended'
    bootstrap               G-13      'r2_recommended'
    radius_variant_refit_xg G-30(3)   True | False   (only needed when radius != 6)
    report_sw_at_fallback_ci G-57     True | False   (per-replicate s_w MLE at c = -0.7)
        None raises only when that output is requested (estimate_cw requests it
        when the c fallback is active); bootstrap() alone runs with False / None.
    likelihood_xg_extrap    G-59      'main_rules' | 'exclude_beyond_rho' | 'raw'
        'main_rules': xG_set / xG_empty with the main extrapolation rules (G-09);
        'exclude_beyond_rho': drop M shots with |r| > rho_set (count reported;
        rho_empty > rho_set, so shots beyond rho_empty are dropped too);
        'raw': model predictions with no extrapolation rule.
    lbfgsb_abnormal         G-56      'accept_small_projected_grad'
        L-BFGS-B can stop with status 2 ("ABNORMAL", line search cannot decrease the
        objective) when the start is already optimal to floating-point precision.
        None = strict: treat it as a convergence failure (RuntimeError). The value
        accepts it only if max |projected gradient| <= ABNORMAL_PGRAD_TOL and the
        objective is not worse than the grid start.

Plan-body rules implemented without a switch (plan 4-4):
  * c estimate on a bound  -> main setting c = -0.7 and the s_w MLE at that c;
    the boundary estimate is kept as a sensitivity variant.
  * |rho(c, s_w)| > 0.9    -> c sensitivity = bootstrap 95% interval ends of c
    (instead of +-0.3 s).
Convergence failure has no remedy in the plan -> RuntimeError.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from . import config as cfg
from .geometry import dist_to_A
from .models_sb import (
    MODELS_DIR,
    REPORT_DIR,
    SBComponents,
    _predict_gam,
    common_filter,
    fit_xg_components,
    goal_distance,
    load_components,
    load_shots,
    opening_angle,
    predict_xg_empty,
    predict_xg_set,
    sample_counts,
    split_samples,
)
from .obso import return_failure_prob, t_available

GRID_STEP = 0.01  # G-15 (R2): 0.01 s grid on both c and s_w
BOUNDARY_TOL = 1e-3  # G-14 (1) (R2): within 1e-3 s of a bound = "touching"
BOOT_CI = (2.5, 97.5)  # G-13 (R2): percentile 95% interval
LBFGSB_GTOL = 1e-5  # scipy L-BFGS-B defaults, fixed here and recorded in the result
LBFGSB_FTOL = 2.220446049250313e-09
LBFGSB_MAXITER = 15000
ABNORMAL_PGRAD_TOL = 1e-3  # G-56 candidate (log-likelihood units per second)
PROB_GUARD = 1e-15  # numerical guard for log(p) only (p is a mix of xG values in (0, 1))

_ALLOWED = {
    "optimizer": ("grid_then_lbfgsb",),
    "boundary_rule_detail": ("r2_recommended",),
    "bootstrap": ("r2_recommended",),
    "radius_variant_refit_xg": (True, False),
    "lbfgsb_abnormal": ("accept_small_projected_grad",),
    "report_sw_at_fallback_ci": (True, False),
    "likelihood_xg_extrap": ("main_rules", "exclude_beyond_rho", "raw"),
}
_PENDING = {
    "optimizer": "G-15", "boundary_rule_detail": "G-14", "bootstrap": "G-13",
    "radius_variant_refit_xg": "G-30", "lbfgsb_abnormal": "G-56",
    "report_sw_at_fallback_ci": "G-57", "likelihood_xg_extrap": "G-59",
}


def optimizer_settings() -> dict:
    return {"method": "L-BFGS-B", "gtol": LBFGSB_GTOL, "ftol": LBFGSB_FTOL,
            "maxiter": LBFGSB_MAXITER, "grid_step": GRID_STEP,
            "abnormal_pgrad_tol": ABNORMAL_PGRAD_TOL}


@dataclass(frozen=True)
class CWOptions:
    """Undecided choices (see module docstring). None = not decided yet."""

    optimizer: str | None = None  # G-15
    boundary_rule_detail: str | None = None  # G-14 (1)-(4)
    bootstrap: str | None = None  # G-13
    radius_variant_refit_xg: bool | None = None  # G-30 (3)
    lbfgsb_abnormal: str | None = None  # G-56 (None = strict, RuntimeError)
    report_sw_at_fallback_ci: bool | None = None  # G-57
    likelihood_xg_extrap: str | None = None  # G-59

    def require(self, name: str):
        value = getattr(self, name)
        if value is None:
            raise NotImplementedError(
                f"{_PENDING[name]} pending: CWOptions.{name} is undecided (None); "
                "a user decision is required."
            )
        if value not in _ALLOWED[name]:
            raise NotImplementedError(f"CWOptions.{name}={value!r} is not implemented.")
        return value


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@dataclass
class CWData:
    """Even-match M shots with everything the likelihood needs (sorted by match_id)."""

    match_id: np.ndarray
    goal: np.ndarray
    t_need: np.ndarray
    t_avail: np.ndarray
    xg_set: np.ndarray
    xg_empty: np.ndarray
    info: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.goal.size)

    def match_index(self):
        """(unique match ids, per-shot index into them, start offset of each match)."""
        ids, idx = np.unique(self.match_id, return_inverse=True)
        starts = np.searchsorted(self.match_id, ids)
        return ids, idx, starts


def split_even_odd(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match-level parity split of M (plan 4-4): even = estimation, odd = 5-4."""
    even = (df["match_id"].astype(np.int64) % 2) == 0
    return df.loc[even], df.loc[~even]


def check_sample_sizes(shots_split: pd.DataFrame) -> dict:
    """Plan sizes at the 6 m definition; any mismatch stops the run."""
    got = sample_counts(shots_split)
    want = {
        "common": cfg.XG_COMMON_N, "set": cfg.XG_SET_N, "set_goals": cfg.XG_SET_GOALS,
        "empty": cfg.XG_EMPTY_N, "empty_goals": cfg.XG_EMPTY_GOALS,
        "mid": cfg.M_N, "mid_goals": cfg.M_GOALS,
    }
    bad = {k: (got[k], v) for k, v in want.items() if got[k] != v}
    if bad:
        raise RuntimeError(f"sample sizes differ from the plan (got, plan): {bad}")
    return got


def likelihood_xg(comp: SBComponents, rx, ry, mode: str):
    """xG_set, xG_empty used in the likelihood (G-59 ``mode``)."""
    if mode in ("main_rules", "exclude_beyond_rho"):  # inside rho_set both are identical
        return predict_xg_set(comp, rx, ry), predict_xg_empty(comp, rx, ry)
    if mode == "raw":
        d = goal_distance(rx, ry)
        xs = _predict_gam(comp.xg_set_gam, (d, opening_angle(rx, ry)))
        return xs, expit(comp.xg_empty_a + comp.xg_empty_b * d)
    raise NotImplementedError(f"likelihood_xg_extrap={mode!r}")


def shot_moment_inputs(m_df: pd.DataFrame, comp: SBComponents, radius: float,
                       gk_speed: float = cfg.GK_SPEED, v_shot: float = cfg.V_SHOT,
                       xg_mode: str = "main_rules") -> dict:
    """t_need, t_avail, xG_set, xG_empty at the shot moment (|r - B| = 0, tau = 0)."""
    rx = m_df["X"].to_numpy(dtype=np.float64)
    ry = m_df["Y"].to_numpy(dtype=np.float64)
    r = np.column_stack([rx, ry])
    g = m_df[["GX", "GY"]].to_numpy(dtype=np.float64)
    t_need = dist_to_A(g, r, radius=radius) / gk_speed
    t_avail = t_available(r, (rx, ry), cfg.TAU_CARRIER, v_shot=v_shot)
    xs, xe = likelihood_xg(comp, rx, ry, xg_mode)
    return {"t_need": t_need, "t_avail": t_avail, "xg_set": xs, "xg_empty": xe}


def build_cw_data(shots_common: pd.DataFrame, comp: SBComponents, opts: CWOptions,
                  radius: float = cfg.A_RADIUS, gk_speed: float = cfg.GK_SPEED,
                  v_shot: float = cfg.V_SHOT) -> tuple[CWData, SBComponents]:
    """Build the even-match estimation data from common-filtered shots.

    radius != 6 (5-6 variant {4, 8}) needs G-30 (3): refit xG_set and M with the same
    radius (True) or keep the 6 m xG_set / M and change only A(r) (False).
    Returns (data, components actually used).
    """
    xg_mode = opts.require("likelihood_xg_extrap")
    if radius == cfg.A_RADIUS:
        split = split_samples(shots_common)
        counts = check_sample_sizes(split)
    else:
        refit = opts.require("radius_variant_refit_xg")
        if refit:
            split = split_samples(shots_common, set_radius=radius)
            comp = fit_xg_components(comp.options, split)
        else:
            split = split_samples(shots_common)
            check_sample_sizes(split)
        counts = sample_counts(split)
    m_df = split.loc[split["is_mid"]]
    even, odd = split_even_odd(m_df)
    even = even.sort_values("match_id", kind="stable")
    d_even = goal_distance(even["X"].to_numpy(dtype=float), even["Y"].to_numpy(dtype=float))
    xg_info = {
        "likelihood_xg_extrap": xg_mode,
        "rho_set": float(comp.rho_set), "rho_empty": float(comp.rho_empty),
        "n_beyond_rho_set": int(np.sum(d_even > comp.rho_set)),
        "n_beyond_rho_empty": int(np.sum(d_even > comp.rho_empty)),
        "n_excluded_beyond_rho": 0,
    }
    if xg_mode == "exclude_beyond_rho":
        keep = d_even <= comp.rho_set
        xg_info["n_excluded_beyond_rho"] = int((~keep).sum())
        even = even.loc[keep]
    inp = shot_moment_inputs(even, comp, radius, gk_speed, v_shot, xg_mode)
    data = CWData(
        match_id=even["match_id"].to_numpy(dtype=np.int64),
        goal=even["goal"].to_numpy(dtype=np.float64),
        info={
            "radius": float(radius), "gk_speed": float(gk_speed), "v_shot": float(v_shot),
            "counts": counts, "n_even": int(len(even)), "goals_even": int(even["goal"].sum()),
            "n_matches_even": int(even["match_id"].nunique()), "n_odd_unused": int(len(odd)),
            "t_need_zero_share": float(np.mean(inp["t_need"] == 0.0)),
            **xg_info,
        },
        **inp,
    )
    return data, comp


# ---------------------------------------------------------------------------
# Likelihood
# ---------------------------------------------------------------------------
def shot_loglik(data: CWData, c, s_w):
    """Per-shot Bernoulli log-likelihood; c, s_w broadcast against the shot axis."""
    w = return_failure_prob(data.t_need, data.t_avail, c, s_w)
    p = (1.0 - w) * data.xg_set + w * data.xg_empty
    p = np.clip(p, PROB_GUARD, 1.0 - PROB_GUARD)
    y = data.goal
    return y * np.log(p) + (1.0 - y) * np.log1p(-p)


def loglik(data: CWData, c: float, s_w: float, weights=None) -> float:
    ll = shot_loglik(data, c, s_w)
    return float(ll.sum() if weights is None else np.dot(weights, ll))


def loglik_and_grad(data: CWData, c: float, s_w: float, weights=None):
    """Log-likelihood and its analytic gradient (d/dc, d/ds_w) for L-BFGS-B.

    w = 1 - A_- / A with A = sigma(-z0), A_- = sigma(-z) (denominator floored at
    cfg.W_DENOM_FLOOR as in obso.return_failure_prob). The value is computed with
    ``loglik`` itself, so it is identical to the grid stage.
    """
    ta, tn = data.t_avail, data.t_need
    z = (tn - ta - c) / s_w
    z0 = (-ta - c) / s_w
    a, am = expit(-z0), expit(-z)
    sa, sam = expit(z0), expit(z)  # 1 - a, 1 - am without cancellation
    floored = a < cfg.W_DENOM_FLOOR
    den = np.maximum(a, cfg.W_DENOM_FLOOR)
    w = (a - am) / den
    # d(-z)/dc = d(-z0)/dc = 1/s ; d(-z)/ds = z/s ; d(-z0)/ds = z0/s
    dw = []
    for dmz, dmz0 in ((1.0 / s_w, 1.0 / s_w), (z / s_w, z0 / s_w)):
        d_a = a * sa * dmz0
        d_am = am * sam * dmz
        g_reg = -(am / den) * (sam * dmz - sa * dmz0)
        g_flo = (d_a - d_am) / cfg.W_DENOM_FLOOR
        dw.append(np.where(floored, g_flo, g_reg))
    p_raw = (1.0 - w) * data.xg_set + w * data.xg_empty
    p = np.clip(p_raw, PROB_GUARD, 1.0 - PROB_GUARD)
    y = data.goal
    dll_dp = np.where(p == p_raw, y / p - (1.0 - y) / (1.0 - p), 0.0)
    k = dll_dp * (data.xg_empty - data.xg_set)
    wt = np.ones_like(y) if weights is None else np.asarray(weights, dtype=np.float64)
    grad = np.array([np.dot(wt, k * dw[0]), np.dot(wt, k * dw[1])])
    return loglik(data, c, s_w, weights), grad


def loglik_w0(data: CWData, weights=None) -> float:
    """Reference log-likelihood with w = 0 (xG_set only)."""
    p = np.clip(data.xg_set, PROB_GUARD, 1.0 - PROB_GUARD)
    ll = data.goal * np.log(p) + (1.0 - data.goal) * np.log1p(-p)
    return float(ll.sum() if weights is None else np.dot(weights, ll))


def param_grids(step: float = GRID_STEP):
    c = np.round(np.arange(cfg.C_BOUNDS[0], cfg.C_BOUNDS[1] + step / 2, step), 10)
    s = np.round(np.arange(cfg.SW_BOUNDS[0], cfg.SW_BOUNDS[1] + step / 2, step), 10)
    return c, s


def grid_match_loglik(data: CWData, c_grid: np.ndarray, s_grid: np.ndarray) -> np.ndarray:
    """Per-match summed log-likelihood on the (s_w, c) grid, shape (n_s, n_c, n_match).

    Summing per match lets a match-level bootstrap replicate be one mat-vec product.
    """
    _, _, starts = data.match_index()
    out = np.empty((s_grid.size, c_grid.size, starts.size), dtype=np.float64)
    for j, s in enumerate(s_grid):
        ll = shot_loglik(data, c_grid[:, None], s)  # (n_c, n)
        out[j] = np.add.reduceat(ll, starts, axis=1)
    return out


# ---------------------------------------------------------------------------
# Optimisation (G-15)
# ---------------------------------------------------------------------------
def _projected_grad(x, g, bounds) -> np.ndarray:
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    return x - np.clip(x - g, lo, hi)


def _lbfgsb(fun, x0, bounds, what: str, opts: CWOptions, stats: dict | None = None):
    """``fun`` returns (objective, gradient). Non-convergence -> RuntimeError (plan has
    no remedy), except an ABNORMAL stop accepted under the G-56 switch."""
    x0 = np.asarray(x0, dtype=np.float64)
    res = minimize(fun, x0, method="L-BFGS-B", jac=True, bounds=bounds,
                   options={"gtol": LBFGSB_GTOL, "ftol": LBFGSB_FTOL, "maxiter": LBFGSB_MAXITER})
    if res.success:
        return res
    if res.status == 2 and opts.lbfgsb_abnormal is not None:
        opts.require("lbfgsb_abnormal")
        f0 = fun(x0)[0]
        pg = np.max(np.abs(_projected_grad(res.x, res.jac, bounds)))
        if pg <= ABNORMAL_PGRAD_TOL and res.fun <= f0:
            if stats is not None:
                stats["abnormal_accepted"] = stats.get("abnormal_accepted", 0) + 1
                stats["max_pgrad_accepted"] = max(stats.get("max_pgrad_accepted", 0.0), float(pg))
            return res
    raise RuntimeError(f"L-BFGS-B did not converge for {what}: status {res.status} "
                       f"{res.message} (plan has no remedy: stop; see CWOptions.lbfgsb_abnormal).")


def refine_joint(data: CWData, c0: float, s0: float, opts: CWOptions, weights=None,
                 stats: dict | None = None) -> tuple[float, float, float]:
    """L-BFGS-B from a grid start inside the plan bounds; returns (c, s_w, loglik)."""
    def fun(x):
        ll, g = loglik_and_grad(data, x[0], x[1], weights)
        return -ll, -g

    res = _lbfgsb(fun, [c0, s0], [cfg.C_BOUNDS, cfg.SW_BOUNDS], "(c, s_w)", opts, stats)
    return float(res.x[0]), float(res.x[1]), float(-res.fun)


def refine_sw(data: CWData, c: float, s0: float, opts: CWOptions, weights=None,
              stats: dict | None = None) -> tuple[float, float]:
    def fun(x):
        ll, g = loglik_and_grad(data, c, x[0], weights)
        return -ll, -g[1:]

    res = _lbfgsb(fun, [s0], [cfg.SW_BOUNDS], f"s_w at c={c}", opts, stats)
    return float(res.x[0]), float(-res.fun)


class _Grid:
    """Cached per-match grid log-likelihood for one dataset."""

    def __init__(self, data: CWData, step: float = GRID_STEP):
        self.c, self.s = param_grids(step)
        self.per_match = grid_match_loglik(data, self.c, self.s)
        self.n_match = self.per_match.shape[2]

    def surface(self, match_counts=None) -> np.ndarray:
        """Total log-likelihood, shape (n_s, n_c)."""
        if match_counts is None:
            return self.per_match.sum(axis=2)
        return self.per_match @ np.asarray(match_counts, dtype=np.float64)

    def c_index(self, c: float) -> int:
        k = int(np.argmin(np.abs(self.c - c)))
        if abs(self.c[k] - c) > 1e-9:
            raise ValueError(f"c={c} is not on the {GRID_STEP} s grid")
        return k


def fit_joint(data: CWData, opts: CWOptions, grid: _Grid | None = None,
              match_counts=None, stats: dict | None = None) -> dict:
    """Joint MLE of (c, s_w): 0.01 s global grid, then L-BFGS-B (G-15)."""
    opts.require("optimizer")
    grid = grid or _Grid(data)
    L = grid.surface(match_counts)
    j, i = np.unravel_index(int(np.argmax(L)), L.shape)
    weights = None
    if match_counts is not None:
        _, idx, _ = data.match_index()
        weights = np.asarray(match_counts, dtype=np.float64)[idx]
    c, s, ll = refine_joint(data, grid.c[i], grid.s[j], opts, weights, stats)
    return {"c": c, "s_w": s, "loglik": ll,
            "grid_c": float(grid.c[i]), "grid_s_w": float(grid.s[j]), "grid_loglik": float(L[j, i])}


def fit_sw_at_c(data: CWData, c: float, opts: CWOptions, grid: _Grid | None = None,
                match_counts=None, stats: dict | None = None) -> dict:
    """Profile MLE of s_w at fixed c (grid column, then L-BFGS-B), used for c = -0.7."""
    opts.require("optimizer")
    grid = grid or _Grid(data)
    col = grid.surface(match_counts)[:, grid.c_index(c)]
    j = int(np.argmax(col))
    weights = None
    if match_counts is not None:
        _, idx, _ = data.match_index()
        weights = np.asarray(match_counts, dtype=np.float64)[idx]
    s, ll = refine_sw(data, c, grid.s[j], opts, weights, stats)
    return {"c": float(c), "s_w": s, "loglik": ll, "grid_s_w": float(grid.s[j])}


# ---------------------------------------------------------------------------
# Boundary rules (plan 4-4 body + G-14)
# ---------------------------------------------------------------------------
def boundary_side(value: float, bounds: tuple[float, float], opts: CWOptions) -> str | None:
    """'lower' / 'upper' if within the G-14 (1) tolerance of a bound, else None."""
    opts.require("boundary_rule_detail")
    if value - bounds[0] <= BOUNDARY_TOL:
        return "lower"
    if bounds[1] - value <= BOUNDARY_TOL:
        return "upper"
    return None


# ---------------------------------------------------------------------------
# Bootstrap (G-13)
# ---------------------------------------------------------------------------
def _corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation; NaN if fewer than 2 values or a constant series."""
    if a.size < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def bootstrap(data: CWData, opts: CWOptions, grid: _Grid | None = None,
              n_boot: int | None = None, seed: int = cfg.SEED,
              request_sw_at_fallback: bool = False) -> dict:
    """Match-level resampling of the even M matches, xG fixed, percentile 95% CI.

    Each replicate re-runs the joint fit; the s_w profile at c = -0.7 is added only
    if G-57 is True (requesting it with G-57 = None raises). ``n_boot`` overrides
    the 1,000 replicates for diagnostics only.
    """
    opts.require("bootstrap")
    opts.require("optimizer")
    do_sf = opts.report_sw_at_fallback_ci
    if do_sf is None:
        if request_sw_at_fallback:
            opts.require("report_sw_at_fallback_ci")
        do_sf = False
    else:
        do_sf = opts.require("report_sw_at_fallback_ci")
    grid = grid or _Grid(data)
    n = cfg.BOOTSTRAP_N if n_boot is None else int(n_boot)
    rng = np.random.default_rng(seed)
    cs, ss, sf = np.empty(n), np.empty(n), np.empty(n)
    stats: dict = {}
    for b in range(n):
        draw = rng.integers(0, grid.n_match, size=grid.n_match)
        counts = np.bincount(draw, minlength=grid.n_match)
        fj = fit_joint(data, opts, grid, counts, stats)
        cs[b], ss[b] = fj["c"], fj["s_w"]
        if do_sf:
            sf[b] = fit_sw_at_c(data, cfg.C_FALLBACK, opts, grid, counts, stats)["s_w"]
    rho = _corr(cs, ss)
    # plan 4-4 (D-048): rho over the replicates that touch no bound, as a reference
    c_on = (cs - cfg.C_BOUNDS[0] <= BOUNDARY_TOL) | (cfg.C_BOUNDS[1] - cs <= BOUNDARY_TOL)
    s_on = (ss - cfg.SW_BOUNDS[0] <= BOUNDARY_TOL) | (cfg.SW_BOUNDS[1] - ss <= BOUNDARY_TOL)
    interior = ~(c_on | s_on)
    out = {
        "n_boot": n, "seed": seed,
        "c_ci": tuple(float(v) for v in np.percentile(cs, BOOT_CI)),
        "s_w_ci": tuple(float(v) for v in np.percentile(ss, BOOT_CI)),
        "rho": rho,
        "n_interior": int(interior.sum()),
        "rho_interior": _corr(cs[interior], ss[interior]),
        "n_c_on_bound": int(c_on.sum()), "n_s_w_on_bound": int(s_on.sum()),
        "c_lower_bound_share": float(np.mean(cs - cfg.C_BOUNDS[0] <= BOUNDARY_TOL)),
        "c_upper_bound_share": float(np.mean(cfg.C_BOUNDS[1] - cs <= BOUNDARY_TOL)),
        "s_w_lower_bound_share": float(np.mean(ss - cfg.SW_BOUNDS[0] <= BOUNDARY_TOL)),
        "s_w_upper_bound_share": float(np.mean(cfg.SW_BOUNDS[1] - ss <= BOUNDARY_TOL)),
        "optimizer_stats": stats,
        "samples": {"c": cs, "s_w": ss},
    }
    if do_sf:
        out["s_w_at_c_fallback_ci"] = tuple(float(v) for v in np.percentile(sf, BOOT_CI))
        out["samples"]["s_w_at_c_fallback"] = sf
    return out


# ---------------------------------------------------------------------------
# Full estimation
# ---------------------------------------------------------------------------
@dataclass
class CWResult:
    options: CWOptions
    data_info: dict
    estimate: dict  # joint MLE (c, s_w, loglik, grid start)
    loglik_w0: float
    c_boundary: str | None  # 'lower' | 'upper' | None
    s_w_boundary: str | None
    main_rule: str  # 'estimate' | 'c_fallback'
    c_main: float
    s_w_main: float
    loglik_main: float
    boundary_variant: dict | None  # G-14 (4): boundary estimate as a sensitivity variant
    bootstrap: dict
    c_sensitivity: tuple[float, float]
    c_sensitivity_rule: str  # 'pm0.3' | 'bootstrap_ci' | 'pm0.3_after_fallback'
    optimizer_settings: dict = field(default_factory=optimizer_settings)
    point_optimizer_stats: dict = field(default_factory=dict)  # G-56 accepted stops
    notes: list = field(default_factory=list)


def c_sensitivity(c_main: float, c_replaced: bool, rho: float, c_ci, opts: CWOptions):
    """5-6 c sensitivity range (plan 4-4 + G-14 (3))."""
    shift = cfg.S56_C_SHIFT
    if c_replaced:
        if opts.require("boundary_rule_detail") == "r2_recommended":  # G-14 (3)
            return (c_main - shift, c_main + shift), "pm0.3_after_fallback"
    if not np.isfinite(rho):
        raise RuntimeError("rho(c, s_w) is undefined (constant bootstrap estimates); "
                           "the plan's |rho| > 0.9 rule cannot be evaluated: stop.")
    if abs(rho) > cfg.RHO_C_SW_THRESHOLD:
        return (float(c_ci[0]), float(c_ci[1])), "bootstrap_ci"
    return (c_main - shift, c_main + shift), "pm0.3"


def estimate_cw(data: CWData, opts: CWOptions, n_boot: int | None = None,
                grid: _Grid | None = None) -> CWResult:
    """Joint MLE, boundary rules, bootstrap CI / rho and the c sensitivity range."""
    opts.require("optimizer")
    opts.require("boundary_rule_detail")
    opts.require("bootstrap")
    grid = grid or _Grid(data)
    stats: dict = {}
    est = fit_joint(data, opts, grid, stats=stats)
    c_side = boundary_side(est["c"], cfg.C_BOUNDS, opts)
    s_side = boundary_side(est["s_w"], cfg.SW_BOUNDS, opts)
    notes = []
    if s_side is not None:  # G-14 (2): report only, keep the estimate
        notes.append(f"s_w estimate on the {s_side} bound (reported, kept; G-14 (2)).")
    if c_side is not None:  # plan 4-4: c = -0.7 and the s_w MLE at that c
        prof = fit_sw_at_c(data, cfg.C_FALLBACK, opts, grid, stats=stats)
        c_main, s_main, ll_main, rule = cfg.C_FALLBACK, prof["s_w"], prof["loglik"], "c_fallback"
        variant = {"c": est["c"], "s_w": est["s_w"], "loglik": est["loglik"]}  # G-14 (4)
        notes.append(f"c estimate on the {c_side} bound -> c = {cfg.C_FALLBACK} (plan 4-4).")
        if boundary_side(s_main, cfg.SW_BOUNDS, opts) is not None:
            notes.append("s_w at c = -0.7 is on a bound (reported).")
    else:
        c_main, s_main, ll_main, rule = est["c"], est["s_w"], est["loglik"], "estimate"
        variant = None
    boot = bootstrap(data, opts, grid, n_boot, request_sw_at_fallback=c_side is not None)
    if stats:
        notes.append(f"point-estimate optimizer stats (G-56): {stats}")
    sens, sens_rule = c_sensitivity(c_main, c_side is not None, boot["rho"], boot["c_ci"], opts)
    if np.isfinite(boot["rho"]) and abs(boot["rho"]) > cfg.RHO_C_SW_THRESHOLD:
        notes.append(f"|rho(c, s_w)| = {abs(boot['rho']):.3f} > 0.9.")
    return CWResult(
        options=opts, data_info=data.info, estimate=est, loglik_w0=loglik_w0(data),
        c_boundary=c_side, s_w_boundary=s_side, main_rule=rule, c_main=float(c_main),
        s_w_main=float(s_main), loglik_main=float(ll_main), boundary_variant=variant,
        bootstrap=boot, c_sensitivity=tuple(float(v) for v in sens),
        c_sensitivity_rule=sens_rule, point_optimizer_stats=stats, notes=notes,
    )


def save_cw_result(res: CWResult, out_dir: Path = MODELS_DIR, tag: str = "r6") -> dict:
    """cw_<tag>.json (parameters, rules, CI) and cw_<tag>_bootstrap.npz (replicates)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"json": out_dir / f"cw_{tag}.json", "bootstrap": out_dir / f"cw_{tag}_bootstrap.npz"}
    d = asdict(res)
    samples = d["bootstrap"].pop("samples")
    with open(paths["json"], "w") as fh:
        json.dump(d, fh, indent=1, default=float)
    np.savez(paths["bootstrap"], **samples)
    return paths


# ---------------------------------------------------------------------------
# S04 driver: main estimate + 5-6 variants (radius {4, 8} m, GK speed {4, 7} m/s)
# ---------------------------------------------------------------------------
# tag -> (radius, gk_speed); 'main' is the plan 4-4 setting, the rest are 5-6 variants
S04_SETTINGS = {
    "main": (cfg.A_RADIUS, cfg.GK_SPEED),
    "radius4": (cfg.S56_A_RADIUS[0], cfg.GK_SPEED),
    "radius8": (cfg.S56_A_RADIUS[1], cfg.GK_SPEED),
    "gkspeed4": (cfg.A_RADIUS, cfg.S56_GK_MAX_SPEED[0]),
    "gkspeed7": (cfg.A_RADIUS, cfg.S56_GK_MAX_SPEED[1]),
}


def _summary_row(tag: str, d: dict) -> dict:
    """One table row from a saved cw_<tag>.json (= asdict(CWResult))."""
    b, e, di = d["bootstrap"], d["estimate"], d["data_info"]
    st = b.get("optimizer_stats") or {}
    abn_point = int((d.get("point_optimizer_stats") or {}).get("abnormal_accepted", 0))
    sf = b.get("s_w_at_c_fallback_ci", (np.nan, np.nan))
    return {
        "setting": tag, "radius_m": di["radius"], "gk_speed_mps": di["gk_speed"],
        "v_shot_mps": di["v_shot"], "n_set": di["counts"]["set"], "n_mid": di["counts"]["mid"],
        "mid_goals": di["counts"]["mid_goals"], "n_even": di["n_even"],
        "goals_even": di["goals_even"], "n_matches_even": di["n_matches_even"],
        "rho_set_m": di["rho_set"],
        "joint_c": e["c"], "joint_s_w": e["s_w"], "joint_loglik": e["loglik"],
        "c_boundary": d["c_boundary"] or "", "s_w_boundary": d["s_w_boundary"] or "",
        "main_rule": d["main_rule"], "c_main": d["c_main"], "s_w_main": d["s_w_main"],
        "loglik_main": d["loglik_main"], "loglik_w0": d["loglik_w0"],
        "c_ci_lo": b["c_ci"][0], "c_ci_hi": b["c_ci"][1],
        "s_w_ci_lo": b["s_w_ci"][0], "s_w_ci_hi": b["s_w_ci"][1],
        "s_w_at_c_fallback_ci_lo": sf[0], "s_w_at_c_fallback_ci_hi": sf[1],
        "rho": b["rho"], "rho_interior": b["rho_interior"], "n_interior": b["n_interior"],
        "c_lower_bound_share": b["c_lower_bound_share"],
        "c_upper_bound_share": b["c_upper_bound_share"],
        "s_w_lower_bound_share": b["s_w_lower_bound_share"],
        "s_w_upper_bound_share": b["s_w_upper_bound_share"],
        "abnormal_accepted_point": abn_point,
        "abnormal_accepted_boot": int(st.get("abnormal_accepted", 0)),
        "c_sens_lo": d["c_sensitivity"][0], "c_sens_hi": d["c_sensitivity"][1],
        "c_sens_rule": d["c_sensitivity_rule"], "n_boot": b["n_boot"], "elapsed_s": di.get("elapsed_s", np.nan),
    }


def _surface_table(grid: _Grid, L: np.ndarray, res: CWResult) -> pd.DataFrame:
    """Profile log-likelihood over c (max over s_w) every 0.1 s, plus marked points."""
    rows = []
    best = float(L.max())
    for c in np.round(np.arange(cfg.C_BOUNDS[0], cfg.C_BOUNDS[1] + 1e-9, 0.1), 10):
        k = grid.c_index(c)
        j = int(np.argmax(L[:, k]))
        rows.append({"point": "profile", "c": float(c), "s_w": float(grid.s[j]),
                     "loglik": float(L[j, k]), "delta_from_grid_max": float(L[j, k] - best)})
    for name, c, s, ll in (("joint_mle", res.estimate["c"], res.estimate["s_w"], res.estimate["loglik"]),
                           ("main", res.c_main, res.s_w_main, res.loglik_main)):
        rows.append({"point": name, "c": c, "s_w": s, "loglik": ll, "delta_from_grid_max": ll - best})
    rows.append({"point": "w0_reference", "c": np.nan, "s_w": np.nan, "loglik": res.loglik_w0,
                 "delta_from_grid_max": res.loglik_w0 - best})
    return pd.DataFrame(rows)


def _figures(grid: _Grid, L: np.ndarray, res: CWResult, samples: dict, fig_dir: Path) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    D = L - L.max()
    fig, ax = plt.subplots(figsize=(7.5, 5))
    levels = [-50, -20, -10, -5, -3, -2, -1, -0.5, 0]
    cs = ax.contourf(grid.c, grid.s, np.maximum(D, -50), levels=levels, cmap="viridis")
    ax.contour(grid.c, grid.s, D, levels=[-1.92], colors="white", linewidths=1.2)
    fig.colorbar(cs, ax=ax, label="log-likelihood minus grid max")
    e = res.estimate
    ax.plot(e["c"], e["s_w"], "r*", ms=14, label=f"joint MLE (c={e['c']:.2f}, s_w={e['s_w']:.3f})")
    if res.main_rule == "c_fallback":
        ax.axvline(cfg.C_FALLBACK, color="orange", ls="--", lw=1)
        ax.plot(res.c_main, res.s_w_main, "o", color="orange", ms=9,
                label=f"main: c=-0.7 fallback (s_w={res.s_w_main:.3f})")
    ax.set_xlim(*cfg.C_BOUNDS)
    ax.set_ylim(*cfg.SW_BOUNDS)
    ax.set_xlabel("c (s)  [estimation range = plot frame]")
    ax.set_ylabel("s_w (s)")
    ax.set_title("E03: log-likelihood on M (even matches); white = -1.92 contour")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    p = fig_dir / "E03-loglik-surface.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    keys = [k for k in ("c", "s_w", "s_w_at_c_fallback") if k in samples]
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.6))
    titles = {"c": "joint c", "s_w": "joint s_w", "s_w_at_c_fallback": "s_w at c = -0.7"}
    for ax, k in zip(np.atleast_1d(axes), keys):
        v = np.asarray(samples[k])
        ax.hist(v, bins=40, color="steelblue")
        lo, hi = np.percentile(v, BOOT_CI)
        for x in (lo, hi):
            ax.axvline(x, color="k", ls="--", lw=1)
        ax.set_title(f"{titles[k]}  95%: [{lo:.3f}, {hi:.3f}]", fontsize=9)
        ax.set_xlabel("seconds")
    fig.suptitle(f"E03: match-level bootstrap ({len(samples['c'])} replicates)", fontsize=10)
    fig.tight_layout()
    p = fig_dir / "E03-bootstrap.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)
    return paths


def write_tables(out_dir: Path = MODELS_DIR, report_dir: Path = REPORT_DIR) -> pd.DataFrame:
    """E03-estimate.csv (main) and E03-variants.csv from the saved cw_<tag>.json files."""
    rows = []
    for tag in S04_SETTINGS:
        p = Path(out_dir) / f"cw_{tag}.json"
        if p.exists():
            with open(p) as fh:
                rows.append(_summary_row(tag, json.load(fh)))
    df = pd.DataFrame(rows)
    tab = Path(report_dir) / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    if (df["setting"] == "main").any():
        df.loc[df["setting"] == "main"].T.rename_axis("item").to_csv(
            tab / "E03-estimate.csv", header=["main"])
    df.to_csv(tab / "E03-variants.csv", index=False)
    return df


def run_s04(opts: CWOptions, out_dir: Path = MODELS_DIR, report_dir: Path = REPORT_DIR,
            tags=tuple(S04_SETTINGS), n_boot: int | None = None,
            skip_existing: bool = True) -> dict:
    """Plan 4-4 main estimate and the S04 5-6 variants; saves models, tables, figures.

    Each setting is saved as soon as it finishes; with ``skip_existing`` a rerun
    resumes from the settings whose cw_<tag>.json is missing (CLAUDE.md: resumable).
    """
    import time

    t0 = time.time()
    comp = load_components()
    shots = common_filter(load_shots())
    timing, out = {}, {}
    for tag in tags:
        if skip_existing and (Path(out_dir) / f"cw_{tag}.json").exists():
            continue
        t = time.time()
        radius, gk_speed = S04_SETTINGS[tag]
        data, _ = build_cw_data(shots, comp, opts, radius=radius, gk_speed=gk_speed)
        grid = _Grid(data)
        res = estimate_cw(data, opts, n_boot, grid=grid)
        timing[tag] = time.time() - t
        res.data_info["elapsed_s"] = timing[tag]
        samples = {k: np.asarray(v) for k, v in res.bootstrap["samples"].items()}
        out[tag] = save_cw_result(res, out_dir, tag=tag)
        if tag == "main":
            L = grid.surface()
            np.savez(Path(out_dir) / "cw_main_surface.npz", c=grid.c, s_w=grid.s, loglik=L)
            tab = Path(report_dir) / "tables"
            tab.mkdir(parents=True, exist_ok=True)
            _surface_table(grid, L, res).to_csv(tab / "E03-loglik-surface.csv", index=False)
            out["figures"] = _figures(grid, L, res, samples, Path(report_dir) / "figures")
        del grid
        print(f"{tag}: {timing[tag]:.0f} s", flush=True)
    df = write_tables(out_dir, report_dir)
    timing["total_s"] = time.time() - t0
    return {"summary": df, "paths": out, "timing": timing}


if __name__ == "__main__":  # pragma: no cover
    from .decided import cw_options

    r = run_s04(cw_options())
    pd.set_option("display.width", 250)
    print(r["summary"].T.to_string())
    print(json.dumps(r["timing"], indent=1))
