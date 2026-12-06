"""Defensive OBSO: PPCF control C, transition T, scoring S and return-failure probability w (plan 4-1, 4-2, 4-4).

CPU reference implementation (numpy, FP64). The GPU port (obso_torch.py) must take the
same inputs and reproduce these numbers (plan 4-7, D-039: |dO| <= 1e-5 * |O_cpu| + 1e-12).

Coordinates follow plan 3-2: defending goal centre G = (0, 0), posts (0, +-3.66), the
attacking team attacks towards x = 0, pitch x in [0, 105], y in [-34, 34].

Unresolved plan gaps are exposed as keyword switches whose default ``None`` raises
``NotImplementedError`` (G-17, G-18, G-19, G-20, G-22, G-32, G-46 and NEW-1
``integration_start``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Union

import numpy as np
from scipy.special import expit

from . import config as cfg
from .geometry import dist_to_A

ArrayOrFn = Union[np.ndarray, Callable[[np.ndarray], np.ndarray]]

# ---------------------------------------------------------------------------
# Grid (plan 4-2)
# ---------------------------------------------------------------------------
GRID_X = np.asarray(cfg.GRID_X_CENTERS, dtype=np.float64)  # 1, 3, ..., 103, 104.5
GRID_Y = np.asarray(cfg.GRID_Y_CENTERS, dtype=np.float64)  # -33, ..., 33
GRID_X_EDGES = np.append(np.arange(0.0, 104.0 + 1e-9, cfg.GRID_CELL), cfg.PITCH_LENGTH)
GRID_Y_EDGES = np.arange(-cfg.PITCH_WIDTH / 2, cfg.PITCH_WIDTH / 2 + 1e-9, cfg.GRID_CELL)
NX, NY = GRID_X.size, GRID_Y.size


def make_grid():
    """Return cell centres (M, 2) and cell areas (M,), flattened in (x, y) 'ij' order.

    The last x column is the half cell [104, 105] (centre 104.5, area 1 x 2 m).
    """
    xx, yy = np.meshgrid(GRID_X, GRID_Y, indexing="ij")
    wx = np.diff(GRID_X_EDGES)
    wy = np.diff(GRID_Y_EDGES)
    area = np.outer(wx, wy)
    return np.stack([xx.ravel(), yy.ravel()], axis=1), area.ravel()


def ball_cell_index(ball_xy) -> int:
    """Flat index of the cell containing B; edges are assigned [lo, hi).

    The far edges x = 105 and y = +34 belong to the last cell. A ball outside
    [0, 105] x [-34, 34] raises ValueError (frequency is measured in S02).
    """
    bx, by = float(ball_xy[0]), float(ball_xy[1])
    if not (GRID_X_EDGES[0] <= bx <= GRID_X_EDGES[-1] and GRID_Y_EDGES[0] <= by <= GRID_Y_EDGES[-1]):
        raise ValueError(f"ball ({bx:.3f}, {by:.3f}) is outside the pitch [0, 105] x [-34, 34]")
    ix = min(int(np.searchsorted(GRID_X_EDGES, bx, side="right")) - 1, NX - 1)
    iy = min(int(np.searchsorted(GRID_Y_EDGES, by, side="right")) - 1, NY - 1)
    return ix * NY + iy


# ---------------------------------------------------------------------------
# PPCF parameters
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PPCFParams:
    sigma_t: float
    lambda_att: float
    kappa_def: float
    gk_lambda_mult: float = cfg.GK_LAMBDA_MULT
    vmax: float = cfg.PLAYER_MAX_SPEED
    reaction_time: float = cfg.REACTION_TIME
    ball_speed: float = cfg.BALL_SPEED
    dt: float = cfg.PPCF_DT
    t_max: float = cfg.PPCF_T_MAX
    convergence: float = cfg.PPCF_CONVERGENCE
    # Plan 4-2: GK x3 only inside the defending box. False reproduces the original
    # LaurieOnTracking behaviour (x3 everywhere) and is meant for code comparison only.
    gk_lambda_box_only: bool = True
    # LaurieOnTracking default_model_params(time_to_control_veto=3); used by shortcuts.
    time_to_control_veto: float = 3.0

    @property
    def lambda_def(self) -> float:
        return self.lambda_att * self.kappa_def

    @property
    def converge_tol(self) -> float:
        # 1 - 0.99, rounded so it equals Laurie's literal 0.01 exactly.
        return round(1.0 - self.convergence, 12)

    @property
    def ttc_att(self) -> float:
        return self.time_to_control_veto * np.log(10) * (
            np.sqrt(3) * self.sigma_t / np.pi + 1 / self.lambda_att)

    @property
    def ttc_def(self) -> float:
        return self.time_to_control_veto * np.log(10) * (
            np.sqrt(3) * self.sigma_t / np.pi + 1 / self.lambda_def)


SPEARMAN_PARAMS = PPCFParams(cfg.PPCF_SIGMA_T, cfg.PPCF_LAMBDA_ATT, cfg.PPCF_KAPPA_DEF)
LAURIE_PARAMS = PPCFParams(cfg.LOT_SIGMA_T, cfg.LOT_LAMBDA, cfg.LOT_KAPPA_DEF)


# ---------------------------------------------------------------------------
# Switch validation
# ---------------------------------------------------------------------------
def _require(value, gid: str, allowed=None):
    if value is None:
        raise NotImplementedError(f"{gid} pending")
    if allowed is not None and value not in allowed:
        raise ValueError(f"{gid}: invalid value {value!r}; allowed {allowed}")
    return value


def _resolve_integration_start(laurie_shortcuts, integration_start):
    _require(laurie_shortcuts, "G-17", (True, False))
    if laurie_shortcuts:
        # Laurie's own start (first evaluation at the ball arrival time).
        if integration_start not in (None, "ball_arrival"):
            raise ValueError("laurie_shortcuts=True fixes integration_start='ball_arrival'")
        return "ball_arrival"
    return _require(integration_start, "NEW-1 integration_start", ("ball_arrival", "zero"))


# ---------------------------------------------------------------------------
# Motion model and PPCF (plan 4-2; LaurieOnTracking Metrica_PitchControl.py)
# ---------------------------------------------------------------------------
def time_to_intercept(cells, xy, v, params: PPCFParams, label: str = ""):
    """Arrival times (M, N): keep velocity for the reaction time, then run straight at vmax.

    NaN positions or velocities raise ValueError: plan 3-2 drops segments shorter than
    7 frames, so a NaN velocity reaching OBSO is an upstream error.
    """
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    v = np.asarray(v, dtype=np.float64).reshape(-1, 2)
    for name, arr in (("position", xy), ("velocity", v)):
        bad = np.flatnonzero(~np.isfinite(arr).all(axis=1))
        if bad.size:
            raise ValueError(f"non-finite {name} for player row(s) {bad.tolist()} {label}".rstrip())
    r_react = xy + v * params.reaction_time
    d = np.hypot(cells[:, None, 0] - r_react[None, :, 0], cells[:, None, 1] - r_react[None, :, 1])
    return params.reaction_time + d / params.vmax


def in_box(cells):
    return (cells[:, 0] <= cfg.BOX_X_MAX) & (np.abs(cells[:, 1]) <= cfg.BOX_Y_ABS_MAX)


def defender_lambdas(cells, n_def: int, gk_index: int, params: PPCFParams):
    lam = np.full((cells.shape[0], n_def), params.lambda_def)
    gk_lam = params.lambda_def * params.gk_lambda_mult
    if params.gk_lambda_box_only:
        lam[:, gk_index] = np.where(in_box(cells), gk_lam, params.lambda_def)
    else:
        lam[:, gk_index] = gk_lam
    return lam


def _intercept_prob(T, tti, sigma_t):
    # Same expression as Laurie's player.probability_intercept_ball.
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-np.pi / np.sqrt(3.0) / sigma_t * (T - tti)))


def ppcf_from_tti(t_ball, tti_att, tti_def, lam_def, params: PPCFParams, *,
                  laurie_shortcuts: bool | None = None, integration_start: str | None = None,
                  ppcf_overflow: str | None = None):
    """Integrate Spearman's eq. 3 per cell, vectorised over cells.

    t_ball (M,), tti_att (M, Na) and tti_def (M, Nd) arrival times; lam_def (M, Nd).
    Players to be ignored (offside) must already be removed from tti_att.
    Returns (ppcf_att (M,), ppcf_def (M,), not_converged (M,) bool).

    laurie_shortcuts (G-17): True copies LaurieOnTracking's shortcuts exactly (0/1 return
    when one team arrives ttc earlier; players later than the team's fastest by >= ttc
    dropped). False integrates every cell with every player.
    integration_start (NEW-1, only for laurie_shortcuts=False): 'ball_arrival' uses
    Laurie's time grid (first step at T = t_ball); 'zero' starts the grid at T = 0 and
    runs to t_ball + t_max.
    ppcf_overflow (G-46): 'keep' returns Laurie's Euler result even if att + def > 1
    (happens with the Spearman set and GK x3 in the box, lambda * dt = 0.82);
    'normalize_if_over_1' divides both by their sum in cells where the sum exceeds 1.
    """
    start_mode = _resolve_integration_start(laurie_shortcuts, integration_start)
    _require(ppcf_overflow, "G-46", ("keep", "normalize_if_over_1"))
    M = t_ball.shape[0]
    Na, Nd = tti_att.shape[1], tti_def.shape[1]
    dt = params.dt
    tol = params.converge_tol
    p_att = np.zeros(M)
    p_def = np.zeros(M)
    not_conv = np.zeros(M, dtype=bool)
    mask_att = np.ones((M, Na), dtype=bool)
    mask_def = np.ones((M, Nd), dtype=bool)
    todo = np.ones(M, dtype=bool)

    if laurie_shortcuts:
        tmin_a = tti_att.min(axis=1) if Na else np.full(M, np.inf)
        tmin_d = tti_def.min(axis=1)
        def_wins = tmin_a - np.maximum(t_ball, tmin_d) >= params.ttc_def
        att_wins = (~def_wins) & (tmin_d - np.maximum(t_ball, tmin_a) >= params.ttc_att)
        p_def[def_wins] = 1.0
        p_att[att_wins] = 1.0
        todo = ~(def_wins | att_wins)
        mask_att = (tti_att - tmin_a[:, None]) < params.ttc_att
        mask_def = (tti_def - tmin_d[:, None]) < params.ttc_def

    if start_mode == "ball_arrival":
        t0 = t_ball - dt  # Laurie: np.arange(ball_travel_time - dt, ball_travel_time + max_int_time, dt)
        t_stop = t_ball + params.t_max
    else:
        t0 = np.full(M, -dt)
        t_stop = t_ball + params.t_max
    n_arr = np.ceil((t_stop - t0) / dt).astype(np.int64)  # np.arange length

    idx = np.nonzero(todo)[0]
    ta, td, ld = tti_att[idx], tti_def[idx], lam_def[idx]
    ma, md = mask_att[idx], mask_def[idx]
    t0s, ns = t0[idx], n_arr[idx]
    pa_j = np.zeros((idx.size, Na))
    pd_j = np.zeros((idx.size, Nd))
    tot_a = np.zeros(idx.size)
    tot_d = np.zeros(idx.size)
    live = np.arange(idx.size)
    i = 1
    while live.size:
        cont = (1.0 - (tot_a[live] + tot_d[live]) > tol) & (i < ns[live])
        finished = live[~cont]
        not_conv[idx[finished[(1.0 - (tot_a[finished] + tot_d[finished]) > tol)]]] = True
        live = live[cont]
        if not live.size:
            break
        T = t0s[live] + i * dt
        rem = 1.0 - tot_a[live] - tot_d[live]
        fa = _intercept_prob(T[:, None], ta[live], params.sigma_t) * ma[live]
        fd = _intercept_prob(T[:, None], td[live], params.sigma_t) * md[live]
        pa_j[live] += rem[:, None] * fa * params.lambda_att * dt
        pd_j[live] += rem[:, None] * fd * ld[live] * dt
        tot_a[live] = pa_j[live].sum(axis=1)
        tot_d[live] = pd_j[live].sum(axis=1)
        i += 1
    p_att[idx] = tot_a
    p_def[idx] = tot_d
    if ppcf_overflow == "normalize_if_over_1":
        tot = p_att + p_def
        over = tot > 1.0
        p_att[over] /= tot[over]
        p_def[over] /= tot[over]
    return p_att, p_def, not_conv


# ---------------------------------------------------------------------------
# Offside (plan 4-2)
# ---------------------------------------------------------------------------
def offside_line(def_xy, ball_xy, half_x: float = cfg.PITCH_HALF_X) -> float:
    """min(second smallest defending x (GK included), ball x, 52.5)."""
    xs = np.sort(np.asarray(def_xy, dtype=np.float64)[:, 0])
    return float(min(xs[1], float(ball_xy[0]), half_x))


def onside_mask(att_xy, def_xy, ball_xy, carrier_index: int, *,
                exempt_ball_carrier: bool | None = None,
                tol: float = cfg.OFFSIDE_TOLERANCE):
    """True for attackers kept in PPCF; attackers with x < line - tol are excluded.

    exempt_ball_carrier (G-18): True keeps the ball carrier regardless of the line.
    """
    _require(exempt_ball_carrier, "G-18", (True, False))
    line = offside_line(def_xy, ball_xy)
    keep = np.asarray(att_xy, dtype=np.float64)[:, 0] >= line - tol
    if exempt_ball_carrier:
        keep[carrier_index] = True
    return keep


# ---------------------------------------------------------------------------
# Transition T (plan 4-2)
# ---------------------------------------------------------------------------
def transition(cells, area, ball_xy, control, sigma: float = cfg.T_SIGMA,
               alpha: float = cfg.T_ALPHA):
    """T(r) proportional to N(r; B, sigma) * C(r)^alpha * area, normalised to sum 1."""
    d2 = (cells[:, 0] - ball_xy[0]) ** 2 + (cells[:, 1] - ball_xy[1]) ** 2
    t = np.exp(-0.5 * d2 / sigma ** 2) * np.power(control, alpha) * area
    s = t.sum()
    if not s > 0:
        raise ValueError("transition weights sum to zero (C = 0 everywhere?)")
    return t / s


# ---------------------------------------------------------------------------
# Return-failure probability w and scoring S (plan 4-4)
# ---------------------------------------------------------------------------
def return_failure_prob(t_need, t_avail, c: float, s_w: float):
    """w = [sigma(z) - sigma(z0)] / sigma(-z0), denominator floored at 1e-9.

    The numerator is evaluated as sigma(-z0) - sigma(-z), which is algebraically
    identical and avoids cancellation when both logistic values are close to 1.
    """
    t_need = np.asarray(t_need, dtype=np.float64)
    t_avail = np.asarray(t_avail, dtype=np.float64)
    z = (t_need - t_avail - c) / s_w
    z0 = (-t_avail - c) / s_w
    den = np.maximum(expit(-z0), cfg.W_DENOM_FLOOR)
    return (expit(-z0) - expit(-z)) / den


def t_available(r_eval, ball_xy, tau_cell, v_ball: float = cfg.BALL_SPEED,
                v_shot: float = cfg.V_SHOT):
    r_eval = np.asarray(r_eval, dtype=np.float64)
    d_rb = np.hypot(r_eval[..., 0] - ball_xy[0], r_eval[..., 1] - ball_xy[1])
    d_rg = np.hypot(r_eval[..., 0], r_eval[..., 1])
    return d_rb / v_ball + tau_cell + d_rg / v_shot


def scoring(p_shot, xg_set, xg_empty, w, b: float):
    """S = p_shot' * [(1 - w) xG_set + w xG_empty], p_shot' = p_shot + (1 - p_shot) b w."""
    p2 = p_shot + (1.0 - p_shot) * b * w
    return p2 * ((1.0 - w) * xg_set + w * xg_empty)


# ---------------------------------------------------------------------------
# Counterfactual depths (plan 4-1)
# ---------------------------------------------------------------------------
def depth_max(ball_xy) -> float:
    return min(float(np.hypot(*ball_xy)) - cfg.DEPTH_CARRIER_GAP, cfg.DEPTH_CAP)


def depth_grid(ball_xy, step: int = cfg.DEPTH_GRID_STEP) -> np.ndarray:
    """D = {1, 3, ..., d_top}, d_top = largest odd number <= d_max (step 2).
    Step 4 (only if 4-7 triggers it): D = {1, 5, 9, ...} <= d_max (G-22 (a), D-047)."""
    if step not in (2, 4):
        raise ValueError("depth step must be 2 or 4 (G-22)")
    d_max = depth_max(ball_xy)
    if d_max < cfg.DEPTH_GRID_START:
        return np.zeros(0)
    return _odd_grid(d_max, step)


def _odd_grid(d_max: float, step: int) -> np.ndarray:
    n = int(math.floor((d_max - cfg.DEPTH_GRID_START) / step)) + 1
    return cfg.DEPTH_GRID_START + step * np.arange(n, dtype=np.float64)


def gk_position(ball_xy, d: float) -> np.ndarray:
    b = np.asarray(ball_xy, dtype=np.float64)
    return d * b / np.hypot(*b)


def observed_depth(gk_xy, ball_xy) -> float:
    """d_obs: projection of the GK onto the G->B line (plan 3-4)."""
    b = np.asarray(ball_xy, dtype=np.float64)
    return float(np.dot(np.asarray(gk_xy, dtype=np.float64), b) / np.hypot(*b))


# ---------------------------------------------------------------------------
# Frame-level curve
# ---------------------------------------------------------------------------
@dataclass
class Frame:
    """One analysis frame in plan 3-2 coordinates. Defending team includes the GK."""
    att_xy: np.ndarray  # (Na, 2)
    att_v: np.ndarray   # (Na, 2)
    def_xy: np.ndarray  # (Nd, 2)
    def_v: np.ndarray   # (Nd, 2)
    gk_index: int       # row of the defending GK in def_xy
    carrier_index: int  # row of the ball carrier in att_xy
    ball_xy: np.ndarray  # (2,)
    meta: dict = field(default_factory=dict)


def _eval_model(model: ArrayOrFn, cells, ball_xy, ball_idx, at_ball: bool, name: str):
    if callable(model):
        vals = np.asarray(model(cells), dtype=np.float64).reshape(-1).copy()
        if at_ball:
            vals[ball_idx] = float(np.asarray(model(np.asarray(ball_xy)[None, :])).reshape(-1)[0])
        return vals
    vals = np.asarray(model, dtype=np.float64).reshape(-1).copy()
    if vals.size != cells.shape[0]:
        raise ValueError(f"{name}: array must have one value per cell ({cells.shape[0]})")
    if at_ball:
        raise ValueError(f"{name}: ball_cell_eval_at_B=True needs a callable model")
    return vals


@dataclass
class _Prepared:
    cells: np.ndarray
    area: np.ndarray
    t_ball: np.ndarray
    tti_att_all: np.ndarray
    tti_def_all: np.ndarray
    lam_def: np.ndarray
    r_eval: np.ndarray
    t_avail: np.ndarray
    p_shot: np.ndarray
    xg_set: np.ndarray
    xg_empty: np.ndarray


def w_ball_speed(params: PPCFParams, rule: str | None) -> float:
    """Ball speed used in t_avail of w (G-32).

    'same_as_ppcf' uses params.ball_speed; 'fixed_15' uses 15 m/s. Both coincide when
    params.ball_speed == 15, so None is accepted only in that case.
    """
    if rule is None:
        if params.ball_speed == cfg.BALL_SPEED:
            return cfg.BALL_SPEED
        raise NotImplementedError("G-32 pending")
    _require(rule, "G-32", ("same_as_ppcf", "fixed_15"))
    return params.ball_speed if rule == "same_as_ppcf" else cfg.BALL_SPEED


def prepare_frame(frame: Frame, p_shot: ArrayOrFn, xg_set: ArrayOrFn, xg_empty: ArrayOrFn,
                  params: PPCFParams, *, ball_cell_eval_at_B: bool | None = None,
                  w_ball_speed_rule: str | None = None,
                  tau: float = cfg.TAU, v_shot: float = cfg.V_SHOT) -> _Prepared:
    """Depth-independent quantities, including the 21-player arrival-time cache."""
    _require(ball_cell_eval_at_B, "G-19", (True, False))
    v_ball_w = w_ball_speed(params, w_ball_speed_rule)
    label = f"(frame {frame.meta.get('frame_id', '?')})"
    cells, area = make_grid()
    ball = np.asarray(frame.ball_xy, dtype=np.float64)
    bidx = ball_cell_index(ball)
    t_ball = np.hypot(cells[:, 0] - ball[0], cells[:, 1] - ball[1]) / params.ball_speed
    tti_att = time_to_intercept(cells, frame.att_xy, frame.att_v, params, f"attacking {label}")
    tti_def = time_to_intercept(cells, frame.def_xy, frame.def_v, params, f"defending {label}")  # GK column overwritten per depth
    lam_def = defender_lambdas(cells, tti_def.shape[1], frame.gk_index, params)
    r_eval = cells.copy()
    if ball_cell_eval_at_B:
        r_eval[bidx] = ball
    tau_cell = np.full(cells.shape[0], tau)
    tau_cell[bidx] = cfg.TAU_CARRIER
    t_av = t_available(r_eval, ball, tau_cell, v_ball_w, v_shot)
    ps = _eval_model(p_shot, cells, ball, bidx, ball_cell_eval_at_B, "p_shot")
    xs = _eval_model(xg_set, cells, ball, bidx, ball_cell_eval_at_B, "xg_set")
    xe = _eval_model(xg_empty, cells, ball, bidx, ball_cell_eval_at_B, "xg_empty")
    return _Prepared(cells, area, t_ball, tti_att, tti_def, lam_def, r_eval, t_av, ps, xs, xe)


def evaluate_gk_state(frame: Frame, prep: _Prepared, gk_xy, gk_v, params: PPCFParams, *,
                      c: float, s_w: float, b: float,
                      laurie_shortcuts: bool | None = None, integration_start: str | None = None,
                      exempt_ball_carrier: bool | None = None,
                      ppcf_overflow: str | None = None,
                      a_radius: float = cfg.A_RADIUS, t_sigma: float = cfg.T_SIGMA,
                      t_alpha: float = cfg.T_ALPHA, return_maps: bool = False):
    """O, sum T*C and T*C-weighted mean w for one GK position/velocity."""
    gk_xy = np.asarray(gk_xy, dtype=np.float64)
    gk_v = np.asarray(gk_v, dtype=np.float64)
    def_xy = np.array(frame.def_xy, dtype=np.float64)
    def_xy[frame.gk_index] = gk_xy
    tti_def = prep.tti_def_all.copy()
    tti_def[:, frame.gk_index] = time_to_intercept(
        prep.cells, gk_xy, gk_v, params, f"GK (frame {frame.meta.get('frame_id', '?')})")[:, 0]
    keep = onside_mask(frame.att_xy, def_xy, frame.ball_xy, frame.carrier_index,
                       exempt_ball_carrier=exempt_ball_carrier)
    tti_att = prep.tti_att_all[:, keep]
    C, Cd, nc = ppcf_from_tti(prep.t_ball, tti_att, tti_def, prep.lam_def, params,
                              laurie_shortcuts=laurie_shortcuts,
                              integration_start=integration_start,
                              ppcf_overflow=ppcf_overflow)
    T = transition(prep.cells, prep.area, frame.ball_xy, C, t_sigma, t_alpha)
    t_need = dist_to_A(gk_xy[None, :], prep.r_eval, radius=a_radius) / cfg.GK_SPEED
    w = return_failure_prob(t_need, prep.t_avail, c, s_w)
    S = scoring(prep.p_shot, prep.xg_set, prep.xg_empty, w, b)
    tc = T * C
    O = float(np.sum(tc * S))
    sum_tc = float(tc.sum())
    mean_w = float(np.sum(tc * w) / sum_tc) if sum_tc > 0 else float("nan")
    out = {"O": O, "sum_TC": sum_tc, "mean_w": mean_w, "n_not_converged": int(nc.sum()),
           "n_offside": int((~keep).sum())}
    if return_maps:
        out.update({"C": C, "C_def": Cd, "T": T, "S": S, "w": w})
    return out


def counterfactual_curve(frame: Frame, p_shot: ArrayOrFn, xg_set: ArrayOrFn,
                         xg_empty: ArrayOrFn, *, c: float, s_w: float, b: float,
                         params: PPCFParams = SPEARMAN_PARAMS,
                         laurie_shortcuts: bool | None = None,
                         integration_start: str | None = None,
                         exempt_ball_carrier: bool | None = None,
                         ball_cell_eval_at_B: bool | None = None,
                         dobs_mode: str | None = None,
                         ppcf_overflow: str | None = None,
                         w_ball_speed_rule: str | None = None,
                         step: int = cfg.DEPTH_GRID_STEP,
                         a_radius: float = cfg.A_RADIUS, tau: float = cfg.TAU,
                         v_shot: float = cfg.V_SHOT, t_sigma: float = cfg.T_SIGMA,
                         t_alpha: float = cfg.T_ALPHA) -> dict:
    """O(d) over D plus the d_obs evaluation (plan 4-1, 4-5).

    dobs_mode (G-20): 'projected' evaluates p(clip(d_obs, 1, d_max)) with zero velocity;
    'observed' evaluates the observed GK position and velocity.
    """
    _require(laurie_shortcuts, "G-17", (True, False))
    _resolve_integration_start(laurie_shortcuts, integration_start)
    _require(exempt_ball_carrier, "G-18", (True, False))
    _require(dobs_mode, "G-20", ("projected", "observed"))
    _require(ppcf_overflow, "G-46", ("keep", "normalize_if_over_1"))
    depths = depth_grid(frame.ball_xy, step)
    prep = prepare_frame(frame, p_shot, xg_set, xg_empty, params,
                         ball_cell_eval_at_B=ball_cell_eval_at_B,
                         w_ball_speed_rule=w_ball_speed_rule, tau=tau, v_shot=v_shot)
    kw = dict(c=c, s_w=s_w, b=b, laurie_shortcuts=laurie_shortcuts,
              integration_start=integration_start, exempt_ball_carrier=exempt_ball_carrier,
              ppcf_overflow=ppcf_overflow, a_radius=a_radius, t_sigma=t_sigma, t_alpha=t_alpha)
    zero_v = np.zeros(2)
    rows = [evaluate_gk_state(frame, prep, gk_position(frame.ball_xy, d), zero_v, params, **kw)
            for d in depths]
    gk_obs = np.asarray(frame.def_xy[frame.gk_index], dtype=np.float64)
    d_obs = observed_depth(gk_obs, frame.ball_xy)
    d_max = depth_max(frame.ball_xy)
    d_obs_clip = float(np.clip(d_obs, cfg.DEPTH_GRID_START, d_max))
    if dobs_mode == "projected":
        obs = evaluate_gk_state(frame, prep, gk_position(frame.ball_xy, d_obs_clip), zero_v,
                                params, **kw)
    else:
        obs = evaluate_gk_state(frame, prep, gk_obs, frame.def_v[frame.gk_index], params, **kw)
    return {
        "depths": depths,
        "O": np.array([r["O"] for r in rows]),
        "sum_TC": np.array([r["sum_TC"] for r in rows]),
        "mean_w": np.array([r["mean_w"] for r in rows]),
        "n_not_converged": np.array([r["n_not_converged"] for r in rows]),
        "n_offside": np.array([r["n_offside"] for r in rows]),
        "d_max": d_max,
        "d_top": float(depths[-1]) if depths.size else float("nan"),
        "d_obs": d_obs,
        "d_obs_clipped": d_obs_clip,
        "O_obs": obs["O"],
        "sum_TC_obs": obs["sum_TC"],
        "mean_w_obs": obs["mean_w"],
        "n_not_converged_obs": obs["n_not_converged"],
        # S11 must stop if this is nonzero (cells that hit t_max before reaching 0.99).
        "n_not_converged_total": int(sum(r["n_not_converged"] for r in rows)
                                     + obs["n_not_converged"]),
    }
