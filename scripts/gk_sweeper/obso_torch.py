"""PyTorch port of the defensive OBSO counterfactual curve (plan 4-1, 4-2, 4-4, 4-7, 8).

Same inputs, outputs and switches as ``obso.counterfactual_curve`` (the CPU FP64
reference). Arithmetic runs on FP32 tensors; the cell sums of O = sum_r T*C*S, of the
transition normaliser and of the reported decompositions (sum T*C, T*C-weighted mean w)
are accumulated in FP64. No FP16, AMP or DataParallel: one process per device, frames
split between processes by the caller (``run_counterfactual --shard``).

Vectorisation: a batch of frames is expanded into "evaluations" (frame, GK slot), where
the slots are the depth grid D plus the d_obs evaluation. Arrival times of the 21 other
players are computed once per frame and shared by all slots (plan 4-7 cache); only the
GK column and the offside set (counterfactual GK included, plan 4-2) are per slot; the
onside masks are computed on the host in FP64 with obso.onside_mask. The
PPCF integration loops over time steps and is vectorised over (evaluation, cell) rows;
finished rows are frozen (zero update) and periodically compacted away, which is the
same per-cell stopping rule as the reference. LaurieOnTracking shortcuts (G-17 True) are
implemented with masks.

FP64 exception (plan 8, D-041): rows (evaluation, cell) whose shortcut test, ttc mask or
convergence test (1 - (att + def) > 0.01) came within 1e-5 of its threshold during the
FP32 integration are recomputed in FP64 (inputs rebuilt from the FP64 host arrays, same
_ppcf_rows code) and overwrite the FP32 control; their count is reported per evaluation.

Bookkeeping that is not arithmetic on the OBSO terms stays in FP64 numpy on the host:
depth grid, GK slot positions, model evaluation (callables are numpy functions) and the
integer number of time steps per cell (``ceil((t_stop - t0) / dt)``, an np.arange length
in the reference).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from . import config as cfg
from . import obso
from .config import A_RADIUS, GOAL_POST_Y
from .obso import Frame, PPCFParams, SPEARMAN_PARAMS

F32 = torch.float32
F64 = torch.float64
_EPS = 1e-12  # geometry._EPS
_INF = float("inf")

# Keys a cheap plan 5-6 variant may override (C is reused; T, w and S are recomputed).
VARIANT_KEYS = ("c", "s_w", "b", "tau", "v_shot", "a_radius", "t_sigma", "t_alpha",
                "p_shot", "xg_set", "xg_empty")
_MODEL_KEYS = ("p_shot", "xg_set", "xg_empty")


# ---------------------------------------------------------------------------
# Memory estimate (Kaggle T4, 16 GB)
# ---------------------------------------------------------------------------
def estimate_vram_bytes(batch_frames: int, n_slots: int = 31, n_att: int = 11,
                        n_def: int = 11, n_cells: int = obso.NX * obso.NY) -> int:
    """Upper estimate of peak device memory for one batch of ``batch_frames`` frames.

    Rows R = batch_frames * n_slots * n_cells (n_slots <= 30 depths + d_obs = 31, since
    d_top <= 59). Per row, during the PPCF loop (bytes):
      persistent  ta, td, ld, pa_j, pd_j          4 * (3 * n_def + 2 * n_att)
                  ma, md (float masks)            4 * (n_att + n_def)
                  t0, rem, tot_a, tot_d, cont      4 * 5,  n (int64) 8,  row index 8
      per step    sigmoid argument, sigmoid, product chain (3 live (R, N) temps / team)
                                                  4 * 3 * (n_att + n_def)
      compaction  a second copy of the persistent arrays while indexing
    Before the loop the (E, M, N) expansions of tti / masks / lambdas exist once
    (4 * 3 * (n_att + n_def) + 1 * (n_att + n_def) per row) and are freed before the
    loop's temporaries peak, so they are covered by the compaction copy term.
    Scoring (T, w, S, dist_to_A) uses ~40 (E, M) FP32/FP64 arrays: 300 bytes per row.
    The total is multiplied by 1.25 for allocator fragmentation.

    With the defaults this is ~1.57 kB per row, i.e. ~87 MB per frame (CPU check: the
    process RSS grew by ~35-40 MB per frame at batch 20, so the estimate is conservative).
    A T4 has 16 GB (~15.1 GB usable after the CUDA context); keeping 25% headroom
    (~11.3 GB) allows ~129 frames, so batch_frames = 96 is the recommended setting
    (8.4 GB); confirm with torch.cuda.max_memory_allocated() in the S10 smoke run.
    """
    na, nd = n_att, n_def
    persistent = 4 * (3 * nd + 2 * na) + 4 * (na + nd) + 4 * 5 + 8 + 8
    per_step = 4 * 3 * (na + nd)
    scoring = 300
    per_row = 2 * persistent + per_step + scoring
    rows = batch_frames * n_slots * n_cells
    return int(1.25 * per_row * rows)


# ---------------------------------------------------------------------------
# Geometry (port of geometry.dist_to_A)
# ---------------------------------------------------------------------------
def _cross(ax, ay, bx, by):
    return ax * by - ay * bx


def _point_in_triangle(px, py, ax, ay, bx, by, cx, cy, tol: float = 1e-9):
    d1 = _cross(bx - ax, by - ay, px - ax, py - ay)
    d2 = _cross(cx - bx, cy - by, px - bx, py - by)
    d3 = _cross(ax - cx, ay - cy, px - cx, py - cy)
    area2 = _cross(bx - ax, by - ay, cx - ax, cy - ay)
    nondegen = torch.abs(area2) > _EPS
    has_neg = (d1 < -tol) | (d2 < -tol) | (d3 < -tol)
    has_pos = (d1 > tol) | (d2 > tol) | (d3 > tol)
    return nondegen & ~(has_neg & has_pos)


def _dist_to_clipped_segment(gx, gy, px, py, qx, qy, radius):
    dx, dy = qx - px, qy - py
    a = dx * dx + dy * dy
    b = 2.0 * (px * dx + py * dy)
    c = px * px + py * py - radius * radius
    zero_len = a <= _EPS
    a_safe = torch.where(zero_len, torch.ones_like(a), a)
    disc = b * b - 4.0 * a_safe * c
    sq = torch.sqrt(torch.clamp(disc, min=0.0))
    t1 = (-b - sq) / (2.0 * a_safe)
    t2 = (-b + sq) / (2.0 * a_safe)
    lo = torch.clamp(t1, min=0.0)
    hi = torch.clamp(t2, max=1.0)
    empty = (disc < 0.0) | (lo > hi)
    lo = torch.where(zero_len, torch.zeros_like(lo), lo)
    hi = torch.where(zero_len, torch.zeros_like(hi), hi)
    empty = torch.where(zero_len, c > 0.0, empty)
    t = ((gx - px) * dx + (gy - py) * dy) / a_safe
    t = torch.minimum(torch.maximum(t, lo), torch.maximum(lo, hi))
    ex = px + t * dx - gx
    ey = py + t * dy - gy
    d = torch.hypot(ex, ey)
    return torch.where(empty, torch.full_like(d, _INF), d)


def dist_to_A_torch(gx, gy, rx, ry, radius: float = A_RADIUS, post_y: float = GOAL_POST_Y):
    """Same candidate set as geometry.dist_to_A; inputs are broadcastable tensors."""
    gx, gy, rx, ry = torch.broadcast_tensors(gx, gy, rx, ry)
    z = torch.zeros_like(rx)
    p1x, p1y, p2x, p2y = z, z - post_y, z, z + post_y
    in_tri = _point_in_triangle(gx, gy, rx, ry, p1x, p1y, p2x, p2y)
    gn = torch.hypot(gx, gy)
    in_disk = gn <= radius + 1e-12
    inside = in_tri & in_disk
    d_e1 = _dist_to_clipped_segment(gx, gy, rx, ry, p1x, p1y, radius)
    d_e2 = _dist_to_clipped_segment(gx, gy, rx, ry, p2x, p2y, radius)
    d_e3 = _dist_to_clipped_segment(gx, gy, p1x, p1y, p2x, p2y, radius)
    d = torch.minimum(torch.minimum(d_e1, d_e2), d_e3)
    gn_safe = torch.where(gn > _EPS, gn, torch.ones_like(gn))
    qx = radius * gx / gn_safe
    qy = radius * gy / gn_safe
    q_in = _point_in_triangle(qx, qy, rx, ry, p1x, p1y, p2x, p2y) & (gn > _EPS)
    d_arc = torch.where(q_in, torch.abs(gn - radius), torch.full_like(gn, _INF))
    d = torch.minimum(d, d_arc)
    return torch.where(inside, torch.zeros_like(d), d)


# ---------------------------------------------------------------------------
# w (plan 4-4) in a cancellation-free form
# ---------------------------------------------------------------------------
def return_failure_prob_torch(t_need, t_avail, c: float, s_w: float):
    """w = [sigma(z) - sigma(z0)] / max(sigma(-z0), 1e-9), as in obso.return_failure_prob.

    Algebraically sigma(z) - sigma(z0) = sigma(z) * sigma(-z0) * (1 - exp(z0 - z)) with
    z0 - z = -t_need / s_w, so
        w = sigma(z) * (-expm1(-t_need / s_w)) * min(1, sigma(-z0) / 1e-9).
    The reference uses sigma(-z0) - sigma(-z), which is exact in FP64 but cancels in
    FP32 when both are ~1 (absolute error ~6e-8 in w); this form has none.
    """
    z = (t_need - t_avail - c) / s_w
    z0 = (-t_avail - c) / s_w
    den_ratio = torch.clamp(torch.sigmoid(-z0) / cfg.W_DENOM_FLOOR, max=1.0)
    return torch.sigmoid(z) * (-torch.expm1(-t_need / s_w)) * den_ratio


# ---------------------------------------------------------------------------
# Switch validation (reuses obso)
# ---------------------------------------------------------------------------
def _validate_switches(params, laurie_shortcuts, integration_start, exempt_ball_carrier,
                       ball_cell_eval_at_B, dobs_mode, ppcf_overflow, w_ball_speed_rule):
    """Same order and messages as obso.counterfactual_curve + prepare_frame."""
    obso._require(laurie_shortcuts, "G-17", (True, False))
    start = obso._resolve_integration_start(laurie_shortcuts, integration_start)
    obso._require(exempt_ball_carrier, "G-18", (True, False))
    obso._require(dobs_mode, "G-20", ("projected", "observed"))
    obso._require(ppcf_overflow, "G-46", ("keep", "normalize_if_over_1"))
    return start


def _validate_variants(variants):
    out = []
    names = set()
    for v in variants:
        v = dict(v)
        name = v.pop("name", None)
        if not isinstance(name, str) or not name:
            raise ValueError("each variant needs a non-empty 'name'")
        if name in names:
            raise ValueError(f"duplicate variant name {name!r}")
        bad = set(v) - set(VARIANT_KEYS)
        if bad:
            raise ValueError(f"variant {name!r}: unsupported keys {sorted(bad)}; allowed {VARIANT_KEYS}")
        names.add(name)
        out.append((name, v))
    return out


# ---------------------------------------------------------------------------
# Host-side per-frame preparation (FP64 numpy bookkeeping)
# ---------------------------------------------------------------------------
@dataclass
class _HostPrep:
    depths: np.ndarray
    d_max: float
    d_obs: float
    d_obs_clip: float
    slot_xy: np.ndarray     # (S, 2): depth grid then the d_obs slot
    slot_v: np.ndarray      # (S, 2)
    ball: np.ndarray
    bidx: int
    r_eval: np.ndarray      # (M, 2)
    n_steps: np.ndarray     # (M,) int64
    att_xy: np.ndarray
    att_v: np.ndarray
    out_xy: np.ndarray      # defenders without the GK
    out_v: np.ndarray
    carrier: int
    models: dict            # name -> (M,) float64
    onside: np.ndarray | None = None  # (S, Na) bool, obso.onside_mask per slot (FP64)


def _check_finite(xy, v, label):
    """Same check and message as obso.time_to_intercept."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    v = np.asarray(v, dtype=np.float64).reshape(-1, 2)
    for name, arr in (("position", xy), ("velocity", v)):
        bad = np.flatnonzero(~np.isfinite(arr).all(axis=1))
        if bad.size:
            raise ValueError(f"non-finite {name} for player row(s) {bad.tolist()} {label}".rstrip())


def _frame_model(model, k):
    return model[k] if isinstance(model, (list, tuple)) else model


def _eval_models(models: dict, k, cells, ball, bidx, at_ball):
    return {n: obso._eval_model(_frame_model(m, k), cells, ball, bidx, at_ball, n)
            for n, m in models.items()}


def _host_prep(frame: Frame, k: int, models: dict, params: PPCFParams, start_mode: str,
               at_ball: bool, dobs_mode: str, step: int, cells,
               exempt: bool | None = None) -> _HostPrep:
    depths = obso.depth_grid(frame.ball_xy, step)
    label = f"(frame {frame.meta.get('frame_id', '?')})"
    ball = np.asarray(frame.ball_xy, dtype=np.float64)
    bidx = obso.ball_cell_index(ball)
    _check_finite(frame.att_xy, frame.att_v, f"attacking {label}")
    _check_finite(frame.def_xy, frame.def_v, f"defending {label}")
    r_eval = cells.copy()
    if at_ball:
        r_eval[bidx] = ball
    mv = _eval_models(models, k, cells, ball, bidx, at_ball)
    # Number of time-grid points per cell: identical FP64 expression to the reference.
    t_ball = np.hypot(cells[:, 0] - ball[0], cells[:, 1] - ball[1]) / params.ball_speed
    t0 = t_ball - params.dt if start_mode == "ball_arrival" else np.full(t_ball.shape, -params.dt)
    n_steps = np.ceil((t_ball + params.t_max - t0) / params.dt).astype(np.int64)
    def_xy = np.asarray(frame.def_xy, dtype=np.float64)
    def_v = np.asarray(frame.def_v, dtype=np.float64)
    g = frame.gk_index
    gk_obs = def_xy[g]
    d_obs = obso.observed_depth(gk_obs, ball)
    d_max = obso.depth_max(ball)
    d_obs_clip = float(np.clip(d_obs, cfg.DEPTH_GRID_START, d_max))
    slot_xy = [obso.gk_position(ball, d) for d in depths]
    slot_v = [np.zeros(2) for _ in depths]
    if dobs_mode == "projected":
        slot_xy.append(obso.gk_position(ball, d_obs_clip))
        slot_v.append(np.zeros(2))
    else:
        slot_xy.append(gk_obs.copy())
        slot_v.append(def_v[g].copy())
    out = np.ones(def_xy.shape[0], dtype=bool)
    out[g] = False
    slot_xy = np.array(slot_xy).reshape(-1, 2)
    att_xy = np.asarray(frame.att_xy, np.float64).reshape(-1, 2)
    onside = None
    if exempt is not None:
        # Offside (plan 4-2) in FP64 on the host with the reference function: the slot GK
        # replaces the observed GK in the defending positions, as in obso.evaluate_gk_state.
        onside = np.empty((slot_xy.shape[0], att_xy.shape[0]), dtype=bool)
        for j, gxy in enumerate(slot_xy):
            dxy = def_xy.copy()
            dxy[g] = gxy
            onside[j] = obso.onside_mask(att_xy, dxy, ball, int(frame.carrier_index),
                                         exempt_ball_carrier=exempt)
    return _HostPrep(depths, d_max, d_obs, d_obs_clip, slot_xy,
                     np.array(slot_v).reshape(-1, 2), ball, bidx, r_eval, n_steps,
                     att_xy, np.asarray(frame.att_v, np.float64).reshape(-1, 2),
                     def_xy[out], def_v[out], int(frame.carrier_index), mv, onside)


def _pad(arrs, n, fill=0.0):
    out = np.full((len(arrs), n, 2), fill)
    present = np.zeros((len(arrs), n), dtype=bool)
    for i, a in enumerate(arrs):
        out[i, :a.shape[0]] = a
        present[i, :a.shape[0]] = True
    return out, present


# ---------------------------------------------------------------------------
# PPCF integration on rows
# ---------------------------------------------------------------------------
def _ppcf_rows(t_ball, n_steps, ta, ma, td, md, ld, params: PPCFParams, laurie: bool,
               start_mode: str, overflow: str, compact_frac: float = 0.75,
               margin: float = cfg.FP64_RECOMPUTE_MARGIN):
    """Rows = (evaluation, cell). ta/td: (R, N) arrival times (inf = absent/offside),
    ma/md: (R, N) bool masks, ld: (R, Nd) defender lambdas. Returns p_att, p_def (R,)
    in the dtype of ``ta``, not_converged (R,) bool and near (R,) bool, following
    obso.ppcf_from_tti cell by cell.

    near (D-041): the row came within ``margin`` of a yes/no decision threshold, i.e.
    the shortcut tests (defence / attack wins by ttc), a player's ttc mask, or the
    convergence test 1 - (att + def) > 1 - 0.99 at any evaluated step. Those rows are
    recomputed in FP64 by the caller; the arithmetic here is dtype-agnostic so the FP64
    pass runs this same code."""
    dev = ta.device
    dtype = ta.dtype
    R, Na = ta.shape
    dt = params.dt
    tol = params.converge_tol
    kcoef = math.pi / math.sqrt(3.0) / params.sigma_t
    p_att = torch.zeros(R, dtype=dtype, device=dev)
    p_def = torch.zeros(R, dtype=dtype, device=dev)
    not_conv = torch.zeros(R, dtype=torch.bool, device=dev)
    near = torch.zeros(R, dtype=torch.bool, device=dev)
    if laurie:
        tmin_a = ta.amin(dim=1) if Na else torch.full((R,), _INF, dtype=dtype, device=dev)
        tmin_d = td.amin(dim=1)
        gap_d = (tmin_a - torch.maximum(t_ball, tmin_d)) - params.ttc_def
        gap_a = (tmin_d - torch.maximum(t_ball, tmin_a)) - params.ttc_att
        def_wins = gap_d >= 0
        att_wins = (~def_wins) & (gap_a >= 0)
        near |= (torch.abs(gap_d) <= margin) | (torch.abs(gap_a) <= margin)
        p_def[def_wins] = 1.0
        p_att[att_wins] = 1.0
        todo = ~(def_wins | att_wins)
        gap_ma = (ta - tmin_a[:, None]) - params.ttc_att
        gap_md = (td - tmin_d[:, None]) - params.ttc_def
        near |= todo & (((torch.abs(gap_ma) <= margin) & ma).any(dim=1)
                        | ((torch.abs(gap_md) <= margin) & md).any(dim=1))
        ma = ma & (gap_ma < 0)
        md = md & (gap_md < 0)
    else:
        todo = torch.ones(R, dtype=torch.bool, device=dev)

    idx = torch.nonzero(todo).squeeze(1)
    if start_mode == "ball_arrival":
        t0 = t_ball[idx] - dt
    else:
        t0 = torch.full((idx.numel(),), -dt, dtype=dtype, device=dev)
    ns = n_steps[idx]
    ta_l, td_l, ld_l = ta[idx], td[idx], ld[idx]
    ma_l, md_l = ma[idx].to(dtype), md[idx].to(dtype)
    pa_j = torch.zeros_like(ta_l)
    pd_j = torch.zeros_like(td_l)
    tot_a = torch.zeros(idx.numel(), dtype=dtype, device=dev)
    tot_d = torch.zeros_like(tot_a)
    near_l = torch.zeros(idx.numel(), dtype=torch.bool, device=dev)

    def write_back(sel):
        rows = idx[sel]
        a, d = tot_a[sel], tot_d[sel]
        p_att[rows] = a
        p_def[rows] = d
        not_conv[rows] = (1.0 - (a + d)) > tol
        near[rows] |= near_l[sel]

    i = 1
    while idx.numel():
        gap = (1.0 - (tot_a + tot_d)) - tol
        near_l |= torch.abs(gap) <= margin
        cont = (gap > 0) & (i < ns)
        n_cont = int(cont.sum())
        if n_cont == 0:
            break
        if n_cont < compact_frac * idx.numel():
            write_back(~cont)
            idx, t0, ns = idx[cont], t0[cont], ns[cont]
            ta_l, td_l, ld_l, ma_l, md_l = ta_l[cont], td_l[cont], ld_l[cont], ma_l[cont], md_l[cont]
            pa_j, pd_j, tot_a, tot_d = pa_j[cont], pd_j[cont], tot_a[cont], tot_d[cont]
            near_l = near_l[cont]
            cont = torch.ones(idx.numel(), dtype=torch.bool, device=dev)
        T = t0 + i * dt
        rem = (1.0 - tot_a - tot_d) * cont  # finished rows get a zero update (frozen)
        fa = torch.sigmoid(kcoef * (T[:, None] - ta_l)) * ma_l
        fd = torch.sigmoid(kcoef * (T[:, None] - td_l)) * md_l
        pa_j += rem[:, None] * fa * params.lambda_att * dt
        pd_j += rem[:, None] * fd * ld_l * dt
        tot_a = pa_j.sum(dim=1)
        tot_d = pd_j.sum(dim=1)
        i += 1
    if idx.numel():
        write_back(torch.ones(idx.numel(), dtype=torch.bool, device=dev))
    if overflow == "normalize_if_over_1":
        tot = p_att + p_def
        over = tot > 1.0
        p_att = torch.where(over, p_att / tot, p_att)
        p_def = torch.where(over, p_def / tot, p_def)
    return p_att, p_def, not_conv, near


# ---------------------------------------------------------------------------
# Batch evaluation
# ---------------------------------------------------------------------------
def _t(x, dev, dtype=F32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=dev)


def _score(C, fe, ctx, *, c, s_w, b, tau, v_shot, a_radius, t_sigma, t_alpha, models):
    """O, sum T*C and mean w for every evaluation (FP64 cell sums)."""
    d2 = ctx["d2_ball"]                                     # (F, M)
    g = torch.exp(-0.5 * d2 / t_sigma ** 2)
    t_raw = g[fe] * torch.pow(C, t_alpha) * ctx["area"]     # (E, M) FP32
    s = t_raw.to(F64).sum(dim=1)
    if not bool((s > 0).all()):
        raise ValueError("transition weights sum to zero (C = 0 everywhere?)")
    T = t_raw.to(F64) / s[:, None]
    tau_cell = torch.full_like(ctx["d_rb"], tau)
    tau_cell[ctx["frame_ar"], ctx["bidx"]] = cfg.TAU_CARRIER
    t_av = ctx["d_rb"] / ctx["v_ball_w"] + tau_cell + ctx["d_rg"] / v_shot  # (F, M)
    rx, ry = ctx["r_eval"][..., 0][fe], ctx["r_eval"][..., 1][fe]
    gx, gy = ctx["gk_xy"][:, 0:1], ctx["gk_xy"][:, 1:2]
    t_need = dist_to_A_torch(gx, gy, rx, ry, radius=a_radius) / cfg.GK_SPEED
    w = return_failure_prob_torch(t_need, t_av[fe], c, s_w)
    ps, xs, xe = (models[n][fe] for n in _MODEL_KEYS)
    S = (ps + (1.0 - ps) * b * w) * ((1.0 - w) * xs + w * xe)
    tc = T * C.to(F64)
    O = (tc * S.to(F64)).sum(dim=1)
    sum_tc = tc.sum(dim=1)
    num_w = (tc * w.to(F64)).sum(dim=1)
    mean_w = torch.where(sum_tc > 0, num_w / torch.where(sum_tc > 0, sum_tc, 1.0),
                         torch.full_like(sum_tc, float("nan")))
    return O, sum_tc, mean_w


def _defender_lambdas(cx, cy, params: PPCFParams, no: int, dtype):
    """(K, 1 + no) lambdas for cells (cx, cy); GK column first, following the box rule."""
    lam_gk_all = params.lambda_def * params.gk_lambda_mult
    if params.gk_lambda_box_only:
        box = (cx <= cfg.BOX_X_MAX) & (torch.abs(cy) <= cfg.BOX_Y_ABS_MAX)
        lam_gk = torch.where(box, torch.full(cx.shape, lam_gk_all, dtype=dtype, device=cx.device),
                             torch.full(cx.shape, params.lambda_def, dtype=dtype, device=cx.device))
    else:
        lam_gk = torch.full(cx.shape, lam_gk_all, dtype=dtype, device=cx.device)
    return torch.cat([lam_gk[:, None], torch.full((cx.shape[0], no), params.lambda_def,
                                                  dtype=dtype, device=cx.device)], dim=1)


def _ppcf_rows_fp64(rows, fe, M, preps, cells_np, keep, params: PPCFParams, sw: dict,
                    n_steps_rows, na: int, no: int):
    """FP64 recomputation of selected (evaluation, cell) rows (D-041).

    Arrival times, t_ball and lambdas of the selected rows are rebuilt from the FP64
    host arrays with the same expressions as the FP32 batch path, then integrated by the
    same _ppcf_rows. The offside set ``keep`` (E, Na) is the batch's own. Returns the
    attacking control (K,) FP64 and not_converged (K,) bool."""
    dev = rows.device
    e = rows // M
    m = rows % M
    f = fe[e]

    def t64(x):
        return torch.as_tensor(np.asarray(x), dtype=F64, device=dev)

    cells = t64(cells_np)
    cx, cy = cells[m, 0], cells[m, 1]                                   # (K,)
    att_xy, att_p = _pad([p.att_xy for p in preps], na)
    att_v, _ = _pad([p.att_v for p in preps], na)
    out_xy, out_p = _pad([p.out_xy for p in preps], no)
    out_v, _ = _pad([p.out_v for p in preps], no)
    att_xy, att_v, out_xy, out_v = (t64(a)[f] for a in (att_xy, att_v, out_xy, out_v))
    att_p = torch.as_tensor(att_p, device=dev)[f]
    out_p = torch.as_tensor(out_p, device=dev)[f]
    ball = t64(np.stack([p.ball for p in preps]))[f]                    # (K, 2)
    gk_xy = t64(np.concatenate([p.slot_xy for p in preps]))[e]          # (K, 2)
    gk_v = t64(np.concatenate([p.slot_v for p in preps]))[e]
    rt, vmax = params.reaction_time, params.vmax

    def tti(xy, v):  # xy, v (K, N, 2) -> (K, N); same expression as _run_batch.tti
        rr = xy + v * rt
        d = torch.hypot(cx[:, None] - rr[..., 0], cy[:, None] - rr[..., 1])
        return rt + d / vmax

    t_ball = torch.hypot(cx - ball[:, 0], cy - ball[:, 1]) / params.ball_speed
    kp = keep[e]
    ta = torch.where(kp & att_p, tti(att_xy, att_v), _INF)
    ma = kp
    td = torch.cat([tti(gk_xy[:, None, :], gk_v[:, None, :]),
                    torch.where(out_p, tti(out_xy, out_v), _INF)], dim=1)
    md = torch.cat([torch.ones_like(out_p[:, :1]), out_p], dim=1)
    ld = _defender_lambdas(cx, cy, params, no, F64)
    pa, _, nc, _ = _ppcf_rows(t_ball, n_steps_rows[rows], ta, ma, td, md, ld, params,
                              sw["laurie"], sw["start"], sw["overflow"])
    return pa, nc


def _run_batch(preps: list, frames_idx: list, params: PPCFParams, sw: dict, sk: dict,
               variants: list, var_models: dict, dev, cells_np, area_np, v_ball_w: float):
    F = len(preps)
    M = cells_np.shape[0]
    n_slots = [p.slot_xy.shape[0] for p in preps]
    fe_np = np.repeat(np.arange(F), n_slots)
    fe = torch.as_tensor(fe_np, device=dev)
    E = fe_np.size
    cells = _t(cells_np, dev)
    cx, cy = cells[:, 0], cells[:, 1]
    # Fixed padding width (11 attackers, 10 outfield defenders) so that FP32 reductions
    # over players do not depend on which frames share a batch.
    na = max([cfg.PLAYERS_PER_TEAM] + [p.att_xy.shape[0] for p in preps])
    no = max([cfg.PLAYERS_PER_TEAM - 1] + [p.out_xy.shape[0] for p in preps])
    att_xy, att_p = _pad([p.att_xy for p in preps], na)
    att_v, _ = _pad([p.att_v for p in preps], na)
    out_xy, out_p = _pad([p.out_xy for p in preps], no)
    out_v, _ = _pad([p.out_v for p in preps], no)
    att_xy, att_v, out_xy, out_v = (_t(a, dev) for a in (att_xy, att_v, out_xy, out_v))
    att_p, out_p = torch.as_tensor(att_p, device=dev), torch.as_tensor(out_p, device=dev)
    ball = _t(np.stack([p.ball for p in preps]), dev)                  # (F, 2)
    gk_xy = _t(np.concatenate([p.slot_xy for p in preps]), dev)        # (E, 2)
    gk_v = _t(np.concatenate([p.slot_v for p in preps]), dev)
    rt, vmax = params.reaction_time, params.vmax

    def tti(xy, v):  # xy, v (..., N, 2) -> (..., M, N)
        rr = xy + v * rt
        d = torch.hypot(cx[:, None] - rr[..., None, :, 0], cy[:, None] - rr[..., None, :, 1])
        return rt + d / vmax

    t_ball = torch.hypot(cx[None] - ball[:, 0:1], cy[None] - ball[:, 1:2]) / params.ball_speed
    tti_att = torch.where(att_p[:, None, :], tti(att_xy, att_v), _INF)  # (F, M, Na)
    tti_out = torch.where(out_p[:, None, :], tti(out_xy, out_v), _INF)  # (F, M, No)
    tti_gk = tti(gk_xy[:, None, :], gk_v[:, None, :])[..., 0]           # (E, M)

    # Offside (plan 4-2): onside masks computed on the host in FP64 by obso.onside_mask
    # (line = min(2nd smallest defending x incl. the slot GK, ball x, 52.5)), padded.
    if any(p.onside is None for p in preps):
        raise ValueError("_host_prep must be called with exempt=... for the batch path")
    keep_np = np.zeros((E, na), dtype=bool)
    pos = 0
    for p in preps:
        keep_np[pos:pos + p.onside.shape[0], :p.onside.shape[1]] = p.onside
        pos += p.onside.shape[0]
    keep = torch.as_tensor(keep_np, device=dev) & att_p[fe]
    n_offside = (att_p[fe] & ~keep).sum(dim=1)

    lam = _defender_lambdas(cx, cy, params, no, F32)  # (M, Nd)

    nd = 1 + no
    ta = torch.where(keep[:, None, :], tti_att[fe], _INF).reshape(E * M, na)
    ma = keep[:, None, :].expand(E, M, na).reshape(E * M, na)
    td = torch.cat([tti_gk[..., None], tti_out[fe]], dim=2).reshape(E * M, nd)
    dp = torch.cat([torch.ones(F, 1, dtype=torch.bool, device=dev), out_p], dim=1)
    md = dp[fe][:, None, :].expand(E, M, nd).reshape(E * M, nd)
    ld = lam[None].expand(E, M, nd).reshape(E * M, nd)
    n_steps = torch.as_tensor(np.stack([p.n_steps for p in preps]), device=dev)
    n_steps_rows = n_steps[fe].reshape(-1)
    C, _, nc, near = _ppcf_rows(t_ball[fe].reshape(-1), n_steps_rows, ta, ma, td, md, ld,
                                params, sw["laurie"], sw["start"], sw["overflow"])
    del ta, ma, td, md, ld
    rows = torch.nonzero(near).squeeze(1) if sw["fp64_recompute"] else near[:0].nonzero().squeeze(1)
    if rows.numel():
        # D-041: rows within 1e-5 of a decision threshold are recomputed in FP64 from the
        # FP64 host inputs with the same row inputs and the same _ppcf_rows code.
        C64, nc64 = _ppcf_rows_fp64(rows, fe, M, preps, cells_np, keep, params, sw,
                                    n_steps_rows, na, no)
        C[rows] = C64.to(F32)
        nc[rows] = nc64
    n_fp64 = torch.zeros(E * M, dtype=torch.int64, device=dev)
    n_fp64[rows] = 1
    n_fp64 = n_fp64.view(E, M).sum(dim=1)
    C = C.view(E, M)
    nc = nc.view(E, M).sum(dim=1)

    r_eval = _t(np.stack([p.r_eval for p in preps]), dev)              # (F, M, 2)
    ctx = dict(
        d2_ball=(cx[None] - ball[:, 0:1]) ** 2 + (cy[None] - ball[:, 1:2]) ** 2,
        area=_t(area_np, dev), gk_xy=gk_xy, r_eval=r_eval,
        d_rb=torch.hypot(r_eval[..., 0] - ball[:, 0:1], r_eval[..., 1] - ball[:, 1:2]),
        d_rg=torch.hypot(r_eval[..., 0], r_eval[..., 1]),
        frame_ar=torch.arange(F, device=dev),
        bidx=torch.as_tensor([p.bidx for p in preps], device=dev),
        v_ball_w=v_ball_w,
    )
    main_models = {n: _t(np.stack([p.models[n] for p in preps]), dev) for n in _MODEL_KEYS}
    res = {"main": _score(C, fe, ctx, models=main_models, **sk["score"])}
    for name, ov in variants:
        kw = dict(sk["score"])
        kw.update({k: v for k, v in ov.items() if k not in _MODEL_KEYS})
        mods = dict(main_models)
        for n in _MODEL_KEYS:
            if n in ov:
                mods[n] = _t(np.stack([var_models[name][fi][n] for fi in frames_idx]), dev)
        res[name] = _score(C, fe, ctx, models=mods, **kw)
    out = {k: tuple(t.cpu().numpy() for t in v) for k, v in res.items()}
    return out, nc.cpu().numpy(), n_offside.cpu().numpy(), n_fp64.cpu().numpy(), n_slots


def counterfactual_curves(frames: Sequence[Frame], p_shot, xg_set, xg_empty, *,
                          c: float, s_w: float, b: float,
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
                          t_alpha: float = cfg.T_ALPHA,
                          device: str = "cpu", batch_size: int = 16,
                          variants: Sequence[dict] = (),
                          fp64_recompute: bool = True) -> list:
    """obso.counterfactual_curve for many frames; one dict per frame with the same keys.

    Models (p_shot, xg_set, xg_empty) take the reference's ArrayOrFn, or a list with one
    ArrayOrFn per frame. ``variants``: cheap plan 5-6 variants, each a dict with a 'name'
    and overrides from VARIANT_KEYS; they reuse C and add result['variants'][name] =
    {'O', 'sum_TC', 'mean_w', 'O_obs'}. The variant list itself is pending (G-30, G-31).

    D-041: (evaluation, cell) rows whose PPCF shortcut / ttc-mask / convergence test came
    within cfg.FP64_RECOMPUTE_MARGIN of its threshold are recomputed in FP64; the counts
    are returned as 'n_fp64_recomputed' (per grid depth), '_obs' and '_total'.
    ``fp64_recompute=False`` disables this and exists for diagnostics only.
    """
    start = _validate_switches(params, laurie_shortcuts, integration_start,
                               exempt_ball_carrier, ball_cell_eval_at_B, dobs_mode,
                               ppcf_overflow, w_ball_speed_rule)
    obso.depth_grid((cfg.PITCH_HALF_X, 0.0), step)  # G-22 check before any work
    obso._require(ball_cell_eval_at_B, "G-19", (True, False))
    v_ball_w = obso.w_ball_speed(params, w_ball_speed_rule)
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    var = _validate_variants(variants)
    dev = torch.device(device)
    cells, area = obso.make_grid()
    models = {"p_shot": p_shot, "xg_set": xg_set, "xg_empty": xg_empty}
    sw = dict(laurie=laurie_shortcuts, start=start, overflow=ppcf_overflow,
              fp64_recompute=bool(fp64_recompute))
    sk = dict(exempt=exempt_ball_carrier,
              score=dict(c=c, s_w=s_w, b=b, tau=tau, v_shot=v_shot, a_radius=a_radius,
                         t_sigma=t_sigma, t_alpha=t_alpha))
    results = []
    with torch.no_grad():
        for lo in range(0, len(frames), batch_size):
            idx = list(range(lo, min(lo + batch_size, len(frames))))
            preps = [_host_prep(frames[k], k, models, params, start, ball_cell_eval_at_B,
                                dobs_mode, step, cells, exempt=sk["exempt"]) for k in idx]
            var_models = {}
            for name, ov in var:
                mo = {n: ov[n] for n in _MODEL_KEYS if n in ov}
                if mo:
                    var_models[name] = {k: _eval_models(mo, k, cells, p.ball, p.bidx,
                                                        ball_cell_eval_at_B)
                                        for k, p in zip(idx, preps)}
            out, nc, noff, nfp, n_slots = _run_batch(preps, idx, params, sw, sk, var,
                                                     var_models, dev, cells, area, v_ball_w)
            pos = 0
            for j, p in enumerate(preps):
                s = slice(pos, pos + n_slots[j])
                g = slice(pos, pos + n_slots[j] - 1)
                o = pos + n_slots[j] - 1
                O, stc, mw = out["main"]
                r = {
                    "depths": p.depths,
                    "O": O[g].copy(), "sum_TC": stc[g].copy(), "mean_w": mw[g].copy(),
                    "n_not_converged": nc[g].astype(np.int64),
                    "n_offside": noff[g].astype(np.int64),
                    "d_max": p.d_max,
                    "d_top": float(p.depths[-1]) if p.depths.size else float("nan"),
                    "d_obs": p.d_obs, "d_obs_clipped": p.d_obs_clip,
                    "O_obs": float(O[o]), "sum_TC_obs": float(stc[o]),
                    "mean_w_obs": float(mw[o]),
                    "n_not_converged_obs": int(nc[o]),
                    "n_not_converged_total": int(nc[s].sum()),
                    "n_fp64_recomputed": nfp[g].astype(np.int64),
                    "n_fp64_recomputed_obs": int(nfp[o]),
                    "n_fp64_recomputed_total": int(nfp[s].sum()),
                }
                if var:
                    r["variants"] = {name: {"O": out[name][0][g].copy(),
                                            "sum_TC": out[name][1][g].copy(),
                                            "mean_w": out[name][2][g].copy(),
                                            "O_obs": float(out[name][0][o])}
                                     for name, _ in var}
                results.append(r)
                pos += n_slots[j]
    return results


def counterfactual_curve(frame: Frame, p_shot, xg_set, xg_empty, *, c: float, s_w: float,
                         b: float, device: str = "cpu", variants: Sequence[dict] = (),
                         **kw) -> dict:
    """Single-frame form with obso.counterfactual_curve's signature (+ device, variants)."""
    return counterfactual_curves([frame], p_shot, xg_set, xg_empty, c=c, s_w=s_w, b=b,
                                 device=device, batch_size=1, variants=variants, **kw)[0]


# ---------------------------------------------------------------------------
# Input adapters: S02 frames (<mid>_frames.parquet + <mid>_players.npz), S03 sb_lookup.npz
# ---------------------------------------------------------------------------
def load_match_frames(frames_parquet, players_npz) -> list:
    """Frames of one match in load_frames.build_frames order (GK = defending row 0).

    Rows padded by build_frames (empty player id) are absent players and are dropped;
    a present player with a non-finite velocity is kept so that the OBSO code raises.
    """
    import pandas as pd

    df = pd.read_parquet(frames_parquet)
    z = np.load(players_npz, allow_pickle=False)
    uids = z["frame_uid"].astype(str)
    if not np.array_equal(uids, df["frame_uid"].to_numpy(dtype=str)):
        raise ValueError(f"{players_npz}: frame_uid order differs from {frames_parquet}")
    frames = []
    for i, row in enumerate(df.itertuples(index=False)):
        dpres = z["def_pid"][i] != ""
        apres = z["att_pid"][i] != ""
        if not dpres[0]:
            raise ValueError(f"frame {row.frame_uid}: defending GK row missing")
        apid = z["att_pid"][i][apres]
        hit = np.flatnonzero(apid == str(row.carrier_pid))
        if hit.size != 1:
            raise ValueError(f"frame {row.frame_uid}: carrier {row.carrier_pid} not among attackers")
        def_xy = z["def_xy"][i][dpres]
        if not np.allclose(def_xy[0], [row.gk_x, row.gk_y], equal_nan=True):
            raise ValueError(f"frame {row.frame_uid}: defending row 0 is not the GK")
        frames.append(Frame(
            att_xy=z["att_xy"][i][apres], att_v=z["att_v"][i][apres],
            def_xy=def_xy, def_v=z["def_v"][i][dpres], gk_index=0,
            carrier_index=int(hit[0]), ball_xy=np.array([row.ball_x, row.ball_y], float),
            meta={"frame_id": row.frame_uid, "frame_uid": row.frame_uid,
                  "match_id": row.match_id}))
    return frames


class _GridModel:
    """Callable model backed by grid values plus a per-frame value at B (G-19 True)."""

    def __init__(self, grid_values, value_at_B=None):
        self.grid = np.asarray(grid_values, dtype=np.float64).reshape(-1)
        self.at_B = value_at_B

    def __call__(self, xy):
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        if xy.shape[0] == self.grid.size:
            return self.grid
        if xy.shape[0] == 1 and self.at_B is not None:
            return np.array([float(self.at_B)])
        raise ValueError("grid model: only the full grid or the ball position can be evaluated")


def load_lookup(path) -> dict:
    """Flat (M,) cell arrays from sb_lookup.npz (models_sb.build_lookup), 'ij' order."""
    z = np.load(path, allow_pickle=False)
    if not (np.array_equal(z["x_centers"], obso.GRID_X) and np.array_equal(z["y_centers"], obso.GRID_Y)):
        raise ValueError(f"{path}: grid centres differ from obso.GRID_X / GRID_Y")
    out = {}
    for k in z.files:
        if z[k].shape == (obso.NX, obso.NY):
            out[k] = z[k].reshape(-1)
    return out


def frame_models(lookup: dict, frames: Sequence[Frame], ball_cell_eval_at_B: bool,
                 ball_eval=None, names=("p_shot", "xg_set", "xg_empty")) -> dict:
    """Model inputs for counterfactual_curves from a lookup.

    ball_cell_eval_at_B False: the flat arrays (shared by all frames).
    True: one _GridModel per frame; ``ball_eval(ball_xy) -> {name: value}`` supplies the
    model values at B (models_sb.predict_* on CPU, see build_lookup's docstring).
    """
    obso._require(ball_cell_eval_at_B, "G-19", (True, False))
    if not ball_cell_eval_at_B:
        return {n: lookup[n] for n in names}
    if ball_eval is None:
        raise ValueError("ball_cell_eval_at_B=True needs ball_eval for the values at B")
    vals = [ball_eval(np.asarray(f.ball_xy, float)) for f in frames]
    return {n: [_GridModel(lookup[n], v[n]) for v in vals] for n in names}


def ball_eval_from_components(comp, variant: str = "main"):
    """ball_eval for frame_models using models_sb.predict_* (FP64, CPU)."""
    from . import models_sb

    def f(ball_xy):
        x, y = np.array([ball_xy[0]]), np.array([ball_xy[1]])
        return {"p_shot": float(models_sb.predict_pshot(comp, x, y, variant)[0]),
                "xg_set": float(models_sb.predict_xg_set(comp, x, y, variant)[0]),
                "xg_empty": float(models_sb.predict_xg_empty(comp, x, y, variant)[0])}
    return f
