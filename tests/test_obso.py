"""obso.py: w normalisation, offside line, PPCF, transition, depth grid, switches."""

import numpy as np
import pytest

from gk_sweeper import config as cfg
from gk_sweeper import obso
from gk_sweeper.geometry import dist_to_A


# ---------------------------------------------------------------------------
# Scalar port of LaurieOnTracking calculate_pitch_control_at_target
# (Friends-of-Tracking-Data-FoTD/LaurieOnTracking @ 7ed3ff8, MIT License), kept
# line-by-line so the vectorised version can be checked against it.
# ---------------------------------------------------------------------------
def _laurie_point(target, att, deff, ball, prm, shortcuts=True):
    def tti(p):
        r_react = p["pos"] + p["vel"] * prm.reaction_time
        return prm.reaction_time + np.linalg.norm(target - r_react) / prm.vmax

    def f(T, t):
        return 1 / (1. + np.exp(-np.pi / np.sqrt(3.0) / prm.sigma_t * (T - t)))

    tol = prm.converge_tol
    ball_travel_time = np.linalg.norm(target - ball) / prm.ball_speed
    for p in att + deff:
        p["tti"] = tti(p)
        p["PPCF"] = 0.
    tau_min_att = min(p["tti"] for p in att)
    tau_min_def = min(p["tti"] for p in deff)
    if shortcuts:
        if tau_min_att - max(ball_travel_time, tau_min_def) >= prm.ttc_def:
            return 0., 1.
        elif tau_min_def - max(ball_travel_time, tau_min_att) >= prm.ttc_att:
            return 1., 0.
        att = [p for p in att if p["tti"] - tau_min_att < prm.ttc_att]
        deff = [p for p in deff if p["tti"] - tau_min_def < prm.ttc_def]
    dT_array = np.arange(ball_travel_time - prm.dt, ball_travel_time + prm.t_max, prm.dt)
    PPCFatt = np.zeros_like(dT_array)
    PPCFdef = np.zeros_like(dT_array)
    ptot = 0.0
    i = 1
    while 1 - ptot > tol and i < dT_array.size:
        T = dT_array[i]
        for p in att:
            dP = (1 - PPCFatt[i - 1] - PPCFdef[i - 1]) * f(T, p["tti"]) * prm.lambda_att
            p["PPCF"] += dP * prm.dt
            PPCFatt[i] += p["PPCF"]
        for p in deff:
            dP = (1 - PPCFatt[i - 1] - PPCFdef[i - 1]) * f(T, p["tti"]) * p["lam"]
            p["PPCF"] += dP * prm.dt
            PPCFdef[i] += p["PPCF"]
        ptot = PPCFdef[i] + PPCFatt[i]
        i += 1
    return PPCFatt[i - 1], PPCFdef[i - 1]


def _random_frame(seed=2026, ball=(45.0, 8.0), gk=(6.0, 0.0)):
    rng = np.random.default_rng(seed)
    att = np.column_stack([rng.uniform(15, 80, 11), rng.uniform(-30, 30, 11)])
    att[0] = np.asarray(ball) + [0.8, 0.5]
    dfn = np.column_stack([rng.uniform(10, 50, 11), rng.uniform(-30, 30, 11)])
    dfn[0] = gk
    return obso.Frame(att, rng.normal(0, 2, (11, 2)), dfn, rng.normal(0, 2, (11, 2)),
                      gk_index=0, carrier_index=0, ball_xy=np.asarray(ball, float))


def _ppcf_frame(frame, prm, shortcuts, start="ball_arrival", cells=None, overflow="keep"):
    if cells is None:
        cells, _ = obso.make_grid()
    t_ball = np.hypot(*(cells - frame.ball_xy).T) / prm.ball_speed
    ta = obso.time_to_intercept(cells, frame.att_xy, frame.att_v, prm)
    td = obso.time_to_intercept(cells, frame.def_xy, frame.def_v, prm)
    lam = obso.defender_lambdas(cells, td.shape[1], frame.gk_index, prm)
    return cells, lam, obso.ppcf_from_tti(
        t_ball, ta, td, lam, prm, laurie_shortcuts=shortcuts,
        integration_start=None if shortcuts else start, ppcf_overflow=overflow)


# ---------------------------------------------------------------------------
# Grid and depth grid
# ---------------------------------------------------------------------------
def test_grid_cells_and_area():
    cells, area = obso.make_grid()
    assert cells.shape == (53 * 34, 2)
    assert area.sum() == pytest.approx(105 * 68)
    assert np.allclose(area[cells[:, 0] == 104.5], 2.0)
    assert np.allclose(area[cells[:, 0] == 103.0], 4.0)


def test_ball_cell_index_half_open():
    cells, _ = obso.make_grid()
    i = obso.ball_cell_index((2.0, 0.0))  # x edge 2 belongs to [2, 4)
    assert tuple(cells[i]) == (3.0, 1.0)
    assert tuple(cells[obso.ball_cell_index((104.2, -34.0))]) == (104.5, -33.0)
    assert tuple(cells[obso.ball_cell_index((105.0, 34.0))]) == (104.5, 33.0)  # far edges


@pytest.mark.parametrize("ball", [(105.1, 0.0), (-0.1, 0.0), (50.0, 34.2), (50.0, -34.01)])
def test_ball_outside_pitch_raises(ball):
    with pytest.raises(ValueError, match="outside the pitch"):
        obso.ball_cell_index(ball)


def test_depth_grid():
    assert obso.depth_grid((30.0, 0.0)).tolist() == list(range(1, 23, 2))  # d_max 22 -> 21
    g = obso.depth_grid((23.0, 30.0))  # |B| = 37.8 -> d_max 29.8 -> 29
    assert g[-1] == 29 and g[0] == 1
    assert obso.depth_grid((100.0, 0.0))[-1] == 59
    # G-22 (a), D-047: 4 m grid starts at 1; |B| = 40 -> d_max 32 -> 1, 5, ..., 29
    assert obso.depth_grid((40.0, 0.0), step=4).tolist() == [1, 5, 9, 13, 17, 21, 25, 29]
    with pytest.raises(ValueError, match="G-22"):
        obso.depth_grid((50.0, 0.0), step=3)


# ---------------------------------------------------------------------------
# w normalisation (plan 4-4)
# ---------------------------------------------------------------------------
def test_w_zero_inside_A_and_monotone():
    t_avail = np.array([0.5, 2.0, 4.0])
    for c, s_w in [(-0.7, 0.3), (0.5, 0.05), (-2.0, 1.5)]:
        assert np.all(obso.return_failure_prob(0.0, t_avail, c, s_w) == 0.0)
        tn = np.linspace(0, 20, 401)
        w = obso.return_failure_prob(tn[:, None], t_avail[None, :], c, s_w)
        assert np.all(np.diff(w, axis=0) >= -1e-15)
        assert np.all((w >= 0) & (w <= 1))


def test_w_inside_A_via_geometry():
    r = np.array([[40.0, 0.0], [30.0, 15.0]])
    tn = dist_to_A(np.array([[3.0, 0.0]]), r) / cfg.GK_SPEED
    assert np.all(obso.return_failure_prob(tn, np.array([3.0, 3.0]), -0.7, 0.3) == 0.0)


def test_w_denominator_floor():
    # sigma(-z0) underflows -> floor keeps w finite and in [0, 1].
    w = obso.return_failure_prob(np.array([0.0, 1.0, 50.0]), 30.0, -2.0, 0.05)
    assert np.all(np.isfinite(w)) and np.all((w >= 0) & (w <= 1))


def test_scoring_formula():
    s = obso.scoring(0.2, 0.1, 0.5, 0.5, 0.25)
    p2 = 0.2 + 0.8 * 0.25 * 0.5
    assert s == pytest.approx(p2 * (0.5 * 0.1 + 0.5 * 0.5))
    assert obso.scoring(0.2, 0.1, 0.5, 0.0, 0.5) == pytest.approx(0.02)


# ---------------------------------------------------------------------------
# Offside (plan 4-2)
# ---------------------------------------------------------------------------
def _def_line(gk_x):
    d = np.array([[gk_x, 0.0], [20.0, 0], [22.0, 5], [25.0, -5], [30, 0], [35, 0],
                  [40, 0], [45, 0], [48, 0], [50, 0], [51, 0]])
    return d


def test_offside_line_moves_with_gk():
    ball = np.array([60.0, 0.0])
    assert obso.offside_line(_def_line(5.0), ball) == 20.0
    assert obso.offside_line(_def_line(21.0), ball) == 21.0  # GK just ahead of last defender
    assert obso.offside_line(_def_line(28.0), ball) == 22.0  # GK past two defenders


def test_offside_line_caps():
    d = _def_line(5.0) + [40.0, 0.0]
    d[0, 0] = 45.0  # everybody beyond the half-way line
    assert obso.offside_line(d, np.array([80.0, 0.0])) == 52.5
    assert obso.offside_line(_def_line(5.0), np.array([15.0, 0.0])) == 15.0


def test_onside_mask_tolerance_and_carrier():
    d = _def_line(5.0)
    att = np.array([[19.7, 0.0], [19.9, 0.0], [30.0, 0.0]])
    ball = np.array([60.0, 0.0])
    keep = obso.onside_mask(att, d, ball, 2, exempt_ball_carrier=False)
    assert keep.tolist() == [False, True, True]
    keep = obso.onside_mask(att, d, np.array([19.0, 0.0]), 0, exempt_ball_carrier=False)
    assert keep.tolist() == [True, True, True]  # line = ball x 19.0
    keep = obso.onside_mask(att, d, ball, 0, exempt_ball_carrier=True)
    assert keep.tolist() == [True, True, True]
    with pytest.raises(NotImplementedError, match="G-18"):
        obso.onside_mask(att, d, ball, 0)


# ---------------------------------------------------------------------------
# PPCF
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("prm", [obso.SPEARMAN_PARAMS, obso.LAURIE_PARAMS])
@pytest.mark.parametrize("shortcuts", [True, False])
@pytest.mark.parametrize("seed", [2026, 2])
def test_ppcf_sums_to_one(prm, shortcuts, seed):
    """G-46: both overflow branches. Seed 2 overshoots with the Spearman set."""
    fr = _random_frame(seed)
    cells, _ = obso.make_grid()
    _, _, (pa, pd, nc) = _ppcf_frame(fr, prm, shortcuts, overflow="keep")
    _, _, (na, nd, nc2) = _ppcf_frame(fr, prm, shortcuts, overflow="normalize_if_over_1")
    assert not nc.any() and not nc2.any()
    tot = pa + pd
    assert np.all(tot >= prm.convergence - 1e-12)
    assert np.all((pa >= 0) & (pd >= 0))
    # 'keep': Laurie's explicit Euler step (dt 0.04) overshoots 1 when lambda * dt is
    # large. With the Spearman set the GK in the box has lambda = 20.6 /s
    # (lambda * dt = 0.82); the overshoot is confined to those cells.
    over = tot > 1.0
    assert np.all(obso.in_box(cells[over]))
    if prm is obso.LAURIE_PARAMS:
        assert not (tot > 1 + 1e-9).any()
    if prm is obso.SPEARMAN_PARAMS and seed == 2:
        assert (tot > 1.05).any()  # the overshoot case is really exercised
    # 'normalize_if_over_1': cells over 1 are rescaled to sum 1, the rest untouched.
    ntot = na + nd
    assert np.all(ntot <= 1 + 1e-12) and np.all(ntot >= prm.convergence - 1e-12)
    assert np.allclose(ntot[over], 1.0, atol=1e-12)
    assert np.allclose(na[over], pa[over] / tot[over], atol=1e-15)
    assert np.array_equal(na[~over], pa[~over]) and np.array_equal(nd[~over], pd[~over])


@pytest.mark.parametrize("seed", range(5))
def test_ppcf_overshoot_only_with_large_gk_lambda(seed):
    fr = _random_frame(seed)
    prm = obso.PPCFParams(cfg.PPCF_SIGMA_T, cfg.PPCF_LAMBDA_ATT, cfg.PPCF_KAPPA_DEF,
                          gk_lambda_mult=1.0)
    _, _, (pa, pd, nc) = _ppcf_frame(fr, prm, False)
    assert not nc.any() and np.all(pa + pd <= 1 + 1e-9)


@pytest.mark.parametrize("prm", [obso.SPEARMAN_PARAMS, obso.LAURIE_PARAMS])
@pytest.mark.parametrize("shortcuts", [True, False])
def test_ppcf_matches_laurie_port(prm, shortcuts):
    fr = _random_frame(seed=7)
    cells, _ = obso.make_grid()
    sub = cells[::23]
    _, lam, (pa, pd, _) = _ppcf_frame(fr, prm, shortcuts, cells=sub)
    for k, tgt in enumerate(sub):
        att = [{"pos": fr.att_xy[j], "vel": fr.att_v[j]} for j in range(11)]
        dfn = [{"pos": fr.def_xy[j], "vel": fr.def_v[j], "lam": lam[k, j]} for j in range(11)]
        ea, ed = _laurie_point(tgt, att, dfn, fr.ball_xy, prm, shortcuts)
        assert pa[k] == pytest.approx(ea, abs=1e-12)
        assert pd[k] == pytest.approx(ed, abs=1e-12)


def test_ppcf_gk_box_rule():
    cells = np.array([[10.0, 0.0], [20.0, 0.0], [16.5, 20.16], [16.6, 0.0]])
    lam = obso.defender_lambdas(cells, 11, 0, obso.SPEARMAN_PARAMS)
    base = obso.SPEARMAN_PARAMS.lambda_def
    assert np.allclose(lam[:, 0], [3 * base, base, 3 * base, base])
    assert np.allclose(lam[:, 1:], base)


def test_ppcf_switches_none_raise():
    fr = _random_frame()
    with pytest.raises(NotImplementedError, match="G-46"):
        _ppcf_frame(fr, obso.SPEARMAN_PARAMS, True, overflow=None)
    with pytest.raises(NotImplementedError, match="G-17"):
        _ppcf_frame(fr, obso.SPEARMAN_PARAMS, None)
    with pytest.raises(NotImplementedError, match="NEW-1"):
        _ppcf_frame(fr, obso.SPEARMAN_PARAMS, False, start=None)


def test_integration_start_zero_runs():
    fr = _random_frame()
    _, _, (pa, pd, nc) = _ppcf_frame(fr, obso.SPEARMAN_PARAMS, False, start="zero")
    assert not nc.any() and np.all(pa + pd >= 0.99 - 1e-12)


# ---------------------------------------------------------------------------
# Transition and frame-level curve
# ---------------------------------------------------------------------------
def test_transition_normalised():
    cells, area = obso.make_grid()
    C = np.random.default_rng(1).uniform(0, 1, cells.shape[0])
    T = obso.transition(cells, area, np.array([50.0, 0.0]), C)
    assert T.sum() == pytest.approx(1.0, abs=1e-12) and np.all(T >= 0)


def _fake_models():
    def dist(xy):
        return np.hypot(xy[..., 0], xy[..., 1])
    return (lambda xy: 0.6 * np.exp(-dist(xy) / 10),   # p_shot
            lambda xy: 0.4 * np.exp(-dist(xy) / 12),   # xg_set
            lambda xy: 0.9 * np.exp(-dist(xy) / 40))   # xg_empty


SW = dict(laurie_shortcuts=True, exempt_ball_carrier=True, ball_cell_eval_at_B=True,
          ppcf_overflow="keep",
          dobs_mode="projected")


def test_counterfactual_curve_outputs():
    fr = _random_frame()
    ps, xs, xe = _fake_models()
    out = obso.counterfactual_curve(fr, ps, xs, xe, c=-0.7, s_w=0.3, b=0.25, **SW)
    n = out["depths"].size
    assert out["O"].shape == (n,) and np.all(out["O"] >= 0)
    assert np.all((out["mean_w"] >= 0) & (out["mean_w"] <= 1))
    assert out["mean_w"][-1] > out["mean_w"][0]
    assert out["d_obs_clipped"] >= 1 and out["d_obs_clipped"] <= out["d_max"]
    # The projected d_obs evaluation equals the grid value when d_obs is on the grid.
    fr2 = _random_frame(gk=tuple(obso.gk_position(fr.ball_xy, 5.0)))
    o2 = obso.counterfactual_curve(fr2, ps, xs, xe, c=-0.7, s_w=0.3, b=0.25, **SW)
    assert o2["O_obs"] == pytest.approx(o2["O"][2], abs=1e-15)


@pytest.mark.parametrize("missing,gid", [("laurie_shortcuts", "G-17"),
                                         ("exempt_ball_carrier", "G-18"),
                                         ("ball_cell_eval_at_B", "G-19"),
                                         ("dobs_mode", "G-20"),
                                         ("ppcf_overflow", "G-46")])
def test_curve_switch_none_raises(missing, gid):
    fr = _random_frame()
    ps, xs, xe = _fake_models()
    kw = dict(SW)
    kw[missing] = None
    with pytest.raises(NotImplementedError, match=gid):
        obso.counterfactual_curve(fr, ps, xs, xe, c=-0.7, s_w=0.3, b=0.25, **kw)


def test_ball_cell_eval_at_B_changes_only_ball_cell():
    fr = _random_frame()
    ps, xs, xe = _fake_models()
    pa = obso.prepare_frame(fr, ps, xs, xe, obso.SPEARMAN_PARAMS, ball_cell_eval_at_B=True)
    pb = obso.prepare_frame(fr, ps, xs, xe, obso.SPEARMAN_PARAMS, ball_cell_eval_at_B=False)
    diff = np.flatnonzero((pa.p_shot != pb.p_shot) | (pa.t_avail != pb.t_avail))
    assert diff.tolist() == [obso.ball_cell_index(fr.ball_xy)]
    assert pa.t_avail[diff[0]] == pytest.approx(np.hypot(*fr.ball_xy) / cfg.V_SHOT)


# ---------------------------------------------------------------------------
# S06 audit additions
# ---------------------------------------------------------------------------
def test_nan_velocity_raises():
    fr = _random_frame()
    fr.att_v[3] = [np.nan, 0.0]
    fr.meta["frame_id"] = 12345
    ps, xs, xe = _fake_models()
    with pytest.raises(ValueError, match=r"velocity for player row\(s\) \[3\].*12345"):
        obso.prepare_frame(fr, ps, xs, xe, obso.SPEARMAN_PARAMS, ball_cell_eval_at_B=True)


def test_transition_zero_sum_raises():
    cells, area = obso.make_grid()
    with pytest.raises(ValueError):
        obso.transition(cells, area, np.array([50.0, 0.0]), np.zeros(cells.shape[0]))


def test_w_ball_speed_rule_g32():
    assert obso.w_ball_speed(obso.SPEARMAN_PARAMS, None) == 15.0
    fast = obso.PPCFParams(cfg.PPCF_SIGMA_T, cfg.PPCF_LAMBDA_ATT, cfg.PPCF_KAPPA_DEF,
                           ball_speed=20.0)
    with pytest.raises(NotImplementedError, match="G-32"):
        obso.w_ball_speed(fast, None)
    assert obso.w_ball_speed(fast, "same_as_ppcf") == 20.0
    assert obso.w_ball_speed(fast, "fixed_15") == 15.0
    fr = _random_frame()
    ps, xs, xe = _fake_models()
    a = obso.prepare_frame(fr, ps, xs, xe, fast, ball_cell_eval_at_B=False,
                           w_ball_speed_rule="same_as_ppcf")
    b = obso.prepare_frame(fr, ps, xs, xe, fast, ball_cell_eval_at_B=False,
                           w_ball_speed_rule="fixed_15")
    d_rb = np.hypot(*(a.r_eval - fr.ball_xy).T)
    assert np.allclose(b.t_avail - a.t_avail, d_rb / 15.0 - d_rb / 20.0, atol=1e-12)
    assert np.array_equal(a.t_ball, b.t_ball)  # PPCF ball time always uses params.ball_speed
    with pytest.raises(NotImplementedError, match="G-32"):
        obso.prepare_frame(fr, ps, xs, xe, fast, ball_cell_eval_at_B=False)


def test_transition_matches_independent_computation():
    """Small case: N(r; B, sigma) * C^alpha * area, including the half cell at x = 104.5."""
    cells = np.array([[103.0, 1.0], [104.5, 1.0], [101.0, -3.0]])
    area = np.array([4.0, 2.0, 4.0])
    C = np.array([0.3, 0.6, 0.9])
    B = np.array([100.0, 0.0])
    sig, alpha = 23.9, 1.04
    raw = []
    for (x, y), c, a in zip(cells, C, area):
        dens = np.exp(-((x - B[0]) ** 2 + (y - B[1]) ** 2) / (2 * sig ** 2)) / (2 * np.pi * sig ** 2)
        raw.append(dens * c ** alpha * a)
    expect = np.array(raw) / np.sum(raw)
    got = obso.transition(cells, area, B, C, sig, alpha)
    assert np.allclose(got, expect, rtol=1e-13)
    # The full grid uses area 2 for the half cell.
    g_cells, g_area = obso.make_grid()
    Cg = np.full(g_cells.shape[0], 0.5)
    Tg = obso.transition(g_cells, g_area, B, Cg)
    i_half = np.flatnonzero((g_cells[:, 0] == 104.5) & (g_cells[:, 1] == 1.0))[0]
    i_full = np.flatnonzero((g_cells[:, 0] == 103.0) & (g_cells[:, 1] == 1.0))[0]
    ratio = np.exp(-((104.5 - 100) ** 2 - (103 - 100) ** 2) / (2 * 23.9 ** 2)) * 0.5
    assert Tg[i_half] / Tg[i_full] == pytest.approx(ratio, rel=1e-12)


def test_t_available_non_ball_cells():
    fr = _random_frame()
    ps, xs, xe = _fake_models()
    prep = obso.prepare_frame(fr, ps, xs, xe, obso.SPEARMAN_PARAMS, ball_cell_eval_at_B=True)
    bidx = obso.ball_cell_index(fr.ball_xy)
    for k in (0, 500, 1234):
        assert k != bidx
        r = prep.cells[k]
        expect = np.linalg.norm(r - fr.ball_xy) / 15.0 + 0.5 + np.linalg.norm(r) / 20.0
        assert prep.t_avail[k] == pytest.approx(expect, abs=1e-12)
        assert np.array_equal(prep.r_eval[k], r)


def test_counterfactual_gk_enters_offside_line():
    """The counterfactual GK is part of the offside line (plan 4-2).

    One outfield defender at x = 30, the rest at x >= 40. GK deep (x = 5): line = 30.
    GK at x = 35, ahead of the last outfield defender: second smallest x = 35, so the
    line is set by min(GK, next defender) and the attackers at 33 and 34 become offside.
    """
    ball = np.array([60.0, 0.0])
    dfn = np.array([[5.0, 0.0], [30.0, 0.0], [40.0, -10], [40.0, 10], [42, -20], [42, 20],
                    [45, 0], [48, 5], [50, -5], [55, 10], [55, -10]])
    att = np.array([[60.8, 0.3], [27.0, 0.0], [29.0, 5.0], [33.0, -5.0], [34.0, 8.0],
                    [50, 10], [52, -10], [55, 20], [58, -20], [62, 0], [65, 5]])
    fr = obso.Frame(att, np.zeros((11, 2)), dfn, np.zeros((11, 2)), gk_index=0,
                    carrier_index=0, ball_xy=ball)
    ps, xs, xe = _fake_models()
    prep = obso.prepare_frame(fr, ps, xs, xe, obso.SPEARMAN_PARAMS, ball_cell_eval_at_B=True)
    kw = dict(c=-0.7, s_w=0.3, b=0.25, laurie_shortcuts=True, exempt_ball_carrier=True,
              ppcf_overflow="keep", return_maps=True)
    deep = obso.evaluate_gk_state(fr, prep, [5.0, 0.0], [0.0, 0.0], obso.SPEARMAN_PARAMS, **kw)
    high = obso.evaluate_gk_state(fr, prep, [35.0, 0.0], [0.0, 0.0], obso.SPEARMAN_PARAMS, **kw)
    assert deep["n_offside"] == 2   # 27, 29 (x < 30 - 0.2)
    assert high["n_offside"] == 4   # 27, 29, 33, 34 (x < 35 - 0.2)
    # The onside set change is visible in C next to the attacker at (33, -5): with the
    # GK at 35 that attacker no longer contributes, so the attacking control drops.
    cells, _ = obso.make_grid()
    k = np.flatnonzero((cells[:, 0] == 33.0) & (cells[:, 1] == -5.0))[0]
    assert high["C"][k] < deep["C"][k]
    # Same check via the counterfactual depth parametrisation p(d) = d B / |B|.
    assert obso.onside_mask(att, np.vstack([obso.gk_position(ball, 35.0), dfn[1:]]), ball, 0,
                            exempt_ball_carrier=True).sum() == 7


def test_gk_position_and_observed_depth():
    B = np.array([30.0, 40.0])  # |B| = 50 -> d_max = 42
    p = obso.gk_position(B, 10.0)
    assert np.allclose(p, [6.0, 8.0], atol=1e-15)
    assert np.hypot(*p) == pytest.approx(10.0)
    assert obso.observed_depth(p, B) == pytest.approx(10.0)
    # Lateral offset does not change the projected depth.
    perp = np.array([-0.8, 0.6])
    assert obso.observed_depth(p + 5 * perp, B) == pytest.approx(10.0)
    assert obso.observed_depth([-1.0, 0.0], B) == pytest.approx(-0.6)
    assert obso.depth_max(B) == pytest.approx(42.0)
    assert obso.depth_max([100.0, 0.0]) == 60.0


@pytest.mark.parametrize("gk,expect", [((0.3, 0.0), 1.0),     # d_obs 0.3 -> clipped up to 1
                                       ((14.0, 0.0), 14.0),   # inside [1, d_max]
                                       ((40.0, 0.0), 32.0)])  # |B|=40 -> d_max 32
def test_dobs_clipping(gk, expect):
    ball = (40.0, 0.0)
    rng = np.random.default_rng(3)
    att = np.column_stack([rng.uniform(40, 80, 11), rng.uniform(-30, 30, 11)])
    att[0] = [40.5, 0.5]
    dfn = np.column_stack([rng.uniform(20, 50, 11), rng.uniform(-30, 30, 11)])
    dfn[0] = gk
    fr = obso.Frame(att, np.zeros((11, 2)), dfn, np.zeros((11, 2)), gk_index=0,
                    carrier_index=0, ball_xy=np.asarray(ball))
    ps, xs, xe = _fake_models()
    out = obso.counterfactual_curve(fr, ps, xs, xe, c=-0.7, s_w=0.3, b=0.25, **SW)
    assert out["d_obs"] == pytest.approx(gk[0])
    assert out["d_obs_clipped"] == pytest.approx(expect)
    assert out["n_not_converged_total"] == 0
    assert out["n_not_converged_obs"] == 0
