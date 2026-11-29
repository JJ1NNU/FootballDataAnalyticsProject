"""c / s_w maximum likelihood (plan 4-4, S04)."""

import numpy as np
import pandas as pd
import pytest

from gk_sweeper import config as cfg
from gk_sweeper import cw_estimate as cw
from gk_sweeper.geometry import dist_to_A
from gk_sweeper.obso import return_failure_prob

OPTS = cw.CWOptions(optimizer="grid_then_lbfgsb", boundary_rule_detail="r2_recommended",
                    bootstrap="r2_recommended")


def synth(c_true, s_true, n=4000, n_match=300, seed=7):
    rng = np.random.default_rng(seed)
    match = np.sort(rng.integers(0, n_match, n) * 2)  # even ids, sorted
    t_avail = rng.uniform(0.3, 1.5, n)
    t_need = np.where(rng.random(n) < 0.2, 0.0, rng.uniform(0.0, 3.0, n))
    xs = rng.uniform(0.05, 0.2, n)
    xe = rng.uniform(0.5, 0.8, n)
    if c_true is None:  # c -> -inf limit of the normalised w: 1 - exp(-t_need / s_w)
        w = -np.expm1(-t_need / s_true)
    else:
        w = return_failure_prob(t_need, t_avail, c_true, s_true)
    y = (rng.random(n) < (1 - w) * xs + w * xe).astype(float)
    return cw.CWData(match_id=match, goal=y, t_need=t_need, t_avail=t_avail,
                     xg_set=xs, xg_empty=xe)


@pytest.fixture(scope="module")
def interior():
    data = synth(0.4, 0.5)
    return data, cw.estimate_cw(data, OPTS, n_boot=20)


def test_recovers_interior_parameters(interior):
    data, res = interior
    assert res.c_boundary is None and res.s_w_boundary is None
    assert res.main_rule == "estimate" and res.boundary_variant is None
    assert res.estimate["c"] == pytest.approx(0.4, abs=0.15)
    assert res.estimate["s_w"] == pytest.approx(0.5, abs=0.15)
    # refined optimum is at least as good as the grid start and as the truth
    assert res.estimate["loglik"] >= res.estimate["grid_loglik"] - 1e-9
    assert res.estimate["loglik"] >= cw.loglik(data, 0.4, 0.5) - 1e-9
    assert res.loglik_main > res.loglik_w0
    lo, hi = res.bootstrap["c_ci"]
    assert lo <= res.estimate["c"] <= hi


def test_bootstrap_reproducible(interior):
    data, res = interior
    again = cw.bootstrap(data, OPTS, n_boot=20)
    np.testing.assert_array_equal(again["samples"]["c"], res.bootstrap["samples"]["c"])


def test_boundary_falls_back_to_c_minus_07():
    data = synth(None, 0.6, seed=11)
    res = cw.estimate_cw(data, OPTS, n_boot=10)
    assert res.c_boundary == "lower"
    assert res.main_rule == "c_fallback"
    assert res.c_main == cfg.C_FALLBACK
    assert res.boundary_variant["c"] == pytest.approx(cfg.C_BOUNDS[0], abs=cw.BOUNDARY_TOL)
    # s_w_main is the profile maximum at c = -0.7 (dense check)
    s = np.linspace(*cfg.SW_BOUNDS, 2901)
    prof = np.array([cw.loglik(data, -0.7, v) for v in s])
    assert res.s_w_main == pytest.approx(s[prof.argmax()], abs=1e-3)
    assert res.loglik_main >= prof.max() - 1e-6
    # G-14 (3): +-0.3 around -0.7 after the fallback
    assert res.c_sensitivity == pytest.approx((-1.0, -0.4))
    assert res.c_sensitivity_rule == "pm0.3_after_fallback"


def test_rho_rule_branches():
    ci = (-0.9, 0.3)
    assert cw.c_sensitivity(0.1, False, 0.95, ci, OPTS) == (ci, "bootstrap_ci")
    assert cw.c_sensitivity(0.1, False, -0.95, ci, OPTS) == (ci, "bootstrap_ci")
    (lo, hi), rule = cw.c_sensitivity(0.1, False, 0.5, ci, OPTS)
    assert rule == "pm0.3" and lo == pytest.approx(-0.2) and hi == pytest.approx(0.4)
    with pytest.raises(RuntimeError):
        cw.c_sensitivity(0.1, False, float("nan"), ci, OPTS)


def test_boundary_tolerance():
    assert cw.boundary_side(-2.0 + 9e-4, cfg.C_BOUNDS, OPTS) == "lower"
    assert cw.boundary_side(-2.0 + 2e-3, cfg.C_BOUNDS, OPTS) is None
    assert cw.boundary_side(1.5 - 1e-4, cfg.SW_BOUNDS, OPTS) == "upper"


def _fake_shots(seed=3):
    rng = np.random.default_rng(seed)
    n = 400
    X = rng.uniform(8, 30, n)
    Y = rng.uniform(-10, 10, n)
    GX = rng.uniform(5, 9, n)  # mostly 6-10 m: many M shots
    GY = rng.uniform(-3, 3, n)
    return pd.DataFrame({
        "match_id": rng.integers(1, 60, n), "goal": rng.integers(0, 2, n),
        "X": X, "Y": Y, "GX": GX, "GY": GY, "gk_goal_dist": np.hypot(GX, GY),
    })


@pytest.fixture
def no_xg(monkeypatch):
    monkeypatch.setattr(cw, "check_sample_sizes", lambda split: {})
    monkeypatch.setattr(cw, "predict_xg_set", lambda comp, x, y: np.full(np.shape(x), 0.1))
    monkeypatch.setattr(cw, "predict_xg_empty", lambda comp, x, y: np.full(np.shape(x), 0.6))


def test_even_odd_split_is_match_level_and_odd_unused(no_xg):
    shots = _fake_shots()
    even, odd = cw.split_even_odd(shots)
    assert set(even.match_id) & set(odd.match_id) == set()
    assert (even.match_id % 2 == 0).all() and (odd.match_id % 2 == 1).all()
    d1, _ = cw.build_cw_data(shots, None, cw.CWOptions())
    assert (d1.match_id % 2 == 0).all() and d1.info["n_odd_unused"] > 0
    # scrambling odd matches changes nothing
    s2 = shots.copy()
    oddrows = s2.match_id % 2 == 1
    s2.loc[oddrows, "goal"] = 1 - s2.loc[oddrows, "goal"]
    s2.loc[oddrows, "GX"] += 1.0
    d2, _ = cw.build_cw_data(s2, None, cw.CWOptions())
    for k in ("match_id", "goal", "t_need", "t_avail"):
        np.testing.assert_array_equal(getattr(d1, k), getattr(d2, k))


def test_shot_moment_inputs_use_shared_geometry(no_xg):
    shots = cw.split_even_odd(_fake_shots())[0]
    inp = cw.shot_moment_inputs(shots, None, 6.0)
    r = shots[["X", "Y"]].to_numpy()
    g = shots[["GX", "GY"]].to_numpy()
    np.testing.assert_allclose(inp["t_need"], dist_to_A(g, r, radius=6.0) / 5.0)
    np.testing.assert_allclose(inp["t_avail"], np.hypot(r[:, 0], r[:, 1]) / 20.0)


def test_none_switches_raise(no_xg):
    data = synth(0.0, 0.5, n=200, n_match=20)
    none = cw.CWOptions()
    with pytest.raises(NotImplementedError):
        cw.fit_joint(data, none)
    with pytest.raises(NotImplementedError):
        cw.fit_sw_at_c(data, -0.7, none)
    with pytest.raises(NotImplementedError):
        cw.boundary_side(0.0, cfg.C_BOUNDS, none)
    with pytest.raises(NotImplementedError):
        cw.bootstrap(data, cw.CWOptions(optimizer="grid_then_lbfgsb"), n_boot=2)
    with pytest.raises(NotImplementedError):
        cw.estimate_cw(data, cw.CWOptions(optimizer="grid_then_lbfgsb",
                                          boundary_rule_detail="r2_recommended"))
    with pytest.raises(NotImplementedError):  # G-30 (3) for radius 4 / 8
        cw.build_cw_data(_fake_shots(), None, none, radius=4.0)
    with pytest.raises(NotImplementedError):
        cw.CWOptions(optimizer="nelder_mead").require("optimizer")


@pytest.mark.parametrize("c,s", [(0.3, 0.5), (-2.0, 0.6), (1.9, 0.06), (-0.7, 1.4)])
def test_analytic_gradient_matches_finite_difference(c, s):
    data = synth(0.4, 0.5, n=500, n_match=30)
    wts = np.random.default_rng(1).integers(0, 3, data.n).astype(float)
    for weights in (None, wts):
        _, g = cw.loglik_and_grad(data, c, s, weights)
        h = 1e-6
        gc = (cw.loglik(data, c + h, s, weights) - cw.loglik(data, c - h, s, weights)) / (2 * h)
        gs = (cw.loglik(data, c, s + h, weights) - cw.loglik(data, c, s - h, weights)) / (2 * h)
        np.testing.assert_allclose(g, [gc, gs], rtol=1e-5, atol=1e-5)


def test_lbfgsb_abnormal_switch(monkeypatch):
    from scipy.optimize import OptimizeResult

    def fake_min(pgrad):
        return lambda fun, x0, **kw: OptimizeResult(
            x=np.asarray(x0), fun=fun(x0)[0], jac=np.array([pgrad]), success=False,
            status=2, message="ABNORMAL: ")

    fun = lambda x: (float((x[0] - 0.5) ** 2), np.array([2 * (x[0] - 0.5)]))
    bounds = [cfg.SW_BOUNDS]
    monkeypatch.setattr(cw, "minimize", fake_min(1e-5))
    with pytest.raises(RuntimeError):  # None = strict
        cw._lbfgsb(fun, [0.5], bounds, "t", cw.CWOptions())
    loose = cw.CWOptions(lbfgsb_abnormal="accept_small_projected_grad")
    stats = {}
    assert cw._lbfgsb(fun, [0.5], bounds, "t", loose, stats).x[0] == 0.5
    assert stats["abnormal_accepted"] == 1
    monkeypatch.setattr(cw, "minimize", fake_min(0.5))  # gradient too large
    with pytest.raises(RuntimeError):
        cw._lbfgsb(fun, [0.5], bounds, "t", loose)
