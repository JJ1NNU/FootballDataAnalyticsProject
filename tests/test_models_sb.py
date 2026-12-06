"""Tests for StatsBomb learned components (plan 4-3)."""

import numpy as np
import pytest
from scipy.special import expit

from gk_sweeper import config
from gk_sweeper import models_sb as m

Q = config.GOAL_POST_Y


# --- coordinates -----------------------------------------------------------
def test_sb_to_goal_frame():
    x, y = m.sb_to_goal_frame([120.0, 0.0, 60.0, 120.0], [40.0, 0.0, 80.0, 80.0])
    np.testing.assert_allclose(x, [0.0, 105.0, 52.5, 0.0])
    np.testing.assert_allclose(y, [0.0, -34.0, 34.0, 34.0])


# --- opening angle ---------------------------------------------------------
def test_opening_angle_frontal():
    d = np.array([1.0, 11.0, 20.0, 34.0])
    np.testing.assert_allclose(m.opening_angle(d, 0 * d), 2 * np.arctan(Q / d), rtol=1e-12)


def test_opening_angle_lateral_and_goal_line():
    # off-centre point: difference of the two post bearings
    x, y = 10.0, 8.0
    expected = abs(np.arctan2(y - Q, x) - np.arctan2(y + Q, x))
    assert m.opening_angle(x, y) == pytest.approx(expected, rel=1e-12)
    assert m.opening_angle(0.0, 20.0) == pytest.approx(0.0, abs=1e-12)  # goal line, wide
    assert m.opening_angle(0.0, 0.0) == pytest.approx(np.pi)  # goal mouth
    assert m.opening_angle(10.0, 5.0) == pytest.approx(m.opening_angle(10.0, -5.0))


# --- triangle --------------------------------------------------------------
def test_triangle_inside_outside_boundary():
    sx, sy = 20.0, 0.0
    assert m.in_shot_triangle(5.0, 0.0, sx, sy)
    assert not m.in_shot_triangle(5.0, 5.0, sx, sy)
    assert not m.in_shot_triangle(-0.1, 0.0, sx, sy)
    # boundary points count as inside: vertices, goal line, edge midpoint
    assert m.in_shot_triangle(0.0, Q, sx, sy)
    assert m.in_shot_triangle(0.0, 0.0, sx, sy)
    assert m.in_shot_triangle(sx, sy, sx, sy)
    assert m.in_shot_triangle(10.0, Q / 2, sx, sy)
    assert not m.in_shot_triangle(10.0, Q / 2 + 1e-6, sx, sy)


def test_triangle_vectorised_orientation_free():
    px = np.array([5.0, 5.0]); py = np.array([-1.0, -1.0])
    sy = np.array([-10.0, 10.0])
    assert m.in_shot_triangle(px, py, np.array([20.0, 20.0]), sy).tolist() == [True, False]


# --- sample split (real shots.csv) -----------------------------------------
@pytest.mark.skipif(not config.SB_SHOTS_CSV.exists(), reason="shots.csv not available")
def test_sample_counts_match_plan():
    d = m.split_samples(m.common_filter(m.load_shots()))
    c = m.sample_counts(d)
    assert c["common"] == config.XG_COMMON_N == 51_899
    assert (c["set"], c["set_goals"]) == (config.XG_SET_N, config.XG_SET_GOALS)
    assert (c["empty"], c["empty_goals"]) == (config.XG_EMPTY_N, config.XG_EMPTY_GOALS)
    assert c["mid"] == config.M_N == 4_647
    assert c["set"] + c["empty"] + c["mid"] == c["common"]


# --- p_shot labels (synthetic sequences) -----------------------------------
R, MATE, OPP = 1, 2, 9
HOME, AWAY = 10, 20


def ev(t, player, poss=1, period=1, **kw):
    team = AWAY if player == OPP else HOME
    return dict(id=kw.pop("id", None), type={"name": t}, player={"id": player},
                team={"id": team}, possession=poss, period=period, **kw)


def seq(*rest):
    return [ev("Ball Receipt*", R)] + list(rest)


@pytest.mark.parametrize("events, a, b", [
    (seq(ev("Carry", R), ev("Shot", R)), 1, 1),
    (seq(ev("Pass", R)), 0, 0),
    (seq(ev("Pressure", OPP), ev("Duel", OPP), ev("Dribble", R), ev("Shot", R)), 1, 1),
    (seq(ev("Pass", MATE), ev("Shot", R)), 0, 0),  # other player's touch first
    (seq(ev("Dribble", OPP), ev("Shot", R)), 0, 0),
    (seq(ev("Dribbled Past", OPP), ev("Shot", R)), 1, 0),  # out-of-list: a skips, b ends
    (seq(ev("Ball Recovery", OPP), ev("Shot", R)), 0, 0),
    (seq(ev("Ball Receipt*", MATE), ev("Shot", R)), 0, 0),
    (seq(ev("Foul Won", R), ev("Shot", R)), 0, 0),
    (seq(ev("Carry", R), ev("Shot", R, poss=2)), 0, 0),  # possession ends
    (seq(ev("Carry", R), ev("Shot", R, period=2)), 0, 0),  # period ends
    (seq(ev("Carry", R)), 0, 0),  # match ends without decision
])
def test_label_rules(events, a, b):
    assert m.label_receipt(events, 0, "a")[0] == a
    assert m.label_receipt(events, 0, "b")[0] == b


@pytest.mark.parametrize("events, a, b", [
    # own Pressure/Duel are outside the lists: (a) skips, (b) ends with 0
    (seq(ev("Pressure", R), ev("Shot", R)), 1, 0),
    (seq(ev("Duel", R), ev("Shot", R)), 1, 0),
    # teammate Pressure/Duel are not skipped as opponent actions; outside the lists
    (seq(ev("Pressure", MATE), ev("Shot", R)), 1, 0),
    (seq(ev("Duel", MATE), ev("Shot", R)), 1, 0),
    # teammate Ball Recovery / 50/50 / Clearance: skipped under (a), 0 under (b)
    (seq(ev("Ball Recovery", MATE), ev("Shot", R)), 1, 0),
    (seq(ev("50/50", MATE), ev("Shot", R)), 1, 0),
    (seq(ev("Clearance", MATE), ev("Shot", R)), 1, 0),
    # opponent Clearance ends with 0 under both
    (seq(ev("Clearance", OPP), ev("Shot", R)), 0, 0),
])
def test_label_rules_pressure_duel_teammate(events, a, b):
    assert m.label_receipt(events, 0, "a")[0] == a
    assert m.label_receipt(events, 0, "b")[0] == b


def test_label_rule_unknown():
    with pytest.raises(NotImplementedError):
        m.label_receipt(seq(ev("Shot", R)), 0, "c")


def test_match_receipts_filters():
    p_open = ev("Pass", MATE, id="p1", **{"pass": {}})
    p_corner = ev("Pass", MATE, id="p2", **{"pass": {"type": {"name": "Corner"}}})
    events = [
        p_open, ev("Ball Receipt*", R, id="r1", related_events=["p1"], location=[100, 40]),
        ev("Shot", R, id="s1"),
        p_corner, ev("Ball Receipt*", R, id="r2", related_events=["p2"], location=[110, 40]),
        ev("Shot", R, id="s2"),
        ev("Ball Receipt*", R, id="r3", related_events=["p1"], location=[100, 40],
           ball_receipt={"outcome": {"name": "Incomplete"}}),
    ]
    rows, st = m.match_receipts(events, 7, ["a", "b"])
    assert len(rows) == 1 and rows[0]["y_a"] == 1 and rows[0]["y_b"] == 1
    assert st["setpiece"] == 1 and st["receipt"] == 3 and st["success"] == 2


# --- extrapolation ---------------------------------------------------------
class StubGAM:
    """Smooth stand-in for a fitted GAM: p = expit(1 - 0.1 d + 2 angle)."""

    def predict_proba(self, X):
        return expit(1 - 0.1 * X[:, 0] + 2 * X[:, 1])


def stub_comp(rule):
    opts = m.SBOptions(xg_set_extrap=rule, pshot_extrap=rule, reverse_rules="joint_xg_only")
    return m.SBComponents(opts, StubGAM(), 34.0, 1.2, -0.1, 65.0, StubGAM(), 50.0)


@pytest.mark.parametrize("rule", ["clip_distance", "ray_intersection"])
def test_extrapolation_continuous_at_rho(rule):
    c = stub_comp(rule)
    th = np.linspace(-1.5, 1.5, 31)
    for rho, f in [(c.rho_set, m.predict_xg_set), (c.rho_pshot, m.predict_pshot)]:
        lo = f(c, (rho - 1e-7) * np.cos(th), (rho - 1e-7) * np.sin(th))
        hi = f(c, (rho + 1e-7) * np.cos(th), (rho + 1e-7) * np.sin(th))
        np.testing.assert_allclose(lo, hi, atol=1e-6)


def test_extrapolation_rules_values():
    x, y = 60.0, 30.0
    d = np.hypot(x, y)
    clip = m.predict_xg_set(stub_comp("clip_distance"), x, y)
    ray = m.predict_xg_set(stub_comp("ray_intersection"), x, y)
    expected_clip = expit(1 - 3.4 + 2 * m.opening_angle(x, y))
    expected_ray = expit(1 - 3.4 + 2 * m.opening_angle(34 * x / d, 34 * y / d))
    assert clip == pytest.approx(expected_clip) and ray == pytest.approx(expected_ray)
    # inside rho both rules equal the raw model
    assert m.predict_xg_set(stub_comp("clip_distance"), 20.0, 5.0) == pytest.approx(
        m.predict_xg_set(stub_comp("ray_intersection"), 20.0, 5.0))


def test_zero_beyond_rho_rule():
    """D-042 main rule: xG_set and p_shot are 0 beyond their rho, raw model inside."""
    c = stub_comp("zero_beyond_rho")
    raw = stub_comp("clip_distance")
    for rho, f in [(c.rho_set, m.predict_xg_set), (c.rho_pshot, m.predict_pshot)]:
        th = np.linspace(-1.5, 1.5, 31)
        xi, yi = (rho - 1e-3) * np.cos(th), (rho - 1e-3) * np.sin(th)
        np.testing.assert_allclose(f(c, xi, yi), f(raw, xi, yi))
        xo, yo = (rho + 1e-3) * np.cos(th), (rho + 1e-3) * np.sin(th)
        np.testing.assert_array_equal(f(c, xo, yo), 0.0)
    assert m.predict_xg_set(c, 20.0, 5.0) == pytest.approx(
        expit(1 - 0.1 * np.hypot(20.0, 5.0) + 2 * m.opening_angle(20.0, 5.0)))
    assert m.predict_pshot(c, 60.0, 0.0) == 0.0 and m.predict_pshot(c, 40.0, 0.0) > 0
    with pytest.raises(NotImplementedError):  # G-10 reverse still pending under D-042
        m.predict_xg_set(c, 40.0, 0.0, "reverse")


def test_xg_empty_and_reverse_rules():
    c = stub_comp("ray_intersection")
    assert m.predict_xg_empty(c, 70.0, 0.0) == 0.0
    assert m.predict_xg_empty(c, 30.0, 0.0) == pytest.approx(expit(1.2 - 3.0))
    assert m.predict_xg_empty(c, 70.0, 0.0, "reverse") == pytest.approx(expit(1.2 - 6.5))
    assert m.predict_xg_set(c, 40.0, 0.0, "reverse") == 0.0
    assert m.predict_xg_set(c, 20.0, 0.0, "reverse") == pytest.approx(m.predict_xg_set(c, 20.0, 0.0))
    assert m.predict_pshot(c, 60.0, 0.0, "reverse") == pytest.approx(m.predict_pshot(c, 60.0, 0.0))


def test_rho_percentile_linear():
    assert m.extrap_limit(np.arange(101.0)) == pytest.approx(99.0)
    assert m.extrap_limit(np.array([0.0, 10.0])) == pytest.approx(9.9)


# --- None switches ---------------------------------------------------------
def test_none_switches_raise():
    opts = m.SBOptions()
    for name in ("gam_smoothing", "xg_empty_fit", "xg_set_extrap", "pshot_rho_sample",
                 "pshot_extrap", "reverse_rules", "pshot_label_rule"):
        with pytest.raises(NotImplementedError):
            opts.require(name)
    with pytest.raises(NotImplementedError):
        m.SBOptions(reverse_rules="other").require("reverse_rules")
    comp = m.SBComponents(opts, StubGAM(), 34.0, 1.2, -0.1, 65.0, StubGAM(), 50.0)
    with pytest.raises(NotImplementedError):
        m.predict_xg_set(comp, 10.0, 0.0)
    with pytest.raises(NotImplementedError):
        m.predict_pshot(comp, 10.0, 0.0)
    with pytest.raises(NotImplementedError):
        m.predict_xg_empty(comp, 10.0, 0.0, "reverse")
    with pytest.raises(NotImplementedError):
        m.fit_xg_components(opts, None)
    with pytest.raises(NotImplementedError):
        m.fit_gam(np.zeros((4, 2)), np.zeros(4), None)
    with pytest.raises(NotImplementedError):
        m.fit_xg_empty(np.zeros(4), np.zeros(4), None)


# --- persistence -----------------------------------------------------------
def test_save_and_lookup(tmp_path):
    comp = stub_comp("ray_intersection")
    paths = m.save_components(comp, tmp_path)
    lk = np.load(paths["lookup"])
    assert lk["xg_set"].shape == (len(config.GRID_X_CENTERS), len(config.GRID_Y_CENTERS))
    i, j = 10, 5
    assert lk["xg_set"][i, j] == pytest.approx(
        m.predict_xg_set(comp, config.GRID_X_CENTERS[i], config.GRID_Y_CENTERS[j]))
    for k in ("xg_empty", "p_shot", "xg_set_reverse", "xg_empty_reverse", "rho_set"):
        assert k in lk
    back = m.load_components(paths["pickle"])
    assert back.rho_set == comp.rho_set and back.options == comp.options


# --- CV folds and xG_empty fit ---------------------------------------------
def test_cv_folds_grouped_and_reproducible():
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 60, size=1000)
    f1 = m.cv_folds(groups, len(groups))
    f2 = m.cv_folds(groups, len(groups))
    np.testing.assert_array_equal(f1, f2)
    assert set(np.unique(f1)) == set(range(config.CV_FOLDS))
    for g in np.unique(groups):
        assert len(np.unique(f1[groups == g])) == 1  # a match sits in exactly one fold


def test_fit_xg_empty_unpenalized_recovers_coefficients():
    rng = np.random.default_rng(config.SEED)
    d = rng.uniform(2.0, 60.0, 50_000)
    y = (rng.random(d.size) < expit(1.25 - 0.11 * d)).astype(float)
    a, b = m.fit_xg_empty(d, y, "unpenalized")
    assert a == pytest.approx(1.25, abs=0.05)
    assert b == pytest.approx(-0.11, abs=0.003)


def test_gam_lambda_grid_is_diagonal():
    g = m.gam_lambda_grid()
    assert g.shape == (11, 2)
    np.testing.assert_allclose(g[:, 0], g[:, 1])
    np.testing.assert_allclose(g[:, 0], np.logspace(-3, 3, 11))
