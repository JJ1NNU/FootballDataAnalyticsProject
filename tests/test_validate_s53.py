"""Synthetic tests for validate.py 5-3 (C validation, S07)."""

import dataclasses
import math

import numpy as np
import pandas as pd
import pytest

from gk_sweeper import load_frames as LF
from gk_sweeper import obso as O
from gk_sweeper import validate as V

FOPTS = LF.FrameOptions(player_count_rule="literal", sg_polyorder=1, speed_clip="magnitude",
                        fix_misassigned_period=True)
OPTS = V.S53Options(s53_pass_population="open_play_all", s53_next_event="next_in_list",
                    s53_missing_owner="opponent_of_event_team", s53_frame_tie="earlier",
                    s53_dead_window="pass_to_before_next", s53_defending_team="opponent_of_passer",
                    s53_carrier="passer", s53_logloss_clip=1e-15, s53_calib_bins="equal_width",
                    s53_tie_rule="stop")
OBSO_KW = dict(laurie_shortcuts=False, integration_start="ball_arrival", exempt_ball_carrier=True,
               ppcf_overflow="normalize_if_over_1")
FPS = 25.0
N_HALF = 1000


def _ev(kinds, periods=None, teams=None):
    n = len(kinds)
    return pd.DataFrame(dict(kind=kinds, period=periods or [1] * n, team=teams or [0] * n))


# --- behind the line / next event / exclusions --------------------------------
def test_behind_line():
    assert V.behind_line(19.9, 20.0)
    assert not V.behind_line(20.0, 20.0)
    assert not V.behind_line(25.0, 20.0)


def test_next_in_list_skips_other_events():
    ev = _ev(["PASS", "BALL_OUT", "GENERIC:Run", "RECOVERY", "PASS"])
    assert V.find_next_events(ev, [0], "next_in_list") == [(3, None)]
    assert V.find_next_events(ev, [0], "immediate_next") == [(-1, "next_not_outcome_type")]
    assert V.find_next_events(ev, [3 + 1], "next_in_list") == [(-1, "no_next_event")]


@pytest.mark.parametrize("excl", ["FOUL_COMMITTED", "GENERIC:Delete"])
def test_excluded_next_types(excl):
    ev = _ev(["PASS", excl, "PASS"])
    for rule in ("next_in_list", "immediate_next"):
        assert V.find_next_events(ev, [0], rule) == [(-1, "next_excluded_type")]
    # an excluded type after a non-list event is still met first under next_in_list
    ev2 = _ev(["PASS", "SUBSTITUTION", excl, "SHOT"])
    assert V.find_next_events(ev2, [0], "next_in_list") == [(-1, "next_excluded_type")]


def test_offside_rule_per_definition():
    ev = _ev(["PASS", "GENERIC:Offside", "PASS"])
    assert V.find_next_events(ev, [0], "next_in_list") == [(-1, "next_excluded_type")]
    assert V.find_next_events(ev, [0], "immediate_next") == [(-1, "next_not_outcome_type")]


def test_all_outcome_types_and_other_period():
    for k in V.S53_OUTCOME_TYPES:
        assert V.find_next_events(_ev(["PASS", k]), [0], "immediate_next") == [(1, None)]
    ev = _ev(["PASS", "PASS"], periods=[1, 2])
    assert V.find_next_events(ev, [0], "next_in_list") == [(-1, "next_other_period")]


def test_dead_between_windows():
    alive = np.array([True, True, True, False])
    assert not V.dead_between(alive, 0, 3, "pass_to_before_next")
    assert V.dead_between(alive, 0, 3, "pass_to_next")
    alive2 = np.array([False, True, True, True])
    assert V.dead_between(alive2, 0, 3, "pass_to_before_next")  # pass frame itself dead
    alive3 = np.array([True, False, True, True])
    assert V.dead_between(alive3, 0, 3, "pass_to_before_next")


def test_nearest_frame_tie_earlier():
    per = np.ones(3, int)
    ts = np.array([0.0, 0.04, 0.08])
    k = V.s53_nearest_frame(per, ts, [1, 1, 1], [0.02, 0.021, 0.059], "earlier")
    assert list(k) == [0, 1, 1]


# --- synthetic match ----------------------------------------------------------
def _match(events, extras_rows):
    """Team 0 defends +x in half 1 (raw GK at 100), team 1 attacks it. All static except
    small drift so velocities are defined. Ball raw path set per test via events."""
    n = 2 * N_HALF
    period = np.r_[np.ones(N_HALF), np.full(N_HALF, 2)].astype(np.int64)
    ts = np.r_[np.arange(N_HALF), np.arange(N_HALF)] / FPS
    X = np.zeros((n, 22))
    Y = np.tile(np.linspace(-20, 20, 11), 2)[None, :] + np.zeros((n, 1))
    h1 = period == 1
    X[:, 0] = np.where(h1, 100.0, 5.0)                       # team 0 GK
    for j in range(1, 11):
        X[:, j] = np.where(h1, 80.0 - 2.0 * j, 25.0 + 2.0 * j)  # team 0 line (raw 78 -> rot 27)
    X[:, 11] = np.where(h1, 5.0, 100.0)                      # team 1 GK
    for j in range(12, 22):
        X[:, j] = np.where(h1, 60.0 - 1.0 * (j - 12), 45.0 + 1.0 * (j - 12))
    BX = np.full(n, 60.0)
    BY = np.zeros(n)
    # ball travels to raw x = 95 (rot 10, behind the line) from frame 120 to 160
    BX[120:400] = np.r_[np.linspace(60.0, 95.0, 40), np.full(240, 95.0)]
    md = LF.MatchData(mid="SYN", X=X, Y=Y, BX=BX, BY=BY, period=period, ts=ts, frame_id=np.arange(n),
                      alive=np.ones(n, bool), own=np.ones(n, np.int64),
                      team_of=np.r_[np.zeros(11), np.ones(11)].astype(int),
                      pids=np.array([f"P{i}" for i in range(22)]),
                      positions=["Goalkeeper"] + ["Defender"] * 10 + ["Goalkeeper"] + ["Defender"] * 10,
                      starting=np.ones(22, bool), events=events,
                      ev_periods=[(1, 0.0, 40.0), (2, 1000.0, 1040.0)])
    extras = pd.DataFrame(extras_rows)
    return md, extras


def _events(rows):
    base = dict(type="PASS", name="pass", period=1, ts=0.0, team=1, pid="P12", x_m=60.0, y_m=0.0,
                end_x_m=np.nan, end_y_m=np.nan)
    ev = pd.DataFrame([{**base, **r} for r in rows])
    ex = [dict(kind=V.event_kind(r.get("type", "PASS"), r.get("name", "pass")), period_raw=r.get("period", 1),
               set_piece=r.get("_sp"), winner_team=r.get("_win", -1)) for r in rows]
    return ev.drop(columns=[c for c in ev.columns if c.startswith("_")]), ex


SYNC = {("SYN", 1): 0.0, ("SYN", 2): 0.0}


def _run(rows, opts=OPTS):
    ev, ex = _events(rows)
    md, extras = _match(ev, ex)
    return V.s53_match(md, extras, FOPTS, opts, SYNC, OBSO_KW)


def test_match_label_set_piece_and_tackling_winner():
    rows = [
        dict(ts=4.8, _sp="THROW_IN"),                                   # set piece -> excluded
        dict(ts=4.8),                                                   # behind-line pass
        dict(type="generic", name="TacklingGame", ts=6.4, team=-1, pid=None, _win=0),
    ]
    tab = _run(rows)
    assert tab.loc[0, "reason"] == "set_piece"
    r = tab.loc[1]
    assert pd.isna(r["reason"]) and r["behind"]
    assert np.isclose(r["end_x"], 10.0) and np.isclose(r["L"], 27.0)
    assert r["label"] == 0.0   # winner = defending team 0
    assert 0.0 <= r["C_main"] <= 1.0 and 0.0 <= r["C_laurie"] <= 1.0
    rows[2]["_win"] = 1
    assert _run(rows).loc[1, "label"] == 1.0


def test_match_not_behind_and_dead_and_foul():
    tab = _run([dict(ts=2.0), dict(ts=4.0)])   # end point = ball at 4.0 s (raw 60 -> rot 45)
    assert tab.loc[0, "reason"] == "not_behind_line"
    ev, ex = _events([dict(ts=4.8), dict(ts=6.4)])
    md, extras = _match(ev, ex)
    md.alive[150] = False
    assert V.s53_match(md, extras, FOPTS, OPTS, SYNC, OBSO_KW).loc[0, "reason"] == "dead_before_next"
    tab = _run([dict(ts=4.8), dict(type="FOUL_COMMITTED", name="foul", ts=5.0), dict(ts=6.4)])
    assert tab.loc[0, "reason"] == "next_excluded_type"


def test_ppcf_at_point_matches_obso_grid():
    rng = np.random.default_rng(2026)
    att_xy = rng.uniform([10, -30], [60, 30], (11, 2))
    def_xy = rng.uniform([5, -30], [50, 30], (11, 2))
    def_xy[0] = (12.0, 1.0)
    att_v, def_v = rng.normal(0, 2, (11, 2)), rng.normal(0, 2, (11, 2))
    ball = att_xy[3]
    fr = O.Frame(att_xy, att_v, def_xy, def_v, 0, 3, ball)
    cells, _ = O.make_grid()
    for params in V.s53_param_sets().values():
        prep = O.prepare_frame(fr, np.zeros(len(cells)), np.zeros(len(cells)), np.zeros(len(cells)),
                               params, ball_cell_eval_at_B=False)
        out = O.evaluate_gk_state(fr, prep, def_xy[0], def_v[0], params, c=-0.7, s_w=0.45, b=0.0,
                                  return_maps=True, **OBSO_KW)
        for ci in (0, 100, 517, 1800):
            pt = V.ppcf_at_point(cells[ci], ball, att_xy, att_v, def_xy, def_v, 0, 3, params, **OBSO_KW)
            assert np.isclose(pt["C"], out["C"][ci], atol=1e-12)


def test_param_sets_only_swap_three():
    s = V.s53_param_sets()
    m, l = dataclasses.asdict(s["main"]), dataclasses.asdict(s["laurie"])
    diff = {k for k in m if m[k] != l[k]}
    assert diff == {"sigma_t", "lambda_att", "kappa_def"}
    assert s["laurie"].sigma_t == 0.45 and s["laurie"].lambda_att == 4.3 and s["laurie"].kappa_def == 1.0
    assert s["main"].gk_lambda_box_only and s["laurie"].gk_lambda_box_only


# --- metrics --------------------------------------------------------------------
def test_auc_hand():
    y = [1, 0, 1, 0]
    p = [0.9, 0.8, 0.3, 0.3]
    # pairs (pos, neg): (0.9,0.8)=1 (0.9,0.3)=1 (0.3,0.8)=0 (0.3,0.3)=0.5 -> 2.5/4
    assert math.isclose(V.auc_score(y, p), 0.625)
    assert math.isnan(V.auc_score([1, 1], [0.2, 0.3]))


def test_log_loss_hand_and_clip():
    y = [1, 0]
    p = [0.8, 0.4]
    assert math.isclose(V.log_loss(y, p, 0.0), -(math.log(0.8) + math.log(0.6)) / 2)
    assert math.isclose(V.log_loss([1], [0.0], 1e-6), -math.log(1e-6))
    assert V.log_loss([1], [0.0], 0.0) == math.inf
    assert V.log_loss([1, 0], [1.0, 0.0], 0.0) == 0.0


def test_calibration_equal_width():
    tab = V.calibration_table([1, 0, 1, 1], [0.05, 0.05, 0.95, 1.0], "equal_width")
    assert len(tab) == 10 and tab.loc[0, "n"] == 2 and tab.loc[9, "n"] == 2
    assert math.isclose(tab.loc[0, "obs_rate"], 0.5) and math.isclose(tab.loc[9, "mean_pred"], 0.975)


def _metrics(ll_main, ll_laurie):
    return dict(sets=dict(main=dict(log_loss=ll_main), laurie=dict(log_loss=ll_laurie)))


def test_select_set_and_tie():
    assert V.select_set(_metrics(0.5, 0.6), OPTS) == "main"
    assert V.select_set(_metrics(0.7, 0.6), OPTS) == "laurie"
    with pytest.raises(V.S53TieUnresolved):
        V.select_set(_metrics(0.6, 0.6), OPTS)
    keep = dataclasses.replace(OPTS, s53_tie_rule="keep_main")
    assert V.select_set(_metrics(0.6, 0.6), keep) == "main"


def test_metrics_table_uses_only_included_rows():
    tab = pd.DataFrame(dict(reason=[None, None, "set_piece"], label=[1.0, 0.0, 1.0],
                            C_main=[0.8, 0.4, 0.0], C_laurie=[0.6, 0.6, 0.0],
                            nc_main=[False] * 3, nc_laurie=[False] * 3))
    m = V.s53_metrics(tab, OPTS)
    assert m["n"] == 2 and m["n_pos"] == 1
    assert math.isclose(m["sets"]["main"]["log_loss"], -(math.log(0.8) + math.log(0.6)) / 2)
    assert V.select_set(m, OPTS) == "main"


# --- None switches -----------------------------------------------------------
@pytest.mark.parametrize("name", [f.name for f in dataclasses.fields(V.S53Options)])
def test_none_switch_raises(name):
    with pytest.raises(NotImplementedError):
        V.require53(dataclasses.replace(OPTS, **{name: None}), name)


def test_none_sync_and_obso_switches_raise():
    ev, ex = _events([dict(ts=4.8), dict(ts=6.4)])
    md, extras = _match(ev, ex)
    with pytest.raises(NotImplementedError):
        V.s53_match(md, extras, FOPTS, OPTS, None, OBSO_KW)
    with pytest.raises(NotImplementedError):
        V.s53_match(md, extras, FOPTS, V.S53Options(), SYNC, OBSO_KW)
    for k in ("laurie_shortcuts", "exempt_ball_carrier", "ppcf_overflow"):
        with pytest.raises(NotImplementedError):
            V.s53_match(md, extras, FOPTS, OPTS, SYNC, {**OBSO_KW, k: None})
