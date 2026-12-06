"""Synthetic-data tests for load_frames (plan 3-2, 3-3, 3-4)."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from gk_sweeper import load_frames as LF

DECIDED = LF.FrameOptions(
    player_count_rule="red_card_adjusted", sg_polyorder=1, speed_clip="magnitude",
    flicker_no_prev="merge_next", window_anchor="timestamp", carrier_pool="attacking",
    near_line_def="plan42_excl_carrier", fix_misassigned_period=True,
    seq_break_on_missing=False, attacking_team_source="sequence",
    flicker_chain_rule="cumulative", seq_wait_boundary="ge", ball_out_of_pitch="drop",
)


# --- coordinates and rotation -------------------------------------------------
def test_to_pitch_xy():
    X, Y = LF.to_pitch_xy([0.0, 1.0, 0.5], [0.5, 0.0, 1.0])
    assert np.allclose(X, [0, 105, 52.5]) and np.allclose(Y, [0, -34, 34])


def test_rotation_round_trip_and_goal():
    rng = np.random.default_rng(2026)
    x, y = rng.uniform(0, 105, 50), rng.uniform(-34, 34, 50)
    f = rng.random(50) < 0.5
    x2, y2 = LF.rotate_xy(*LF.rotate_xy(x, y, f), f)
    assert np.allclose(x2, x) and np.allclose(y2, y)
    # goal defended at +x (105, 0) maps to G = (0, 0); posts (105, +-3.66) -> (0, -+3.66)
    gx, gy = LF.rotate_xy(np.array([105.0, 105.0, 105.0]), np.array([0.0, 3.66, -3.66]), np.ones(3, bool))
    assert np.allclose(gx, 0) and np.allclose(gy, [0, -3.66, 3.66])


def test_flip_table_and_frame_flip():
    # team 0 GK at x=100 in period 1, x=5 in period 2; team 1 opposite
    period = np.r_[np.ones(10), np.full(10, 2)].astype(int)
    X = np.zeros((20, 2))
    X[:10, 0], X[10:, 0] = 100, 5
    X[:10, 1], X[10:, 1] = 5, 100
    flip, _ = LF.gk_flip_table(X, period, np.ones(20, bool), {0: 0, 1: 1})
    assert flip == {(0, 1): True, (0, 2): False, (1, 1): False, (1, 2): True}
    def_team = np.r_[np.zeros(5), np.ones(5), np.zeros(5), np.ones(5)].astype(int)
    f = LF.frame_flip(def_team, period, flip)
    assert f.tolist() == [True] * 5 + [False] * 10 + [True] * 5
    # after rotation each defending GK sits near x = 0
    xr, _ = LF.rotate_xy(X[np.arange(20), def_team], np.zeros(20), f)
    assert (xr <= 5).all()


def test_flip_table_all_vs_alive_disagree_raises():
    X = np.r_[np.full(10, 100.0), np.full(5, 5.0)][:, None].repeat(2, 1)
    alive = np.r_[np.zeros(10, bool), np.ones(5, bool)]
    with pytest.raises(ValueError):
        LF.gk_flip_table(X, np.ones(15, int), alive, {0: 0, 1: 1})


def test_rotate_events_follows_non_owner():
    md = _synthetic_match()
    flip = {(0, 1): True, (1, 1): False}
    ev = pd.DataFrame(dict(period=[1, 1], ts=[0.0, 1.0], x_m=[100.0, 100.0], y_m=[10.0, 10.0],
                           end_x_m=[np.nan, np.nan], end_y_m=[np.nan, np.nan], team=[1, 1]))
    md.own[:] = 1  # team 1 owns -> defending team 0 -> flipped
    kw = dict(missing_owner="drop", sync_offsets={("SYN", 1): 0.0}, fix_misassigned_period=True,
              frame_tie="earlier")
    out = LF.rotate_events(ev, md, flip, **kw)
    assert np.allclose(out["x_rot"], 5.0) and np.allclose(out["y_rot"], -10.0)


def test_rotate_events_switches_offset_and_missing_owner():
    md = _synthetic_match()
    flip = {(0, 1): True, (1, 1): False}
    md.own[:] = 1
    md.own[100:] = -1  # no owner from 4.0 s
    ev = pd.DataFrame(dict(period=[1, 1], ts=[3.0, 5.0], x_m=[100.0, 100.0], y_m=[10.0, 10.0],
                           end_x_m=[np.nan] * 2, end_y_m=[np.nan] * 2, team=[1, 1]))
    base = dict(missing_owner="drop", sync_offsets={("SYN", 1): 0.0}, fix_misassigned_period=True,
                frame_tie="earlier")
    for k in base:
        with pytest.raises(NotImplementedError):
            LF.rotate_events(ev, md, flip, **{**base, k: None})
    with pytest.raises(KeyError):
        LF.rotate_events(ev, md, flip, **{**base, "sync_offsets": {("SYN", 2): 0.0}})
    out = LF.rotate_events(ev, md, flip, **base)
    assert out["x_rot"].iloc[0] == pytest.approx(5.0) and np.isnan(out["x_rot"].iloc[1])
    out = LF.rotate_events(ev, md, flip, **{**base, "missing_owner": "opponent_of_event_team"})
    assert np.allclose(out["x_rot"], 5.0)  # event team 1 -> defending team 0 -> flipped
    # +1.52 s offset moves the first event (3.0 s) into the ownerless part
    out = LF.rotate_events(ev, md, flip, **{**base, "sync_offsets": {("SYN", 1): 1.52}})
    assert out["trk_index"].iloc[0] == 113 and np.isnan(out["x_rot"].iloc[0])


def test_nearest_frame_tie_rules():
    """G-67 (D-048): an exact midpoint goes to the previous frame with tie='earlier'."""
    per = np.r_[np.ones(5), np.full(5, 2)].astype(int)
    ts = np.r_[np.arange(5), np.arange(5)] * 0.04
    ev_t = [0.02, 0.021, 0.019, 0.06, 0.1, 0.02, -1.0, 9.0]
    ev_p = [1, 1, 1, 1, 1, 2, 2, 2]
    k = LF.nearest_frame(per, ts, ev_p, ev_t, tie="earlier")
    assert k.tolist() == [0, 1, 0, 1, 2, 5, 5, 9]
    # midpoint built by float arithmetic (offset grid + event ts) still resolves to 'earlier'
    k = LF.nearest_frame(per, ts, [1, 1], [0.1 - 0.04 + 1e-12, 0.14 - 0.04 - 1e-12], tie="earlier")
    assert k.tolist() == [1, 2]
    # legacy rule (default) unchanged: strict '<' sends the exact 0.02 midpoint to the later frame
    assert LF.nearest_frame(per, ts, [1], [0.02]).tolist() == [1]
    assert LF.nearest_frame(per, ts, [3], [0.02]).tolist() == [-1]  # no frame in that period
    with pytest.raises(ValueError):
        LF.nearest_frame(per, ts, [1], [0.02], tie="later")


def test_rotate_events_frame_tie_earlier():
    md = _synthetic_match()
    flip = {(0, 1): True, (1, 1): False}
    ev = pd.DataFrame(dict(period=[1], ts=[0.02], x_m=[100.0], y_m=[10.0],
                           end_x_m=[np.nan], end_y_m=[np.nan], team=[1]))
    kw = dict(missing_owner="drop", sync_offsets={("SYN", 1): 0.0}, fix_misassigned_period=True)
    out = LF.rotate_events(ev, md, flip, **kw, frame_tie="earlier")
    assert out["trk_index"].iloc[0] == 0
    with pytest.raises(ValueError):
        LF.rotate_events(ev, md, flip, **kw, frame_tie="later")


# --- goalkeepers, missing filter, dismissals -----------------------------------
def test_identify_goalkeepers():
    team = [0, 0, 0, 1, 1, 1]
    pos = ["Goalkeeper", "Left Back", "Goalkeeper", "Striker", "Goalkeeper", "Goalkeeper"]
    start = [False, True, True, True, True, False]
    assert LF.identify_goalkeepers(team, pos, start) == {0: 2, 1: 4}
    with pytest.raises(ValueError):
        LF.identify_goalkeepers(team, pos, [True] * 6)


def test_expected_counts_after_dismissal():
    period = np.array([1, 1, 1, 2, 2])
    ts = np.array([0.0, 10.0, 20.0, 0.0, 5.0])
    cards = [(1, 1, 10.0), (0, 2, 5.0)]
    e = LF.expected_counts(period, ts, cards, "red_card_adjusted")
    assert e[1].tolist() == [11, 10, 10, 10, 10]
    assert e[0].tolist() == [11, 11, 11, 11, 10]
    lit = LF.expected_counts(period, ts, cards, "literal")
    assert (lit[0] == 11).all() and (lit[1] == 11).all()


def test_dismissals_and_period_fix():
    ev = pd.DataFrame(dict(type=["CARD", "CARD", "CARD", "PASS"], period=[1, 2, 2, 2],
                           ts=[5.0, -1000.0, 30.0, 1.0], team=[0, 1, 0, 1],
                           card=["FIRST_YELLOW", "RED", "SECOND_YELLOW", None]))
    per = [(1, "2023-01-01T15:30:00+00:00", "2023-01-01T16:15:00+00:00"),
           (2, "2023-01-01T16:30:00+00:00", "2023-01-01T17:15:00+00:00")]
    fixed = LF.fix_event_periods(ev, per, True)
    assert fixed.loc[1, "period"] == 1 and fixed.loc[1, "ts"] == pytest.approx(3600 - 1000)
    assert LF.dismissals(fixed) == [(1, 1, 2600.0), (0, 2, 30.0)]
    assert LF.fix_event_periods(ev, per, False).loc[1, "period"] == 2


def test_missing_filter():
    X = np.zeros((3, 4))
    team = np.array([0, 0, 1, 1])
    X[1, 3] = np.nan  # team 1 GK missing
    X[2, 2] = np.nan  # team 1 field player missing
    exp = {0: np.full(3, 2), 1: np.array([2, 2, 1])}
    gk_ok, cnt_ok = LF.missing_filter(X, team, {0: 0, 1: 3}, exp)
    assert gk_ok.tolist() == [True, False, True]
    assert cnt_ok.tolist() == [True, False, True]


# --- velocity -----------------------------------------------------------------
def test_sg_velocity_linear_and_segments():
    n = 20
    t = np.arange(n) * 0.04
    X = np.c_[3.0 * t, 3.0 * t]
    Y = np.zeros((n, 2))
    X[10:14, 1] = np.nan  # player 1 segments: 0-9 (10 frames) and 14-19 (6 frames, too short)
    vx, vy, st = LF.sg_velocity(X, Y, [(0, n)], 1, "magnitude")
    assert np.allclose(vx[:, 0], 3.0)
    assert np.allclose(vx[:10, 1], 3.0) and np.isnan(vx[10:, 1]).all()
    assert st["short_segments"] == 1


def test_speed_cap_magnitude_vs_component():
    vx, vy = np.array([12.0, 9.0]), np.array([9.0, 0.0])
    a, b, c = LF.cap_speed(vx, vy, "magnitude")
    assert np.hypot(a[0], b[0]) == pytest.approx(12.0) and a[1] == 9.0 and c == 1
    a, b, _ = LF.cap_speed(vx, vy, "component")
    assert a[0] == 12.0 and b[0] == 9.0


# --- sequences and windows ------------------------------------------------------
def _seq(own, runs, mode="merge_next", chain="cumulative"):
    return LF.possession_sequences(np.array(own), runs, mode, chain)


def test_flicker_chain_rule_cumulative_vs_per_run():
    own = [1, 1, 0, 0, 0] + [1] * 10
    sid, team, start, n = _seq(own, [(0, 15)], chain="cumulative")
    # 2 + 3 = 5 frames -> a team-0 sequence over frames 0-4, then team 1
    assert n == 2 and (sid[:5] == 0).all() and (team[:5] == 0).all() and (sid[5:] == 1).all()
    assert start[5] == 5
    sid, team, start, n = _seq(own, [(0, 15)], chain="per_run")
    # 2 and 3 are each < 5 -> both wait for the 10-frame team-1 run
    assert n == 1 and (sid == 0).all() and (team == 1).all() and (start == 0).all()


def test_missing_owner_sequence_raises():
    with pytest.raises(ValueError):
        _seq([0] * 6 + [-1] * 5, [(0, 11)])
    with pytest.raises(ValueError):
        _seq([-1] * 6, [(0, 6)])
    # a short ownerless flicker merged into the previous sequence is allowed
    sid, team, _, n = _seq([0] * 6 + [-1] * 2 + [0] * 3, [(0, 11)])
    assert n == 1 and (team == 0).all()


def test_build_frames_missing_owner_on_filtered_frames_raises():
    md = _synthetic_match(red_at=4.0)
    md.own[150:] = -1  # ownerless frames that fail the literal count filter
    with pytest.raises(ValueError):
        LF.build_frames(md, dataclasses.replace(DECIDED, player_count_rule="literal"))


def test_seq_wait_boundary():
    el = np.array([1.96, 2.0 - 1e-12, 2.0, 2.04])
    assert LF.sequence_wait_ok(el, "ge").tolist() == [False, True, True, True]
    assert LF.sequence_wait_ok(el, "gt").tolist() == [False, False, False, True]
    _, _, rep = LF.build_frames(_synthetic_match(), dataclasses.replace(DECIDED, seq_wait_boundary="gt"))
    assert rep["funnel"]["seq_warmup_lt2s"] == 51


def test_flicker_merged_into_previous():
    own = [0] * 10 + [1] * 3 + [0] * 10 + [1] * 8
    sid, team, start, n = _seq(own, [(0, len(own))])
    assert n == 2
    assert (sid[:23] == 0).all() and (team[:23] == 0).all() and (sid[23:] == 1).all()
    assert start[22] == 0 and start[23] == 23


def test_flicker_without_previous_merge_next_and_drop():
    own = [1] * 2 + [0] * 2 + [1] * 10
    sid, team, start, n = _seq(own, [(0, len(own))], "merge_next")
    # 2 (team 1) + 2 (team 0) = 4 < 5 -> waits; joins the long team-1 block
    assert n == 1 and (sid == 0).all() and (team == 1).all() and (start == 0).all()
    sid, team, start, n = _seq(own, [(0, len(own))], "drop")
    assert n == 1 and (sid[:4] == -1).all() and (sid[4:] == 0).all() and start[4] == 4


def test_dead_ball_breaks_sequence():
    period = np.ones(30, int)
    fid = np.arange(30)
    alive = np.ones(30, bool)
    alive[15] = False
    runs = LF.contiguous_runs(alive, period, fid)
    assert runs == [(0, 15), (16, 30)]
    sid, team, start, n = _seq([0] * 30, runs)
    assert n == 2 and sid[14] != sid[16] and start[16] == 16 and sid[15] == -1


def test_runs_break_on_period_and_frame_gap():
    runs = LF.contiguous_runs(np.ones(6, bool), np.array([1, 1, 1, 2, 2, 2]), np.array([0, 1, 3, 4, 5, 6]))
    assert runs == [(0, 2), (2, 3), (3, 6)]


def test_window_first_frame():
    ts = np.arange(0, 3, 0.04)
    k = LF.window_index(ts)
    assert k[24] == 0 and k[25] == 1  # 0.96 s -> window 0, 1.00 s -> window 1
    mask = np.zeros(len(ts), bool)
    mask[[5, 10, 30, 60, 70]] = True
    keep = LF.first_per_window(mask, np.ones(len(ts), int), k)
    assert np.where(keep)[0].tolist() == [5, 30, 60]


# --- context variables -----------------------------------------------------------
def test_depth_and_lateral():
    d, lat = LF.depth_and_lateral(10.0, 0.0, 30.0, 0.0)
    assert d == pytest.approx(10) and lat == pytest.approx(0)
    d, lat = LF.depth_and_lateral(0.0, 5.0, 30.0, 30.0)
    assert d == pytest.approx(5 / np.sqrt(2)) and lat == pytest.approx(5 / np.sqrt(2))
    _, lat = LF.depth_and_lateral(0.0, -5.0, 30.0, 0.0)
    assert lat == pytest.approx(-5)


def test_offside_line_and_near_line_definitions():
    def_all = np.array([3.0, 20.0, 22.0, 25.0])  # GK + 3 field
    def_field = def_all[1:]
    assert LF.offside_line_42(def_all, 60.0) == 20.0
    assert LF.offside_line_42(def_all, 15.0) == 15.0
    # GK ahead of the last field player: line retreats to that player
    assert LF.offside_line_42(np.array([24.0, 20.0, 22.0]), 60.0) == 22.0
    att = np.array([19.9, 19.7, 21.0, 24.9, 26.0, 40.0])
    # L = 20, band x <= 25; plan42 line 20 -> onside x >= 19.8
    assert LF.near_line_attackers(att, -1, def_all, def_field, 60.0, "plan42_excl_carrier") == 3
    assert LF.near_line_attackers(att, 2, def_all, def_field, 60.0, "plan42_excl_carrier") == 2
    assert LF.near_line_attackers(att, 2, def_all, def_field, 60.0, "L_incl_carrier") == 2  # 21.0, 24.9


def test_near_line_variants():
    def_all = np.array([3.0, 20.0, 22.0, 25.0])  # GK + 3 field: L = 20, line42 = 20
    def_field = def_all[1:]
    att = np.array([19.9, 19.7, 21.0, 24.9, 26.0, 40.0, 19.4])
    v = LF.near_line_variants(att, 2, def_all, def_field, 60.0)  # carrier at 21.0
    assert v["line42"] == 20.0
    assert v["n_near42_excl"] == LF.near_line_attackers(att, 2, def_all, def_field, 60.0,
                                                        "plan42_excl_carrier") == 2  # 19.9, 24.9
    assert v["carrier_near42"] and v["carrier_in_band"] and v["n_near42_incl"] == 3
    assert v["n_near42_incl"] == v["n_near42_excl"] + int(v["carrier_near42"])
    # |x - 20| <= 0.5 (non-carrier): 19.9, 19.7 ; |x - 19.8| <= 0.5: 19.9, 19.7, 19.4
    assert v["n_offside_border"] == 2 and v["n_offside_border_thr"] == 3
    assert v["n_nearL_incl"] == LF.near_line_attackers(att, 2, def_all, def_field, 60.0,
                                                       "L_incl_carrier") == 2
    assert v["n_nearL_excl"] == 1
    # carrier behind the 4-2 line (offside position): in band, not near42; no carrier
    v2 = LF.near_line_variants(att, 6, def_all, def_field, 60.0)
    assert not v2["carrier_near42"] and v2["carrier_in_band"] and v2["n_near42_incl"] == 3
    v3 = LF.near_line_variants(att, -1, def_all, def_field, 60.0)
    assert not v3["carrier_in_band"] and v3["n_near42_excl"] == v3["n_near42_incl"] == 3


def test_near_line_def_none_gives_nan_and_variants():
    frames, _, _ = LF.build_frames(_synthetic_match(), dataclasses.replace(DECIDED, near_line_def=None))
    assert frames["n_near_line"].isna().all()
    for col in ("line42", "n_near42_excl", "n_near42_incl", "carrier_near42", "carrier_in_band",
                "n_offside_border", "n_offside_border_thr", "n_nearL_incl", "n_nearL_excl"):
        assert col in frames
    ref, _, _ = LF.build_frames(_synthetic_match(), DECIDED)
    assert (ref["n_near_line"] == frames["n_near42_excl"]).all()


# --- switches -----------------------------------------------------------------------
@pytest.mark.parametrize("name", [f.name for f in dataclasses.fields(LF.FrameOptions)
                                  if f.name not in ("fix_misassigned_period", "near_line_def")])
def test_none_switch_raises(name):
    md = _synthetic_match()
    opts = dataclasses.replace(DECIDED, **{name: None})
    with pytest.raises(NotImplementedError):
        LF.build_frames(md, opts)


def test_fix_period_switch_required_for_red_card_rule():
    with pytest.raises(NotImplementedError):
        LF.build_frames(_synthetic_match(), dataclasses.replace(DECIDED, fix_misassigned_period=None))


def test_invalid_switch_value():
    with pytest.raises(ValueError):
        LF.require(dataclasses.replace(DECIDED, sg_polyorder=True), "sg_polyorder")


def test_default_options_all_none():
    assert all(getattr(LF.FrameOptions(), f.name) is None for f in dataclasses.fields(LF.FrameOptions))


# --- end to end on a synthetic match ------------------------------------------------
def _synthetic_match(n=200, red_at=None):
    """Team 0 (players 0-10, GK 0) defends +x in period 1; team 1 (11-21, GK 11) attacks.
    Team 1 owns the ball throughout; ball carried by player 15 at x ~ 50."""
    P = 22
    t = np.arange(n) * 0.04
    X = np.zeros((n, P))
    Y = np.zeros((n, P))
    X[:, 0] = 95.0  # team 0 GK near +x goal
    X[:, 1:11] = 70.0 + np.arange(10)[None, :]
    Y[:, 1:11] = np.linspace(-20, 20, 10)[None, :]
    X[:, 11] = 8.0
    X[:, 12:22] = 50.0 + np.arange(10)[None, :] * 2
    Y[:, 12:22] = np.linspace(-25, 25, 10)[None, :]
    X[:, 15] = 50.0 + 1.0 * t  # carrier moves at 1 m/s
    Y[:, 15] = 0.0
    BX, BY = X[:, 15] + 0.5, np.zeros(n)
    team = np.r_[np.zeros(11), np.ones(11)].astype(int)
    pos = ["Goalkeeper"] + ["Defender"] * 10 + ["Goalkeeper"] + ["Striker"] * 10
    ev = pd.DataFrame(dict(type=["PASS"], period=[1], ts=[0.0], team=[1], card=[None]))
    if red_at is not None:
        X[t >= red_at, 21] = np.nan
        ev = pd.DataFrame(dict(type=["CARD"], period=[1], ts=[red_at], team=[1], card=["RED"]))
    return LF.MatchData(
        mid="SYN", X=X, Y=Y, BX=BX, BY=BY, period=np.ones(n, int), ts=t, frame_id=np.arange(n),
        alive=np.ones(n, bool), own=np.ones(n, int), team_of=team,
        pids=np.array([f"p{i}" for i in range(P)]), positions=pos, starting=np.ones(P, bool),
        events=ev, ev_periods=[(1, 0.0, 3000.0), (2, 3600.0, 6600.0)],
    )


def test_build_frames_end_to_end():
    frames, arrays, rep = LF.build_frames(_synthetic_match(), DECIDED)
    # 200 frames = 8 s; warm-up 2 s -> windows 2..7 -> 6 frames, first frame of each window
    assert len(frames) == 6 and frames["window_k"].tolist() == [2, 3, 4, 5, 6, 7]
    assert frames["frame_id"].tolist() == [50, 75, 100, 125, 150, 175]
    r = frames.iloc[0]
    # rotation: team 0 GK at 95 -> 10; carrier at ~52 -> ~53; ball |B| ~ 52.5
    assert r.gk_x == pytest.approx(10.0) and r.carrier_pid == "p15"
    assert r.ball_x == pytest.approx(105 - 52.5) and r.B == pytest.approx(52.5)
    assert r.L == pytest.approx(105 - 79.0) and r.pressure == 0
    assert r.d_obs == pytest.approx(10.0) and r.lateral == pytest.approx(0.0)
    assert r.gk_vx == pytest.approx(0.0)
    assert arrays["att_v"][0, :, 0][arrays["att_pid"][0] == "p15"][0] == pytest.approx(-1.0)
    assert arrays["def_pid"][0][0] == "p0" and arrays["def_xy"].shape == (6, 11, 2)
    f = rep["funnel"]
    assert f["seq_warmup_lt2s"] == 50 and f["selected"] == 6 and f["player_count_mismatch"] == 0


def _ball_out_match():
    md = _synthetic_match()
    md.Y[100:125, 15] = 34.5  # carrier and ball over the touchline during window 4
    md.BY[100:125] = 34.5
    return md


def test_ball_out_of_pitch_drop_and_clip():
    frames, _, rep = LF.build_frames(_ball_out_match(), DECIDED)
    assert rep["funnel"]["ball_out_of_pitch_dropped"] == 25 and rep["funnel"]["selected"] == 5
    assert 4 not in frames["window_k"].tolist()
    frames, _, rep = LF.build_frames(_ball_out_match(), dataclasses.replace(DECIDED, ball_out_of_pitch="clip"))
    f = rep["funnel"]
    assert f["ball_out_of_pitch_dropped"] == 0 and f["ball_out_of_pitch_clipped"] == 25
    assert f["selected"] == 6 and rep["ball_clipped_selected"] == 1
    assert frames.set_index("window_k").loc[4, "ball_y"] == pytest.approx(-34.0)


def test_build_frames_red_card_rules():
    md = _synthetic_match(red_at=4.0)
    _, _, rep = LF.build_frames(md, DECIDED)
    assert rep["funnel"]["player_count_mismatch"] == 0 and rep["funnel"]["selected"] == 6
    _, _, rep = LF.build_frames(md, dataclasses.replace(DECIDED, player_count_rule="literal"))
    assert rep["funnel"]["player_count_mismatch"] == 100 and rep["funnel"]["selected"] == 2
