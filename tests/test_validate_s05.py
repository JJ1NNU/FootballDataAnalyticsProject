"""Synthetic tests for validate.py 5-1 (coordinates) and 5-2 (sync) (plan section 5)."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from gk_sweeper import load_frames as LF
from gk_sweeper import validate as V

FOPTS = LF.FrameOptions(player_count_rule="literal", fix_misassigned_period=True)
DECIDED = V.S05Options(s51_frames="filtered_alive_all_possession", s51_sign_rule="rotated_positive",
                       sync_reference="passer", sync_threshold_m=3.0, sync_fail_action="exclude_half",
                       offset_tie_rule="min_abs", offset_apply_rule="always_best",
                       sync_frame_tie="earlier")
FPS = 25.0
N_HALF = 2500  # 100 s per half


# --- synthetic match --------------------------------------------------------
def _match(gk0=(95.0, 10.0), line0=(80.0, 25.0), events=None, ev_periods=None):
    """Two teams of 11 (index 0 / 11 = GKs). Team 0 defends +x in half 1, -x in half 2."""
    n = 2 * N_HALF
    period = np.r_[np.ones(N_HALF), np.full(N_HALF, 2)].astype(np.int64)
    ts = np.r_[np.arange(N_HALF), np.arange(N_HALF)] / FPS
    t = ts.copy()
    X = np.zeros((n, 22))
    Y = np.zeros((n, 22))
    h1 = period == 1
    # team 0: GK and field players; field players spread forward of the line
    X[h1, 0], X[~h1, 0] = gk0
    for j in range(1, 11):
        X[h1, j] = line0[0] - 3.0 * (j - 1)
        X[~h1, j] = line0[1] + 3.0 * (j - 1)
    # team 1 mirrors team 0
    X[:, 11] = 105.0 - X[:, 0]
    X[:, 12:22] = 105.0 - X[:, 1:11]
    Y[:, :] = np.linspace(-20, 20, 22)[None, :]
    # player 5 (team 0) moves on a smooth non-periodic path; ball path is another curve
    X[:, 5] = 52.5 + 20 * np.sin(0.37 * t) + 5 * np.sin(1.3 * t)
    Y[:, 5] = 15 * np.cos(0.23 * t)
    BX = 52.5 + 25 * np.cos(0.31 * t + 1.0)
    BY = 20 * np.sin(0.41 * t)
    return LF.MatchData(
        mid="SYN", X=X, Y=Y, BX=BX, BY=BY, period=period, ts=ts, frame_id=np.arange(n),
        alive=np.ones(n, bool), own=np.zeros(n, np.int64), team_of=np.r_[np.zeros(11), np.ones(11)].astype(int),
        pids=np.array([f"P{i}" for i in range(22)]),
        positions=["Goalkeeper"] + ["Defender"] * 10 + ["Goalkeeper"] + ["Defender"] * 10,
        starting=np.ones(22, bool),
        events=events if events is not None else pd.DataFrame(),
        ev_periods=ev_periods or [(1, 0.0, 100.0), (2, 1000.0, 1100.0)])


def _events(md, true_off_passer, true_off_ball, ref, n=80, seed=2026):
    """PASS events whose start equals the reference position at ts + true offset."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in (1, 2):
        for t in np.round(rng.uniform(5, 95, n) * FPS) / FPS:
            if ref == "passer":
                k = np.where((md.period == p) & np.isclose(md.ts, t + true_off_passer[p]))[0][0]
                x, y = md.X[k, 5], md.Y[k, 5]
            else:
                k = np.where((md.period == p) & np.isclose(md.ts, t + true_off_ball[p]))[0][0]
                x, y = md.BX[k], md.BY[k]
            rows.append(dict(type="PASS", period=p, ts=float(t), team=0, pid="P5", x_m=x, y_m=y))
    return pd.DataFrame(rows)


# --- 5-1 ---------------------------------------------------------------------
def _s51(md, rule):
    gk = LF.identify_goalkeepers(md.team_of, md.positions, md.starting)
    flip, _ = LF.gk_flip_table(md.X, md.period, md.alive, gk)
    tab = V.s51_table(md.X, md.period, md.team_of, gk, flip, md.alive)
    tab["sign_ok"] = V.s51_sign_ok(tab, rule)
    return tab


def test_s51_values_and_range_pass():
    tab = _s51(_match(), "rotated_positive")
    t0 = tab[tab.team == 0].set_index("period")
    # half 1: GK raw 95 -> rotated 10; line raw 80 -> 25; gap 15. Half 2: GK 10, line 25.
    assert np.allclose(t0["gk_x_med"], [10, 10]) and np.allclose(t0["gap_med"], [15, 15])
    assert list(t0["flip"]) == [True, False]
    assert tab["gk_x_in_range"].all() and tab["gap_in_range"].all() and tab["sign_ok"].all()
    judged = V.s51_judge(tab.drop(columns="sign_ok"), DECIDED)
    assert judged["pass"].all()


def test_s51_range_fail():
    tab = _s51(_match(gk0=(105 - 30.0, 30.0), line0=(105 - 32.0, 32.0)), "rotated_positive")
    t0 = tab[tab.team == 0]
    assert not t0["gk_x_in_range"].any()   # x = 30 > 25
    assert not t0["gap_in_range"].any()    # gap = 2 < 10


def test_s51_sign_flip_rotated_positive():
    # half 2: field line behind the GK (gap negative) -> sign flips between halves
    md = _match(line0=(80.0, 25.0))
    md.X[md.period == 2, 1] = 5.0
    tab = _s51(md, "rotated_positive")
    t0 = tab[tab.team == 0].set_index("period")
    assert t0.loc[1, "gap_med"] > 0 and t0.loc[2, "gap_med"] < 0
    assert not t0["sign_ok"].any() and tab[tab.team == 1]["sign_ok"].all()


def test_s51_sign_raw_side_swap():
    ok = _s51(_match(), "raw_side_swap")
    assert ok["sign_ok"].all()
    # team 0 GK on the -x side in both halves (no swap) -> fails raw_side_swap only
    bad = _match(gk0=(10.0, 10.0), line0=(25.0, 25.0))
    bad.X[:, 1:11] = np.where(bad.period[:, None] == 1, 25.0 + 3.0 * np.arange(10), bad.X[:, 1:11])
    t_raw = _s51(bad, "raw_side_swap")
    assert not t_raw[t_raw.team == 0]["sign_ok"].any()
    assert _s51(bad, "rotated_positive")[lambda d: d.team == 0]["sign_ok"].all()


def test_s51_sign_both():
    """G-64 (a): 'both' passes only when both readings pass."""
    assert _s51(_match(), "both")["sign_ok"].all()
    bad = _match(gk0=(10.0, 10.0), line0=(25.0, 25.0))
    bad.X[:, 1:11] = np.where(bad.period[:, None] == 1, 25.0 + 3.0 * np.arange(10), bad.X[:, 1:11])
    assert not _s51(bad, "both")[lambda d: d.team == 0]["sign_ok"].any()  # raw swap fails
    md = _match(line0=(80.0, 25.0))
    md.X[md.period == 2, 1] = 5.0
    assert not _s51(md, "both")[lambda d: d.team == 0]["sign_ok"].any()  # rotated sign fails


def test_s51_empty_half_is_reported_and_fails():
    md = _match()
    gk = LF.identify_goalkeepers(md.team_of, md.positions, md.starting)
    flip, _ = LF.gk_flip_table(md.X, md.period, md.alive, gk)
    tab = V.s51_table(md.X, md.period, md.team_of, gk, flip, md.period == 1)
    assert len(tab) == 4
    h2 = tab[tab.period == 2]
    assert (h2.n_frames == 0).all() and h2.gk_x_med.isna().all()
    assert not V.s51_judge(tab, DECIDED).loc[h2.index, "pass"].any()


def test_s51_frame_mask_requires_switches():
    md = _match()
    gk = LF.identify_goalkeepers(md.team_of, md.positions, md.starting)
    with pytest.raises(NotImplementedError, match="G-16"):
        V.s51_frame_mask(md, FOPTS, V.S05Options(), gk)
    with pytest.raises(NotImplementedError, match="G-01"):
        V.s51_frame_mask(md, LF.FrameOptions(), DECIDED, gk)
    md.X[:10, 3] = np.nan  # player missing -> count mismatch
    m, cnt = V.s51_frame_mask(md, FOPTS, DECIDED, gk)
    assert cnt["player_count_mismatch"] == 10 and cnt["used"] == len(m) - 10


# --- 5-2 ---------------------------------------------------------------------
TRUE_P = {1: 0.48, 2: -1.20}
TRUE_B = {1: -0.84, 2: 0.36}


@pytest.mark.parametrize("ref,truth", [("passer", TRUE_P), ("ball", TRUE_B)])
def test_offset_search_recovers_shift(ref, truth):
    md = _match()
    ev = _events(md, TRUE_P, TRUE_B, ref)
    rows = V.s52_half_rows(md, ev, ref, "min_abs")
    for r in rows:
        assert r["best_offset"] == pytest.approx(truth[r["period"]], abs=1e-9)
        assert r["median_at_best"] == pytest.approx(0.0, abs=1e-9)
        assert r["median_at0"] > 0.5


def test_reference_kinds_differ():
    md = _match()
    ev = _events(md, TRUE_P, TRUE_B, "passer")
    dp, _, _ = V.event_distances(md, ev, 0.0, "passer")
    db, _, _ = V.event_distances(md, ev, 0.0, "ball")
    assert not np.allclose(dp, db)
    # unknown passer -> NaN, counted
    ev.loc[0, "pid"] = "NOPE"
    d, _, unknown = V.event_distances(md, ev, 0.0, "passer")
    assert np.isnan(d[0]) and unknown.sum() == 1


def test_choose_offset_tie_rule():
    offs = V.sync_offsets_grid()
    assert len(offs) == 101 and offs[0] == -2.0 and offs[-1] == 2.0 and offs[50] == 0.0
    med = np.full(len(offs), 5.0)
    med[np.isclose(offs, -0.08)] = 1.0
    med[np.isclose(offs, 0.04)] = 1.0
    assert V.choose_offset(offs, med, "min_abs") == pytest.approx(0.04)
    med2 = np.full(len(offs), 5.0)
    med2[np.isclose(np.abs(offs), 0.04)] = 1.0
    with pytest.raises(ValueError, match="unresolved"):
        V.choose_offset(offs, med2, "min_abs")
    med3 = np.full(len(offs), 5.0)
    med3[10] = 2.0
    assert V.choose_offset(offs, med3, "min_abs") == pytest.approx(offs[10])


def test_run_s52_apply_rules_and_fail_actions():
    md = _match()
    md.events = _events(md, TRUE_P, TRUE_B, "passer")
    r = V.run_s52(md, FOPTS, DECIDED)
    assert r["offsets"] == {("SYN", 1): pytest.approx(0.48), ("SYN", 2): pytest.approx(-1.2)}
    assert r["table"]["pass"].all() and not r["excluded_halves"]
    # huge threshold + search_if_exceeds -> offset 0 (no search needed)
    r2 = V.run_s52(md, FOPTS, dataclasses.replace(DECIDED, sync_threshold_m=1e6,
                                                  offset_apply_rule="search_if_exceeds"))
    assert set(r2["offsets"].values()) == {0.0} and not r2["table"]["searched"].any()
    # unattainable threshold with ball reference -> exclude / stop
    tiny = dataclasses.replace(DECIDED, sync_reference="ball", sync_threshold_m=1e-6)
    r3 = V.run_s52(md, FOPTS, tiny)
    assert r3["excluded_halves"] == [("SYN", 1), ("SYN", 2)]
    with pytest.raises(V.SyncCheckFailed):
        V.run_s52(md, FOPTS, dataclasses.replace(tiny, sync_fail_action="stop"))


def test_g12b_fix_uses_load_frames():
    md = _match(ev_periods=[(1, 0.0, 100.0), (2, 1000.0, 1100.0)])
    ev = _events(md, TRUE_P, TRUE_B, "passer", n=20)
    # a first-half event recorded as period 2 with ts - 1000 (P2 start - P1 start)
    i = ev.index[ev.period == 1][0]
    ev.loc[i, ["period", "ts"]] = [2, ev.loc[i, "ts"] - 1000.0]
    md.events = ev
    fixed, cnt = V.pass_events(md, True)
    raw, _ = V.pass_events(md, False)
    assert cnt["pass_period_fixed"] == 1
    assert (fixed.period == 1).sum() == 20 and (raw.period == 1).sum() == 19
    with pytest.raises(NotImplementedError, match="G-12b"):
        V.run_s52(md, LF.FrameOptions(), DECIDED)


@pytest.mark.parametrize("field", ["sync_reference", "sync_threshold_m", "sync_fail_action",
                                   "offset_tie_rule", "offset_apply_rule", "sync_frame_tie"])
def test_none_switch_raises_s52(field):
    md = _match()
    md.events = _events(md, TRUE_P, TRUE_B, "passer", n=10)
    with pytest.raises(NotImplementedError):
        V.run_s52(md, FOPTS, dataclasses.replace(DECIDED, **{field: None}))


def test_none_switch_raises_s51_sign():
    md = _match()
    with pytest.raises(NotImplementedError, match="NEW-S05-1"):
        V.run_s51(md, FOPTS, dataclasses.replace(DECIDED, s51_sign_rule=None))


def test_bad_values_rejected():
    with pytest.raises(ValueError):
        V.require(dataclasses.replace(DECIDED, sync_reference="goal"), "sync_reference")
    with pytest.raises(ValueError):
        V.require(dataclasses.replace(DECIDED, sync_threshold_m=-1.0), "sync_threshold_m")


def test_offsets_json_round_trip(tmp_path):
    offs = {("J03WMX", 1): -0.48, ("J03WMX", 2): 0.16}
    assert V.offsets_from_json(V.offsets_to_json(offs)) == offs
    p = V.save_s05_json(dict(offsets=offs, table=pd.DataFrame(dict(a=[1]))), tmp_path / "x.json")
    assert '"J03WMX_1": -0.48' in p.read_text()


def test_s52_frame_tie_earlier_used():
    """G-67: run_s52 matches midpoint events to the previous frame (sync_frame_tie='earlier')."""
    md = _match()
    t = 10.02  # midpoint of frames 10.00 and 10.04 (half 1)
    k_prev = int(np.where((md.period == 1) & np.isclose(md.ts, 10.0))[0][0])
    ev = pd.DataFrame([dict(type="PASS", period=p, ts=t, team=0, pid="P5",
                            x_m=md.X[k_prev + (p - 1) * N_HALF, 5], y_m=md.Y[k_prev + (p - 1) * N_HALF, 5])
                       for p in (1, 2)])
    d, k, _ = V.event_distances(md, ev, 0.0, "passer", "earlier")
    assert k.tolist() == [k_prev, k_prev + N_HALF] and np.allclose(d, 0.0)
    md.events = ev
    r = V.run_s52(md, FOPTS, dataclasses.replace(DECIDED, offset_apply_rule="search_if_exceeds",
                                                 sync_threshold_m=3.5))
    assert set(r["offsets"].values()) == {0.0} and np.allclose(r["table"]["median_at0"], 0.0)
    with pytest.raises(ValueError):
        V.require(dataclasses.replace(DECIDED, sync_frame_tie="later"), "sync_frame_tie")


def test_decided_s05_values():
    from gk_sweeper import decided as D
    o = D.s05_options(sync_frame_tie=D.EVENTS["frame_tie"])
    assert o.sync_reference == "passer" and o.sync_threshold_m == 3.5 and o.sync_fail_action == "stop"
    assert o.s51_sign_rule == "both" and o.offset_tie_rule == "min_abs"
    assert o.offset_apply_rule == "search_if_exceeds" and o.sync_frame_tie == "earlier"
