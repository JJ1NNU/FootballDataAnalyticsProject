"""Synthetic tests for b selection (plan 4-4, item b)."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from gk_sweeper import b_select as bs
from gk_sweeper import config as cfg

SEED = 2026


def _synthetic(b_true, a_true=-0.4, n=60_000, seed=SEED):
    rng = np.random.default_rng(seed)
    p_shot = rng.uniform(0.01, 0.15, n)
    w = np.where(rng.uniform(size=n) < 0.3, rng.uniform(0.5, 1.0, n), rng.uniform(0.0, 0.2, n))
    p = expit(a_true + logit(bs.pshot_prime(p_shot, w, b_true)))
    y = (rng.uniform(size=n) < p).astype(int)
    return y, p_shot, w


@pytest.mark.parametrize("b_true", cfg.B_CANDIDATES)
def test_recovers_true_b(b_true):
    y, ps, w = _synthetic(b_true)
    res = bs.select_b(y, ps, w, b_tie_rule="smallest_b", event_count_rule="frames")
    assert res.checkable and res.status == bs.STATUS_SELECTED
    assert res.b_main == b_true
    assert res.loglik_gap_best_second > 0
    best = [f for f in res.fits if f.b == b_true][0]
    assert best.loglik_minus_best == 0.0


def test_intercept_absorbs_league_shift():
    a_true = -0.9
    y, ps, w = _synthetic(0.25, a_true=a_true, n=200_000)
    res = bs.select_b(y, ps, w, b_tie_rule="smallest_b", event_count_rule="frames")
    fit = [f for f in res.fits if f.b == 0.25][0]
    assert abs(fit.a - a_true) < 0.05
    assert abs(fit.score_at_a) < 1e-6


def test_fit_intercept_score_zero_and_mle():
    rng = np.random.default_rng(SEED)
    o = rng.normal(-2, 1, 5000)
    y = (rng.uniform(size=5000) < expit(0.3 + o)).astype(int)
    a, ll, sc = bs.fit_intercept(y, o)
    assert abs(sc) < 1e-8
    assert ll >= bs._loglik(y, a + 0.01 + o) and ll >= bs._loglik(y, a - 0.01 + o)
    with pytest.raises(ValueError):
        bs.fit_intercept(np.zeros(10), np.zeros(10))


def test_rule_30_events():
    y, ps, w = _synthetic(0.5, n=5000)
    idx = np.where(y == 1)[0]
    y2 = y.copy()
    y2[idx[cfg.B_MIN_COUNT - 1:]] = 0  # 29 events
    res = bs.select_b(y2, ps, w, event_count_rule="frames")
    assert not res.checkable and res.status == bs.STATUS_UNCHECKABLE
    assert res.b_main == cfg.B_FALLBACK and res.n_events == 29
    y2[idx[cfg.B_MIN_COUNT - 1]] = 1  # exactly 30 -> checkable
    assert bs.select_b(y2, ps, w, b_tie_rule="smallest_b", event_count_rule="frames").checkable


def test_rule_30_w_frames():
    y, ps, w = _synthetic(0.5, n=5000)
    w2 = np.minimum(w, 0.49)
    w2[:29] = 0.5  # 29 frames with w >= 0.5 (boundary counts)
    res = bs.select_b(y, ps, w2, event_count_rule="frames")
    assert res.n_w_ge_threshold == 29 and not res.checkable
    assert res.b_main == cfg.B_FALLBACK and res.status == bs.STATUS_UNCHECKABLE
    w2[29] = 0.5
    assert bs.select_b(y, ps, w2, b_tie_rule="smallest_b", event_count_rule="frames").n_w_ge_threshold == 30


def test_tie_switch(monkeypatch):
    # With w == 0 everywhere p_shot' is identical for every b, so the log-likelihoods tie exactly.
    rng = np.random.default_rng(SEED)
    n = 2000
    ps = rng.uniform(0.02, 0.1, n)
    y = (rng.uniform(size=n) < ps).astype(int)
    w0 = np.zeros(n)
    res = bs.select_b(y, ps, w0, event_count_rule="frames")  # n_w = 0 -> uncheckable, tie rule not consulted
    assert res.status == bs.STATUS_UNCHECKABLE and len(res.tied_b) == 3
    monkeypatch.setattr(cfg, "B_MIN_COUNT", 0)  # make the tie reach the selection step
    with pytest.raises(NotImplementedError):
        bs.select_b(y, ps, w0, event_count_rule="frames")
    assert bs.select_b(y, ps, w0, b_tie_rule="smallest_b", event_count_rule="frames").b_main == 0.0
    assert bs.select_b(y, ps, w0, b_tie_rule="fallback_if_tied", event_count_rule="frames").b_main == 0.25


# ---------------------------------------------------------------------------
# Event matching
# ---------------------------------------------------------------------------
def _match_fixture():
    fps = 25
    ts = np.arange(0, 60, 1 / fps)
    period = np.ones_like(ts, dtype=int)
    seq = np.full(ts.size, -1)
    seq[(ts >= 0) & (ts < 20)] = 0
    seq[(ts >= 20) & (ts < 40)] = 1
    frames = pd.DataFrame(dict(match_id="M", period=[1, 1, 1], timestamp=[10.0, 17.0, 30.0],
                               seq_id=[0, 0, 1], carrier_pid=["A", "A", "B"]))
    return frames, period, ts, seq


def _events(rows):
    return pd.DataFrame(rows, columns=["type", "period", "t_trk", "pid"])


def test_matching_inclusion_and_exclusions():
    frames, per, ts, seq = _match_fixture()
    ev = _events([
        ("SHOT", 1, 12.0, "A"),   # frame 0: in window, same seq, same player -> 1
        ("SHOT", 1, 21.0, "A"),   # frame 1: within 3 s but next sequence -> excluded
        ("SHOT", 1, 31.0, "C"),   # frame 2: other player -> excluded
        ("SHOT", 1, 33.5, "B"),   # frame 2: outside 3 s -> excluded
        ("PASS", 1, 30.5, "B"),   # not a SHOT
        ("SHOT", 2, 31.0, "B"),   # other period
    ])
    out = bs.label_shot_outcome(frames, ev, per, ts, seq, shot_window_boundary="le")
    assert out["y"].tolist() == [1, 0, 0]
    assert out["shot_dt"].iloc[0] == pytest.approx(2.0)


def test_matching_window_boundary_and_before_frame():
    frames, per, ts, seq = _match_fixture()
    ev = _events([("SHOT", 1, 13.0, "A"), ("SHOT", 1, 16.9, "A")])  # 3.0 s after f0; before f1
    le = bs.label_shot_outcome(frames, ev, per, ts, seq, shot_window_boundary="le")
    lt = bs.label_shot_outcome(frames, ev, per, ts, seq, shot_window_boundary="lt")
    assert le["y"].tolist() == [1, 0, 0]
    assert lt["y"].tolist() == [0, 0, 0]
    with pytest.raises(NotImplementedError):
        bs.label_shot_outcome(frames, ev, per, ts, seq)


def test_events_tracking_clock_applies_offset_and_switches():
    ev = pd.DataFrame(dict(type=["SHOT"], period=[1], ts=[10.0], pid=["A"], team=[0]))
    per = [(1, 0.0, 2700.0), (2, 3600.0, 6300.0)]
    out = bs.events_tracking_clock(ev, per, "M", sync_offsets={("M", 1): 0.4},
                                   fix_misassigned_period=True)
    assert out["t_trk"].iloc[0] == pytest.approx(10.4)
    with pytest.raises(NotImplementedError):
        bs.events_tracking_clock(ev, per, "M", fix_misassigned_period=True)
    with pytest.raises(NotImplementedError):
        bs.events_tracking_clock(ev, per, "M", sync_offsets={("M", 1): 0.0})
    with pytest.raises(KeyError):
        bs.events_tracking_clock(ev, per, "M", sync_offsets={("M", 2): 0.0},
                                 fix_misassigned_period=True)


def test_w_observed_zero_inside_A_and_switch():
    B = np.array([[40.0, 0.0], [40.0, 0.0]])
    G = np.array([[1.0, 0.0], [20.0, 0.0]])
    w = bs.w_observed(G, B, c=-0.7, s_w=0.3)
    assert w[0] == 0.0 and 0.0 < w[1] <= 1.0
    with pytest.raises(NotImplementedError):
        bs.w_observed(G, B, None, 0.3)


def test_run_b_selection_switches():
    frames = pd.DataFrame(dict(match_id="M", seq_id=0, ball_x=[40.0], ball_y=[0.0],
                               gk_x=[5.0], gk_y=[0.0], y=[0]))
    f = lambda x, y: np.full(np.shape(x), 0.05)
    with pytest.raises(NotImplementedError):
        bs.run_b_selection(frames, f, -0.7, 0.3, b_tie_rule="smallest_b")
    with pytest.raises(NotImplementedError):
        bs.run_b_selection(frames, f, None, 0.3, shot_window_boundary="le")


def test_save_roundtrip(tmp_path):
    y, ps, w = _synthetic(0.0, n=5000)
    res = bs.select_b(y, ps, w, b_tie_rule="smallest_b", event_count_rule="frames")
    p = bs.save_b_result(res, out_dir=tmp_path, tag="test")
    d = bs.load_b_result(p)
    assert d["b_main"] == res.b_main and len(d["fits"]) == 3


def test_event_count_rule_unique_shots():
    """G-63 (b): one SHOT matched to several frames counts once for the 30 rule."""
    frames, per, ts, seq = _match_fixture()
    frames = pd.concat([frames, frames.iloc[[0]].assign(timestamp=11.0)], ignore_index=True)
    ev = _events([("SHOT", 1, 12.0, "A")])
    out = bs.label_shot_outcome(frames, ev, per, ts, seq, shot_window_boundary="le")
    assert out["y"].tolist() == [1, 0, 0, 1]
    assert out["shot_keys"].tolist() == ["M|0", "", "", "M|0"]
    assert bs.count_shot_events(out, "frames") == 2
    assert bs.count_shot_events(out, "unique_shots") == 1
    with pytest.raises(NotImplementedError):
        bs.count_shot_events(out)
    y, ps, w = _synthetic(0.5, n=5000)
    keys = np.where(y == 1, "M|0", "")  # every event frame matched to the same SHOT
    res = bs.select_b(y, ps, w, event_count_rule="unique_shots", shot_keys=keys)
    assert res.n_events == 1 and not res.checkable and res.b_main == cfg.B_FALLBACK
    with pytest.raises(NotImplementedError):
        bs.select_b(y, ps, w)
    with pytest.raises(ValueError):
        bs.select_b(y, ps, w, event_count_rule="unique_shots")
