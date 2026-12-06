"""Selection of b, the extra shot propensity when the goal looks empty (plan 4-4, item b; S08).

Outcome (plan 4-4): in an IDSSE analysis frame, "the ball carrier takes a SHOT within 3 s
in the same possession sequence". A SHOT event matches a frame when
  * its time on the tracking clock (G-12 sync offset and G-12b period fix applied, in the
    rotate_events format) lies in the 3 s window after the frame,
  * the tracking frame nearest that time belongs to the frame's possession sequence, and
  * the event player id equals the frame's ball-carrier id (audit: the SHOT actor is the
    event player id matched against the tracking ball carrier).

Model (plan 4-4): P = expit(a + logit p_shot'(B)), p_shot' = p_shot + (1 - p_shot) b w,
b in {0, 0.25, 0.5}; a is fitted by maximum likelihood for every b and the binomial
log-likelihoods are compared. w uses the observed GK position with r = B, tau = 0,
|r - B| = 0, t_avail = |B - G| / v_shot and the S04 main (c, s_w). If the number of SHOT
events or of frames with w >= 0.5 is below 30, b = 0.25 and the check is "not possible".

Undecided choices are switches whose default None raises NotImplementedError:
  shot_window_boundary (NEW): 'le' -> t_frame <= t_event <= t_frame + 3 s,
                              'lt' -> t_frame <= t_event <  t_frame + 3 s.
  b_tie_rule (NEW): rule when several b share the maximum log-likelihood exactly;
                    'smallest_b' or 'fallback_if_tied' (0.25 if it is among the tied).
  event_count_rule (G-63): what "30 SHOT events" counts: 'frames' = frames with y = 1,
                    'unique_shots' = distinct SHOT events matched to any frame (D-048: (b)).
                    The likelihood itself is always per frame.
  sync_offsets / fix_misassigned_period (G-12, G-12b, G-55): same format as
                    load_frames.rotate_events.
Nothing is run on real data here; results are not written until S02-S05 are decided.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Union

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

from . import config as cfg
from .geometry import dist_to_A
from .load_frames import fix_event_periods, nearest_frame
from .models_sb import MODELS_DIR, SBComponents, predict_pshot
from .obso import return_failure_prob, t_available

SHOT_EVENT_TYPE = "SHOT"  # kloppy EventType.SHOT value, as stored by load_frames.extract_raw
SHOT_WINDOW_BOUNDARY = ("le", "lt")  # NEW
B_TIE_RULES = ("smallest_b", "fallback_if_tied")  # NEW
EVENT_COUNT_RULES = ("frames", "unique_shots")  # G-63
STATUS_SELECTED = "selected"
STATUS_UNCHECKABLE = "점검 불가"  # plan 4-4 wording

PShotModel = Union[SBComponents, Callable[[np.ndarray, np.ndarray], np.ndarray]]


# ---------------------------------------------------------------------------
# Switch helpers
# ---------------------------------------------------------------------------
def _require(value, name: str, gid: str, allowed=None):
    if value is None:
        raise NotImplementedError(f"{gid} pending: {name} is undecided (None); a user decision is required.")
    if allowed is not None and value not in allowed:
        raise ValueError(f"{name}={value!r} not in {allowed}")
    return value


# ---------------------------------------------------------------------------
# Outcome variable
# ---------------------------------------------------------------------------
def events_tracking_clock(events: pd.DataFrame, ev_periods, match_id: str, *,
                          sync_offsets: dict | None = None,
                          fix_misassigned_period: bool | None = None) -> pd.DataFrame:
    """Events with ``t_trk`` = ts + G-12 offset, after the G-12b period fix.

    sync_offsets: {(match_id, period): offset_s} as in load_frames.rotate_events.
    fix_misassigned_period: G-12b switch as in load_frames.rotate_events."""
    _require(fix_misassigned_period, "fix_misassigned_period", "G-12b")
    _require(sync_offsets, "sync_offsets", "G-12/G-55")
    ev = fix_event_periods(events, ev_periods, bool(fix_misassigned_period))
    per = ev["period"].to_numpy()
    off = np.zeros(len(ev))
    for p in np.unique(per):
        key = (match_id, int(p))
        if key not in sync_offsets:
            raise KeyError(f"sync_offsets has no entry for {key}")
        off[per == p] = float(sync_offsets[key])
    ev["sync_offset"] = off
    ev["t_trk"] = ev["ts"].to_numpy(float) + off
    return ev


def _in_window(dt, boundary: str):
    if boundary == "le":
        return (dt >= 0.0) & (dt <= cfg.B_SHOT_WINDOW_S)
    return (dt >= 0.0) & (dt < cfg.B_SHOT_WINDOW_S)


def label_shot_outcome(frames: pd.DataFrame, events_trk: pd.DataFrame, trk_period, trk_ts,
                       seq_id_full, *, shot_window_boundary: str | None = None) -> pd.DataFrame:
    """Per-frame outcome y for one match.

    frames: analysis frames of the match (load_frames columns period, timestamp, seq_id,
      carrier_pid).
    events_trk: output of events_tracking_clock (columns type, period, t_trk, pid).
    trk_period, trk_ts, seq_id_full: all tracking frames of the match and the possession
      sequence id of each (-1 = none), from the same S02 pipeline as the frames.
    Returns a copy of frames with columns y (0/1), shot_dt (s to the first matching SHOT) and
    shot_keys (';'-joined '<match_id>|<events_trk index>' of every matched SHOT; '' if none).
    """
    boundary = _require(shot_window_boundary, "shot_window_boundary", "NEW", SHOT_WINDOW_BOUNDARY)
    trk_period = np.asarray(trk_period)
    trk_ts = np.asarray(trk_ts, dtype=np.float64)
    seq_id_full = np.asarray(seq_id_full)
    if not (len(trk_period) == len(trk_ts) == len(seq_id_full)):
        raise ValueError("trk_period, trk_ts and seq_id_full must have the same length")
    out = frames.copy()
    y = np.zeros(len(out), dtype=np.int64)
    dt_first = np.full(len(out), np.nan)
    keys = np.full(len(out), "", dtype=object)
    mids = out["match_id"].astype(str).to_numpy() if "match_id" in out else np.full(len(out), "")

    sh = events_trk[events_trk["type"] == SHOT_EVENT_TYPE]
    sh = sh[sh["pid"].notna()]
    if len(sh) and len(out):
        sp = sh["period"].to_numpy()
        st = sh["t_trk"].to_numpy(float)
        k = nearest_frame(trk_period, trk_ts, sp, st)
        sseq = np.where(k >= 0, seq_id_full[np.maximum(k, 0)], -1)
        spid = sh["pid"].astype(str).to_numpy()
        sidx = np.asarray(sh.index)
        fp = out["period"].to_numpy()
        ft = out["timestamp"].to_numpy(float)
        fs = out["seq_id"].to_numpy()
        fc = out["carrier_pid"].astype(str).to_numpy()
        for i in range(len(out)):
            m = ((sp == fp[i]) & (sseq == fs[i]) & (sseq >= 0) & (spid == fc[i])
                 & _in_window(st - ft[i], boundary))
            if m.any():
                y[i] = 1
                dt_first[i] = float((st[m] - ft[i]).min())
                keys[i] = ";".join(f"{mids[i]}|{k_}" for k_ in sidx[m])
    out["y"] = y
    out["shot_dt"] = dt_first
    out["shot_keys"] = keys
    return out


def count_shot_events(labelled: pd.DataFrame, rule: str | None = None) -> int:
    """Number of SHOT 'events' for the 30-count rule (G-63): 'frames' = frames with y = 1,
    'unique_shots' = distinct SHOT events in the shot_keys column."""
    rule = _require(rule, "event_count_rule", "G-63", EVENT_COUNT_RULES)
    if rule == "frames":
        return int(np.asarray(labelled["y"]).sum())
    return len(unique_shot_keys(labelled["shot_keys"]))


def unique_shot_keys(shot_keys) -> set:
    out = set()
    for k in shot_keys:
        if isinstance(k, str) and k:
            out.update(k.split(";"))
    return out


# ---------------------------------------------------------------------------
# Inputs at B: p_shot(B) and w (observed GK, tau = 0, |r - B| = 0)
# ---------------------------------------------------------------------------
def pshot_at_ball(model: PShotModel, bx, by) -> np.ndarray:
    """p_shot evaluated directly at B (models_sb.predict_pshot, main variant)."""
    if isinstance(model, SBComponents):
        return np.asarray(predict_pshot(model, bx, by, variant="main"), dtype=np.float64)
    return np.asarray(model(np.asarray(bx, float), np.asarray(by, float)), dtype=np.float64)


def w_observed(gk_xy, ball_xy, c: float | None, s_w: float | None,
               v_shot: float = cfg.V_SHOT, radius: float = cfg.A_RADIUS) -> np.ndarray:
    """w at r = B with the observed GK: t_need = dist(g, A(B)) / 5,
    t_avail = |B - B| / v_ball + 0 + |B - G| / v_shot."""
    if c is None or s_w is None:
        raise NotImplementedError("S04 pending: c and s_w (main setting) are required")
    gk_xy = np.asarray(gk_xy, dtype=np.float64)
    ball_xy = np.asarray(ball_xy, dtype=np.float64)
    t_need = dist_to_A(gk_xy, ball_xy, radius=radius) / cfg.GK_SPEED
    # |r - B| = 0, so the ball speed in t_available does not matter.
    t_av = t_available(ball_xy, (ball_xy[..., 0], ball_xy[..., 1]), cfg.TAU_CARRIER, v_shot=v_shot)
    return return_failure_prob(t_need, t_av, c, s_w)


def pshot_prime(p_shot, w, b: float):
    return p_shot + (1.0 - p_shot) * b * w


# ---------------------------------------------------------------------------
# Intercept MLE and log-likelihood
# ---------------------------------------------------------------------------
def _loglik(y, eta) -> float:
    # sum y*eta - log(1 + e^eta), stable
    return float(np.sum(y * eta - np.logaddexp(0.0, eta)))


def fit_intercept(y, offset, xtol: float = 1e-12) -> tuple[float, float, float]:
    """MLE of a in P = expit(a + offset). Returns (a, loglik, score at a).

    The score sum(y - expit(a + offset)) is strictly decreasing in a, so the root is unique
    when 0 < sum(y) < n; otherwise the MLE does not exist and ValueError is raised."""
    y = np.asarray(y, dtype=np.float64)
    o = np.asarray(offset, dtype=np.float64)
    if not np.all(np.isfinite(o)):
        raise ValueError("offset (logit p_shot') must be finite: p_shot' must lie in (0, 1)")
    n1, n = y.sum(), y.size
    if n1 <= 0 or n1 >= n:
        raise ValueError(f"intercept MLE does not exist (events {n1:.0f} of {n})")

    def score(a):
        return n1 - expit(a + o).sum()

    lo, hi = -1.0, 1.0
    while score(lo) <= 0:
        lo *= 2.0
    while score(hi) >= 0:
        hi *= 2.0
    a = brentq(score, lo, hi, xtol=xtol, rtol=4 * np.finfo(float).eps, maxiter=500)
    return float(a), _loglik(y, a + o), float(score(a))


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------
@dataclass
class BFit:
    b: float
    a: float | None
    loglik: float | None
    score_at_a: float | None
    loglik_minus_best: float | None = None


@dataclass
class BSelectResult:
    n_frames: int
    n_events: int  # per event_count_rule (G-63)
    n_w_ge_threshold: int
    checkable: bool
    status: str
    b_main: float
    fits: list = field(default_factory=list)
    tied_b: list = field(default_factory=list)
    loglik_gap_best_second: float | None = None
    switches: dict = field(default_factory=dict)
    inputs: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)


def _apply_tie_rule(tied: list, rule: str) -> float:
    if rule == "smallest_b":
        return float(min(tied))
    if cfg.B_FALLBACK in tied:  # 'fallback_if_tied'
        return float(cfg.B_FALLBACK)
    return float(min(tied))


def select_b(y, p_shot, w, *, b_tie_rule: str | None = None,
             event_count_rule: str | None = None, shot_keys=None,
             candidates=cfg.B_CANDIDATES, switches: dict | None = None,
             inputs: dict | None = None) -> BSelectResult:
    """Fit a for every b, compare binomial log-likelihoods, apply the 30-count rule (plan 4-4).

    The SHOT count for the 30 rule follows event_count_rule (G-63); 'unique_shots' needs
    shot_keys (label_shot_outcome column). The tie switch is only consulted when the maximum
    is shared exactly."""
    count_rule = _require(event_count_rule, "event_count_rule", "G-63", EVENT_COUNT_RULES)
    y = np.asarray(y, dtype=np.float64)
    p_shot = np.asarray(p_shot, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if not (y.shape == p_shot.shape == w.shape):
        raise ValueError("y, p_shot and w must have the same shape")
    if not set(np.unique(y)).issubset({0.0, 1.0}):
        raise ValueError("y must be 0/1")
    if count_rule == "frames":
        n_ev = int(y.sum())
    else:
        if shot_keys is None or len(shot_keys) != y.size:
            raise ValueError("event_count_rule='unique_shots' needs shot_keys (one per frame)")
        n_ev = len(unique_shot_keys(shot_keys))
    n_w = int(np.sum(w >= cfg.B_W_THRESHOLD))  # "w >= 0.5" (plan 4-4)
    checkable = (n_ev >= cfg.B_MIN_COUNT) and (n_w >= cfg.B_MIN_COUNT)
    notes = []

    fits = []
    for b in candidates:
        try:
            a, ll, sc = fit_intercept(y, logit(pshot_prime(p_shot, w, float(b))))
        except ValueError as e:
            if checkable:
                raise
            notes.append(f"b={b}: {e}")
            a = ll = sc = None
        fits.append(BFit(b=float(b), a=a, loglik=ll, score_at_a=sc))

    lls = [f.loglik for f in fits if f.loglik is not None]
    tied, gap = [], None
    if lls:
        best = max(lls)
        for f in fits:
            if f.loglik is not None:
                f.loglik_minus_best = f.loglik - best
        tied = [f.b for f in fits if f.loglik is not None and f.loglik == best]
        rest = sorted((v for v in lls if v != best), reverse=True)
        gap = float(best - rest[0]) if rest else 0.0

    if not checkable:
        b_main, status = float(cfg.B_FALLBACK), STATUS_UNCHECKABLE
    elif len(tied) > 1:
        rule = _require(b_tie_rule, "b_tie_rule", "NEW", B_TIE_RULES)
        b_main, status = _apply_tie_rule(tied, rule), STATUS_SELECTED
        notes.append(f"exact log-likelihood tie among b={tied}; rule {rule!r}")
    else:
        b_main, status = float(tied[0]), STATUS_SELECTED

    sw = dict(switches or {})
    sw["b_tie_rule"] = b_tie_rule
    sw["event_count_rule"] = event_count_rule
    return BSelectResult(
        n_frames=int(y.size), n_events=n_ev, n_w_ge_threshold=n_w, checkable=checkable,
        status=status, b_main=b_main, fits=fits, tied_b=tied, loglik_gap_best_second=gap,
        switches=sw, inputs=dict(inputs or {}), notes=notes,
    )


def run_b_selection(labelled_frames: pd.DataFrame, pshot_model: PShotModel, c: float | None,
                    s_w: float | None, *, b_tie_rule: str | None = None,
                    shot_window_boundary: str | None = None,
                    event_count_rule: str | None = None) -> BSelectResult:
    """End-to-end on labelled frames (output of label_shot_outcome, all matches concatenated).

    Uses the rotated observed positions ball_x, ball_y, gk_x, gk_y of the frames table."""
    _require(shot_window_boundary, "shot_window_boundary", "NEW", SHOT_WINDOW_BOUNDARY)
    if c is None or s_w is None:
        raise NotImplementedError("S04 pending: c and s_w (main setting) are required")
    f = labelled_frames
    bxy = np.column_stack([f["ball_x"].to_numpy(float), f["ball_y"].to_numpy(float)])
    gxy = np.column_stack([f["gk_x"].to_numpy(float), f["gk_y"].to_numpy(float)])
    w = w_observed(gxy, bxy, c, s_w)
    ps = pshot_at_ball(pshot_model, bxy[:, 0], bxy[:, 1])
    return select_b(
        f["y"].to_numpy(), ps, w, b_tie_rule=b_tie_rule, event_count_rule=event_count_rule,
        shot_keys=f["shot_keys"].to_numpy() if "shot_keys" in f else None,
        switches={"shot_window_boundary": shot_window_boundary},
        inputs={"c": float(c), "s_w": float(s_w), "v_shot": cfg.V_SHOT, "tau": cfg.TAU_CARRIER,
                "n_matches": int(f["match_id"].nunique()) if "match_id" in f else None,
                "n_sequences": int(f[["match_id", "seq_id"]].drop_duplicates().shape[0])
                if {"match_id", "seq_id"} <= set(f.columns) else None},
    )


def save_b_result(res: BSelectResult, out_dir: Path = MODELS_DIR, tag: str = "main") -> Path:
    """Write b_select_<tag>.json next to the other model files (read by the GPU code)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"b_select_{tag}.json"
    with open(path, "w") as fh:
        json.dump(asdict(res), fh, indent=1, ensure_ascii=False, default=float)
    return path


def load_b_result(path: Path) -> dict:
    return json.loads(Path(path).read_text())
