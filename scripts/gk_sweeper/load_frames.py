"""Load IDSSE tracking/events and build the analysis-frame table (plan section 3: 3-2, 3-3, 3-4).

Pipeline per match (plan 3-3 filter order is preserved):
    raw extraction (kloppy, cached) -> pitch metres (3-2-1) -> goalkeepers (3-2-2)
    -> missing-player filter (3-2-2) -> direction rotation (3-2-3)
    -> Savitzky-Golay velocities on 25 fps alive runs (3-2-4)
    -> possession sequences (3-3-2) -> ball carrier (3-3-3) -> |B| >= 30 m (3-3-4)
    -> first passing frame per 1 s window (3-3) -> context variables (3-4).

Choices that the plan does not pin down are switches in ``FrameOptions``. Every switch
defaults to None, and using a None switch raises NotImplementedError: nothing here
decides for the user. Switch ids refer to docs/gk-sweeper/orchestration/questions/R*.md.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import glob
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from gk_sweeper import config as C

CODE_VERSION = 3
CACHE_DIR = C.REPO_ROOT / "data" / "cache" / "gk_sweeper"
RAW_CACHE_DIR = CACHE_DIR / "raw"
FRAMES_OUT_DIR = C.DERIVED_DIR / "frames"
PLAYERS_OUT_DIR = C.DERIVED_DIR / "players"
# G-06 discussion material (R1 follow-up question 1 (a)): attackers within +-0.5 m of the line
OFFSIDE_BORDERLINE_M = 0.5
DISMISSAL_CARDS = ("RED", "SECOND_YELLOW")  # G-01 (red_card_adjusted)


# ---------------------------------------------------------------------------
# Options (all pending decisions are explicit switches; None = undecided)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FrameOptions:
    # G-01: 'literal' = 11 per team; 'red_card_adjusted' = expected count -1 after RED/SECOND_YELLOW.
    player_count_rule: str | None = None
    # G-02: Savitzky-Golay polyorder (window 7, deriv 1, mode 'interp' are fixed by plan/brief).
    sg_polyorder: int | None = None
    # G-02: 12 m/s cap applied to the speed ('magnitude', vector rescaled) or per component.
    speed_clip: str | None = None
    # G-03: short (< 5 frame) run at the start of an alive run with no previous sequence.
    flicker_no_prev: str | None = None
    # G-04: 1 s windows [k, k+1) on the kloppy period-relative timestamp.
    window_anchor: str | None = None
    # G-05: carrier = nearest attacker ('attacking') or nearest of all 22 ('all22').
    carrier_pool: str | None = None
    # G-06: near-line attackers: 4-2 offside line incl. observed GK, carrier excluded
    #       ('plan42_excl_carrier') or onside = x >= L, carrier included ('L_incl_carrier').
    near_line_def: str | None = None
    # G-12b: move period-2 events with negative timestamps back to period 1.
    fix_misassigned_period: bool | None = None
    # G-03 / G-53: chained short runs with no previous sequence (merge_next only matters):
    #   'cumulative' = consecutive short runs whose merged length reaches 5 frames form a sequence;
    #   'per_run' = each run judged by its own length; all < 5 runs wait for the next >= 5 run.
    flicker_chain_rule: str | None = None
    # G-54: "2 s after sequence start": 'ge' (t - t0 >= 2 s) or 'gt' (t - t0 > 2 s); 1e-9 s tolerance.
    seq_wait_boundary: str | None = None
    # G-52: ball outside the pitch (X not in [0, 105] or |Y| > 34) at the |B| step:
    #   'drop' = exclude the frame; 'clip' = clip ball coordinates to the pitch before |B|, 3-4.
    ball_out_of_pitch: str | None = None
    # G-50: frames failing the missing-player filter break possession sequences (True)
    #        or sequences are built on alive frames only (False).
    seq_break_on_missing: bool | None = None
    # G-51: attacking/defending team of a frame = its possession sequence's team ('sequence')
    #        or the frame's raw ball_owning_team ('frame'); differs only on merged flicker frames.
    attacking_team_source: str | None = None


_ALLOWED = {
    "player_count_rule": ("literal", "red_card_adjusted"),
    "sg_polyorder": (1, 2),
    "speed_clip": ("magnitude", "component"),
    "flicker_no_prev": ("merge_next", "drop"),
    "window_anchor": ("timestamp",),
    "carrier_pool": ("attacking", "all22"),
    "near_line_def": ("plan42_excl_carrier", "L_incl_carrier"),
    "fix_misassigned_period": (True, False),
    "seq_break_on_missing": (True, False),
    "attacking_team_source": ("sequence", "frame"),
    "flicker_chain_rule": ("cumulative", "per_run"),
    "seq_wait_boundary": ("ge", "gt"),
    "ball_out_of_pitch": ("drop", "clip"),
}
_PENDING_ID = {
    "player_count_rule": "G-01", "sg_polyorder": "G-02", "speed_clip": "G-02",
    "flicker_no_prev": "G-03", "window_anchor": "G-04", "carrier_pool": "G-05",
    "near_line_def": "G-06", "fix_misassigned_period": "G-12b", "seq_break_on_missing": "G-50",
    "attacking_team_source": "G-51", "ball_out_of_pitch": "G-52", "flicker_chain_rule": "G-53",
    "seq_wait_boundary": "G-54",
}


def require(opts: FrameOptions, name: str):
    """Return a decided switch value; raise NotImplementedError while it is undecided."""
    val = getattr(opts, name)
    if val is None:
        raise NotImplementedError(
            f"{_PENDING_ID[name]} pending: FrameOptions.{name} is undecided (user decision needed).")
    if val not in _ALLOWED[name] or (isinstance(val, bool) != isinstance(_ALLOWED[name][0], bool)):
        raise ValueError(f"FrameOptions.{name}={val!r} not in {_ALLOWED[name]}")
    return val


# ---------------------------------------------------------------------------
# 3-2-1. Coordinates
# ---------------------------------------------------------------------------
def to_pitch_xy(x, y):
    """kloppy normalised -> metres: X = x*105, Y = (y - 0.5)*68 (plan 3-2-1)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return x * C.PITCH_LENGTH, (y - 0.5) * C.PITCH_WIDTH


# ---------------------------------------------------------------------------
# Raw extraction (kloppy) with cache
# ---------------------------------------------------------------------------
def _raw_files(mid: str, raw_dir: Path):
    d = Path(raw_dir) / mid
    def one(pat):
        hits = glob.glob(str(d / pat))
        if len(hits) != 1:
            raise FileNotFoundError(f"{mid}: expected one {pat} in {d}, found {hits}")
        return hits[0]
    return one("*matchinformation*"), one("*positions*"), one("*events*")


def _td_seconds(v):
    return v.total_seconds() if hasattr(v, "total_seconds") else float(v)


def extract_raw(mid: str, raw_dir: Path = C.RAW_IDSSE_DIR, cache_dir: Path = RAW_CACHE_DIR) -> None:
    """Load one match with kloppy (sportec, only_alive=False) and cache compact arrays."""
    from kloppy import sportec

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    trk_f, meta_f = cache_dir / f"{mid}_trk.npz", cache_dir / f"{mid}_meta.json"
    if trk_f.exists() and meta_f.exists():
        return
    meta_xml, pos_xml, ev_xml = _raw_files(mid, raw_dir)
    ds = sportec.load_tracking(meta_data=meta_xml, raw_data=pos_xml, only_alive=False)
    teams = ds.metadata.teams
    tid = {t.team_id: k for k, t in enumerate(teams)}
    players = [p for t in teams for p in t.players]
    pidx = {p.player_id: i for i, p in enumerate(players)}
    n, P = len(ds.frames), len(players)
    xy = np.full((n, P, 2), np.nan, dtype=np.float32)
    ball = np.full((n, 3), np.nan, dtype=np.float32)
    period = np.zeros(n, np.int8)
    ts = np.zeros(n, np.float64)
    alive = np.zeros(n, bool)
    own = np.full(n, -1, np.int8)
    fid = np.zeros(n, np.int64)
    for i, f in enumerate(ds.frames):
        period[i] = f.period.id
        ts[i] = f.timestamp.total_seconds()
        fid[i] = f.frame_id
        alive[i] = f.ball_state is not None and f.ball_state.value == "alive"
        if f.ball_owning_team is not None:
            own[i] = tid[f.ball_owning_team.team_id]
        b = f.ball_coordinates
        if b is not None:
            ball[i] = (b.x, b.y, np.nan if b.z is None else b.z)
        for p, pd_ in f.players_data.items():
            if pd_.coordinates is not None:
                xy[i, pidx[p.player_id]] = (pd_.coordinates.x, pd_.coordinates.y)
    meta = dict(
        mid=mid,
        teams=[dict(team_id=t.team_id, name=t.name, ground=str(t.ground)) for t in teams],
        players=[dict(pid=p.player_id, name=p.name, team=tid[p.team.team_id],
                      position=str(p.starting_position), starting=bool(p.starting),
                      jersey=p.jersey_no) for p in players],
        trk_periods=[(p.id, _td_seconds(p.start_timestamp), _td_seconds(p.end_timestamp))
                     for p in ds.metadata.periods],
        trk_orientation=str(ds.metadata.orientation),
        frame_rate=float(ds.metadata.frame_rate),
    )
    np.savez_compressed(trk_f, xy=xy, ball=ball, period=period, ts=ts, alive=alive, own=own, fid=fid)
    del ds, xy
    gc.collect()

    ev = sportec.load_event(event_data=ev_xml, meta_data=meta_xml)
    evs = []
    for e in ev.events:
        et = e.event_type.value if hasattr(e.event_type, "value") else str(e.event_type)
        rc = getattr(e, "receiver_coordinates", None)
        ct = getattr(e, "card_type", None)
        res = getattr(e, "result", None)
        evs.append(dict(
            type=str(et), name=e.event_name, period=int(e.period.id), ts=e.timestamp.total_seconds(),
            team=tid[e.team.team_id] if e.team else -1,
            pid=e.player.player_id if e.player else None,
            x=e.coordinates.x if e.coordinates else None, y=e.coordinates.y if e.coordinates else None,
            end_x=rc.x if rc else None, end_y=rc.y if rc else None,
            card=(ct.value if hasattr(ct, "value") else str(ct)) if ct else None,
            result=(res.value if hasattr(res, "value") else str(res)) if res else None,
        ))
    ev_periods = [(p.id, p.start_timestamp.isoformat() if hasattr(p.start_timestamp, "isoformat")
                   else _td_seconds(p.start_timestamp),
                   p.end_timestamp.isoformat() if hasattr(p.end_timestamp, "isoformat")
                   else _td_seconds(p.end_timestamp)) for p in ev.metadata.periods]
    meta.update(events=evs, ev_periods=ev_periods, ev_orientation=str(ev.metadata.orientation))
    meta_f.write_text(json.dumps(meta, ensure_ascii=False))
    del ev
    gc.collect()


@dataclass
class MatchData:
    """Tracking in pitch metres (unrotated, per-half raw frame) plus metadata."""
    mid: str
    X: np.ndarray            # (n, P)
    Y: np.ndarray            # (n, P)
    BX: np.ndarray           # (n,)
    BY: np.ndarray           # (n,)
    period: np.ndarray       # (n,)
    ts: np.ndarray           # (n,) seconds from period start
    frame_id: np.ndarray     # (n,)
    alive: np.ndarray        # (n,) bool
    own: np.ndarray          # (n,) 0/1, -1 = none
    team_of: np.ndarray      # (P,)
    pids: np.ndarray         # (P,) str
    positions: list
    starting: np.ndarray     # (P,) bool
    events: pd.DataFrame = field(default_factory=pd.DataFrame)
    ev_periods: list = field(default_factory=list)
    fps: float = float(C.IDSSE_FPS)


def load_match(mid: str, raw_dir: Path = C.RAW_IDSSE_DIR, cache_dir: Path = RAW_CACHE_DIR) -> MatchData:
    extract_raw(mid, raw_dir, cache_dir)
    z = np.load(Path(cache_dir) / f"{mid}_trk.npz")
    meta = json.loads((Path(cache_dir) / f"{mid}_meta.json").read_text())
    X, Y = to_pitch_xy(z["xy"][..., 0], z["xy"][..., 1])
    BX, BY = to_pitch_xy(z["ball"][:, 0], z["ball"][:, 1])
    ev = pd.DataFrame(meta["events"])
    for a, b in (("x", "y"), ("end_x", "end_y")):
        ev[a + "_m"], ev[b + "_m"] = to_pitch_xy(ev[a].astype(float), ev[b].astype(float))
    pl = meta["players"]
    return MatchData(
        mid=mid, X=X, Y=Y, BX=BX, BY=BY, period=z["period"].astype(np.int64), ts=z["ts"],
        frame_id=z["fid"], alive=z["alive"], own=z["own"].astype(np.int64),
        team_of=np.array([p["team"] for p in pl]), pids=np.array([p["pid"] for p in pl]),
        positions=[p["position"] for p in pl], starting=np.array([p["starting"] for p in pl]),
        events=ev, ev_periods=meta["ev_periods"], fps=meta.get("frame_rate", C.IDSSE_FPS),
    )


# ---------------------------------------------------------------------------
# 3-2-2. Goalkeepers and the missing-player filter
# ---------------------------------------------------------------------------
def identify_goalkeepers(team_of, positions, starting) -> dict:
    """Starting player whose metadata starting_position is Goalkeeper, one per team (plan 3-2-2)."""
    team_of = np.asarray(team_of)
    out = {}
    for t in (0, 1):
        idx = [i for i in range(len(team_of)) if team_of[i] == t and bool(starting[i])
               and str(positions[i]) == C.GK_POSITION_NAME]
        if len(idx) != 1:
            raise ValueError(f"team {t}: expected exactly one starting Goalkeeper, found {idx}")
        out[t] = idx[0]
    return out


def fix_event_periods(events: pd.DataFrame, ev_periods, fix: bool) -> pd.DataFrame:
    """G-12b: period-2 events with negative timestamps -> period 1, ts + (P2 start - P1 start)."""
    ev = events.copy()
    mis = (ev["period"] == 2) & (ev["ts"] < 0)
    ev["period_misassigned"] = mis
    if not fix or not mis.any():
        return ev
    st = {int(p): s for p, s, _ in ev_periods}
    en = {int(p): e for p, _, e in ev_periods}
    def secs(a, b):
        if isinstance(a, str):
            return (pd.Timestamp(b) - pd.Timestamp(a)).total_seconds()
        return float(b) - float(a)
    gap = secs(st[1], st[2])
    h1_len = secs(st[1], en[1])
    new_ts = ev.loc[mis, "ts"] + gap
    if ((new_ts < 0) | (new_ts > h1_len)).any():
        raise ValueError("G-12b shift puts an event outside the first half")
    ev.loc[mis, "ts"] = new_ts
    ev.loc[mis, "period"] = 1
    return ev


def dismissals(events: pd.DataFrame) -> list:
    """(team, period, ts) of RED / SECOND_YELLOW cards."""
    if events.empty or "card" not in events:
        return []
    m = events["card"].isin(DISMISSAL_CARDS)
    return [(int(r.team), int(r.period), float(r.ts)) for r in events[m].itertuples()]


def expected_counts(period, ts, cards, rule: str) -> dict:
    """Expected players per team per frame. literal: 11; red_card_adjusted: -1 per dismissal from its time."""
    period = np.asarray(period)
    ts = np.asarray(ts)
    exp = {t: np.full(len(period), C.PLAYERS_PER_TEAM, dtype=np.int64) for t in (0, 1)}
    if rule == "literal":
        return exp
    if rule != "red_card_adjusted":
        raise ValueError(rule)
    for team, p, t0 in cards:
        after = (period > p) | ((period == p) & (ts >= t0))
        exp[team][after] -= 1
    return exp


def missing_filter(X, team_of, gk: dict, exp: dict):
    """3-2-2: both starting GKs present and per-team present count == expected. Returns masks."""
    present = ~np.isnan(X)
    gk_ok = present[:, gk[0]] & present[:, gk[1]]
    cnt_ok = np.ones(len(X), bool)
    for t in (0, 1):
        cnt_ok &= present[:, np.asarray(team_of) == t].sum(1) == exp[t]
    return gk_ok, cnt_ok


# ---------------------------------------------------------------------------
# 3-2-3. Direction rotation
# ---------------------------------------------------------------------------
def gk_flip_table(X, period, alive, gk: dict) -> tuple[dict, dict]:
    """flip[(team, period)] = median GK X in that half > 52.5 (plan 3-2-3).

    The plan does not say whether the median uses all frames or alive frames; both are
    computed and must agree, otherwise a ValueError stops the run (question needed)."""
    flip, med = {}, {}
    for t in (0, 1):
        for p in np.unique(period):
            m_all = period == p
            a = np.nanmedian(X[m_all, gk[t]])
            b = np.nanmedian(X[m_all & alive, gk[t]]) if (m_all & alive).any() else a
            if (a > C.PITCH_HALF_X) != (b > C.PITCH_HALF_X):
                raise ValueError(f"GK median side differs all-frames vs alive (team {t}, period {p})")
            flip[(t, int(p))] = bool(a > C.PITCH_HALF_X)
            med[(t, int(p))] = (float(a), float(b))
    return flip, med


def frame_flip(def_team, period, flip: dict) -> np.ndarray:
    """Per-frame flag: rotate if the defending team's GK defends the +x goal in this half."""
    def_team = np.asarray(def_team)
    period = np.asarray(period)
    out = np.zeros(len(def_team), bool)
    for (t, p), f in flip.items():
        if f:
            out |= (def_team == t) & (period == p)
    return out


def rotate_xy(x, y, flag):
    """(X, Y) -> (105 - X, -Y) where flag is True. Broadcasts flag over trailing player axis."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    f = np.asarray(flag, bool)
    if x.ndim > f.ndim:
        f = f.reshape(f.shape + (1,) * (x.ndim - f.ndim))
    return np.where(f, C.PITCH_LENGTH - x, x), np.where(f, -y, y)


def rotate_vel(vx, vy, flag):
    f = np.asarray(flag, bool)
    if np.ndim(vx) > f.ndim:
        f = f.reshape(f.shape + (1,) * (np.ndim(vx) - f.ndim))
    return np.where(f, -vx, vx), np.where(f, -vy, vy)


NEAREST_FRAME_TIES = (None, "earlier")  # G-67
NEAREST_FRAME_TIE_TOL_S = 1e-6  # |dt_left - dt_right| below this is an exact midpoint (G-67)


def nearest_frame(trk_period, trk_ts, period, ts, tie: str | None = None) -> np.ndarray:
    """Index of the tracking frame nearest in time within the same period (-1 if none).

    tie (G-67): None = legacy rule (strict '<': an exact midpoint goes to the later frame, but
    floating-point error decides near-midpoints); 'earlier' = a midpoint within
    NEAREST_FRAME_TIE_TOL_S goes to the previous frame (D-048, plan 5-2)."""
    if tie not in NEAREST_FRAME_TIES:
        raise ValueError(f"nearest_frame tie={tie!r} not in {NEAREST_FRAME_TIES}")
    trk_period = np.asarray(trk_period)
    trk_ts = np.asarray(trk_ts, dtype=np.float64)
    period = np.asarray(period)
    ts = np.asarray(ts, dtype=np.float64)
    out = np.full(len(ts), -1, dtype=np.int64)
    for p in np.unique(period):
        fr = np.where(trk_period == p)[0]
        if len(fr) == 0:
            continue
        tp = trk_ts[fr]
        m = np.where(period == p)[0]
        if len(tp) == 1:
            out[m] = fr[0]
            continue
        j = np.clip(np.searchsorted(tp, ts[m]), 1, len(tp) - 1)
        dl, dr = ts[m] - tp[j - 1], tp[j] - ts[m]
        left = dl < dr if tie is None else dl <= dr + NEAREST_FRAME_TIE_TOL_S
        out[m] = fr[np.where(left, j - 1, j)]
    return out


EVENT_MISSING_OWNER = ("drop", "opponent_of_event_team")  # G-55


def rotate_events(events: pd.DataFrame, md: MatchData, flip: dict, *,
                  missing_owner: str | None = None, sync_offsets: dict | None = None,
                  fix_misassigned_period: bool | None = None,
                  frame_tie: str | None = None) -> pd.DataFrame:
    """Rotate event coordinates with the rotation of the team NOT owning the ball in the
    nearest tracking frame (plan 3-2-3). Not used by the S02 pipeline (needed from S05/S08).

    G-55 switches (None -> NotImplementedError):
      fix_misassigned_period: apply the G-12b period fix before matching (bool).
      sync_offsets: {(match_id, period): offset_s}; the event at ts is matched to the tracking
        frame nearest ts + offset_s (G-12 sync, same sign as the 5-2 search). Every
        (match, period) present in the events must have an entry.
      missing_owner: matched frame has no ball_owning_team -> 'drop' (NaN coordinates) or
        'opponent_of_event_team' (defending team = 1 - event team; NaN if no event team).
      frame_tie (G-67): 'earlier' = an event at the exact midpoint of two frames is matched to
        the previous frame (D-048; decided.EVENTS['frame_tie'])."""
    if fix_misassigned_period is None:
        raise NotImplementedError("G-12b pending: rotate_events(fix_misassigned_period=...)")
    if sync_offsets is None:
        raise NotImplementedError("G-55 pending: rotate_events(sync_offsets=...) (G-12 offset table)")
    if missing_owner is None:
        raise NotImplementedError("G-55 pending: rotate_events(missing_owner=...)")
    if missing_owner not in EVENT_MISSING_OWNER:
        raise ValueError(missing_owner)
    if frame_tie is None:
        raise NotImplementedError("G-67 pending: rotate_events(frame_tie=...)")
    if frame_tie != "earlier":
        raise ValueError(f"rotate_events frame_tie={frame_tie!r} (allowed: 'earlier')")
    ev = fix_event_periods(events, md.ev_periods, bool(fix_misassigned_period))
    per = ev["period"].to_numpy()
    off = np.zeros(len(ev))
    for p in np.unique(per):
        key = (md.mid, int(p))
        if key not in sync_offsets:
            raise KeyError(f"sync_offsets has no entry for {key}")
        off[per == p] = float(sync_offsets[key])
    ev["sync_offset"] = off
    k = nearest_frame(md.period, md.ts, per, ev["ts"].to_numpy() + off, tie=frame_tie)
    own = np.where(k >= 0, md.own[np.maximum(k, 0)], -1)
    def_team = np.where(own >= 0, 1 - own, -1)
    ev["owner_missing"] = own < 0
    if missing_owner == "opponent_of_event_team":
        et = ev["team"].to_numpy() if "team" in ev else np.full(len(ev), -1)
        def_team = np.where((own < 0) & (et >= 0), 1 - et, def_team)
    f = frame_flip(def_team, ev["period"].to_numpy(), flip)
    ev["trk_index"] = k
    ev["def_team"] = def_team
    for a, b in (("x_m", "y_m"), ("end_x_m", "end_y_m")):
        rx, ry = rotate_xy(ev[a].to_numpy(float), ev[b].to_numpy(float), f)
        bad = def_team < 0
        rx[bad] = np.nan
        ry[bad] = np.nan
        ev[a.replace("_m", "_rot")], ev[b.replace("_m", "_rot")] = rx, ry
    return ev


# ---------------------------------------------------------------------------
# 3-2-4. Velocity
# ---------------------------------------------------------------------------
def contiguous_runs(mask, period, frame_id) -> list:
    """(start, end_excl) runs of True with the same period and consecutive frame ids."""
    mask = np.asarray(mask, bool)
    n = len(mask)
    if n == 0:
        return []
    brk = np.ones(n, bool)
    brk[1:] = (np.asarray(period)[1:] != np.asarray(period)[:-1]) | (np.diff(frame_id) != 1)
    starts = np.where(mask & (brk | np.r_[True, ~mask[:-1]]))[0]
    runs = []
    for s in starts:
        e = s + 1
        while e < n and mask[e] and not brk[e]:
            e += 1
        runs.append((int(s), int(e)))
    return runs


def sg_velocity(X, Y, runs, polyorder: int, clip: str, fps: float = C.IDSSE_FPS):
    """SG derivative (window 7, deriv 1, mode 'interp') per run and per player contiguous
    non-NaN segment; segments < 7 frames stay NaN. Speed capped at 12 m/s."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64).T).T
    Y = np.atleast_2d(np.asarray(Y, dtype=np.float64).T).T
    VX = np.full_like(X, np.nan)
    VY = np.full_like(Y, np.nan)
    stats = dict(segments=0, short_segments=0, short_segment_frames=0, capped=0)
    for s, e in runs:
        for j in range(X.shape[1]):
            ok = ~np.isnan(X[s:e, j])
            if not ok.any():
                continue
            idx = np.where(ok)[0]
            for seg in np.split(idx, np.where(np.diff(idx) != 1)[0] + 1):
                if len(seg) < C.MIN_SEGMENT_FRAMES:
                    stats["short_segments"] += 1
                    stats["short_segment_frames"] += len(seg)
                    continue
                stats["segments"] += 1
                g = s + seg
                kw = dict(window_length=C.SG_WINDOW, polyorder=polyorder, deriv=C.SG_DERIV,
                          delta=1.0 / fps, mode="interp")
                VX[g, j] = savgol_filter(X[g, j], **kw)
                VY[g, j] = savgol_filter(Y[g, j], **kw)
    VX, VY, stats["capped"] = cap_speed(VX, VY, clip)
    return VX, VY, stats


def cap_speed(vx, vy, clip: str):
    sp = np.hypot(vx, vy)
    over = np.nan_to_num(sp, nan=0.0) > C.SPEED_CAP
    if clip == "magnitude":
        sc = np.where(over, C.SPEED_CAP / np.where(over, sp, 1.0), 1.0)
        return vx * sc, vy * sc, int(over.sum())
    if clip == "component":
        return np.clip(vx, -C.SPEED_CAP, C.SPEED_CAP), np.clip(vy, -C.SPEED_CAP, C.SPEED_CAP), int(over.sum())
    raise ValueError(clip)


# ---------------------------------------------------------------------------
# 3-3-2. Possession sequences
# ---------------------------------------------------------------------------
def possession_sequences(own, runs, flicker_no_prev: str, chain_rule: str = "cumulative",
                         start_id: int = 0):
    """Split runs into possession sequences (plan 3-3-2).

    Within each run (dead ball / run boundary always ends a sequence), maximal constant-owner
    blocks shorter than 5 frames are flicker and are merged into the previous sequence. With
    no previous sequence (G-03): 'merge_next' prepends them to a following block, 'drop' leaves
    them unassigned. G-53 chain_rule (merge_next only): 'cumulative' judges the merged block
    (pending + current) against 5 frames; 'per_run' judges each block by its own length, so
    pending short blocks wait for the first block that alone has >= 5 frames.
    A sequence whose owning team is missing (< 0) raises ValueError (no rule in the plan).
    Returns seq_id (-1 unassigned), seq_team (-1), seq_start index arrays, next id."""
    if flicker_no_prev not in ("merge_next", "drop"):
        raise ValueError(flicker_no_prev)
    if chain_rule not in ("cumulative", "per_run"):
        raise ValueError(chain_rule)
    own = np.asarray(own)
    n = len(own)
    seq_id = np.full(n, -1, np.int64)
    seq_team = np.full(n, -1, np.int64)
    seq_start = np.full(n, -1, np.int64)
    sid = start_id
    for s, e in runs:
        o = own[s:e]
        cut = np.r_[0, np.where(o[1:] != o[:-1])[0] + 1, e - s]
        cur = None          # (id, team, start_index)
        pending = None      # start index of frames waiting for a next block
        for a, b in zip(cut[:-1], cut[1:]):
            team, a0, b0 = int(o[a]), s + int(a), s + int(b)
            if cur is not None and (team == cur[1] or (b - a) < C.FLICKER_MAX_FRAMES):
                seq_id[a0:b0], seq_team[a0:b0], seq_start[a0:b0] = cur[0], cur[1], cur[2]
                continue
            if cur is None:
                blk_start = a0 if pending is None else pending
                judged = (b0 - blk_start) if chain_rule == "cumulative" else (b0 - a0)
                if judged < C.FLICKER_MAX_FRAMES:
                    if flicker_no_prev == "merge_next":
                        pending = blk_start
                    continue
                if flicker_no_prev == "drop":
                    blk_start = a0
                pending = None
            else:
                blk_start = a0
            if team < 0:  # a sequence with no owning team would be formed here
                raise ValueError(f"possession sequence with missing owner would start at index {blk_start}")
            cur = (sid, team, blk_start)
            sid += 1
            a0 = blk_start
            seq_id[a0:b0], seq_team[a0:b0], seq_start[a0:b0] = cur
    return seq_id, seq_team, seq_start, sid


def sequence_wait_ok(elapsed, rule: str) -> np.ndarray:
    """G-54: frame counts if elapsed time since sequence start is >= 2 s ('ge') or > 2 s ('gt')."""
    elapsed = np.asarray(elapsed, dtype=np.float64)
    if rule == "ge":
        return elapsed >= C.SEQUENCE_WARMUP_S - 1e-9
    if rule == "gt":
        return elapsed > C.SEQUENCE_WARMUP_S + 1e-9
    raise ValueError(rule)


def ball_in_pitch(bx, by) -> np.ndarray:
    """Rotated ball inside the 105 x 68 pitch (boundary counts as inside). NaN -> False."""
    bx, by = np.asarray(bx, dtype=np.float64), np.asarray(by, dtype=np.float64)
    return (bx >= 0) & (bx <= C.PITCH_LENGTH) & (np.abs(by) <= C.PITCH_WIDTH / 2)


def clip_to_pitch(bx, by):
    return (np.clip(bx, 0.0, C.PITCH_LENGTH),
            np.clip(by, -C.PITCH_WIDTH / 2, C.PITCH_WIDTH / 2))


def window_index(ts, fps: float = C.IDSSE_FPS) -> np.ndarray:
    """G-04 'timestamp': window k = [k, k+1) s on the period-relative timestamp (frame-exact)."""
    nfr = np.rint(np.asarray(ts) * fps).astype(np.int64)
    return nfr // int(round(fps * C.SAMPLE_WINDOW_S))


def first_per_window(mask, period, k) -> np.ndarray:
    """Keep the first True frame (in array order) of each (period, window)."""
    idx = np.where(mask)[0]
    keep = np.zeros(len(mask), bool)
    if len(idx) == 0:
        return keep
    key = np.asarray(period)[idx].astype(np.int64) * 10**9 + np.asarray(k)[idx]
    _, first = np.unique(key, return_index=True)
    keep[idx[first]] = True
    return keep


# ---------------------------------------------------------------------------
# 3-4. Context variables
# ---------------------------------------------------------------------------
def offside_line_42(def_x, ball_x) -> float:
    """Plan 4-2 offside line: min(second smallest defending x (incl. GK), ball x, 52.5)."""
    dx = np.sort(np.asarray(def_x, dtype=np.float64))
    return float(min(dx[1], ball_x, C.PITCH_HALF_X))


def near_line_attackers(att_x, carrier_pos, def_x_all, def_x_field, ball_x, rule: str) -> int:
    """Number of onside attackers with x <= L + 5 m (plan 3-4, G-06 switch).

    att_x: attacking players' x; carrier_pos: index into att_x of the carrier (or -1);
    def_x_all: defending x incl. observed GK; def_x_field: defending field players' x."""
    att_x = np.asarray(att_x, dtype=np.float64)
    L = float(np.min(def_x_field))
    band = att_x <= L + C.NEAR_LINE_MARGIN
    if rule == "plan42_excl_carrier":
        line = offside_line_42(def_x_all, ball_x)
        onside = att_x >= line - C.OFFSIDE_TOLERANCE
        keep = np.ones(len(att_x), bool)
        if carrier_pos >= 0:
            keep[carrier_pos] = False
        return int((onside & band & keep).sum())
    if rule == "L_incl_carrier":
        return int(((att_x >= L) & band).sum())
    raise ValueError(rule)


def near_line_variants(att_x, carrier_pos, def_x_all, def_x_field, ball_x) -> dict:
    """All G-06 variants as columns (discussion material; no variant is chosen here).

    line42 = plan 4-2 offside line with the observed GK; onside42 = x >= line42 - 0.2;
    band = x <= L + 5. Carrier = att_x[carrier_pos] (-1: none).
      n_near42_excl  (a) onside42 & band, carrier excluded (= 'plan42_excl_carrier')
      n_near42_incl  (b) onside42 & band, carrier counted under the same condition
      carrier_near42 (c) the carrier itself meets onside42 & band  ((b) = (a) + (c))
      carrier_in_band    the carrier meets band only (carrier exempt from offside, D-034 reading)
      n_offside_border      (d) non-carrier attackers with |x - line42| <= 0.5 m
      n_offside_border_thr  (d') non-carrier attackers with |x - (line42 - 0.2)| <= 0.5 m
      n_nearL_incl   (e) x >= L & band, carrier included (= 'L_incl_carrier')
      n_nearL_excl       x >= L & band, carrier excluded"""
    att_x = np.asarray(att_x, dtype=np.float64)
    L = float(np.min(def_x_field))
    line = offside_line_42(def_x_all, ball_x)
    band = att_x <= L + C.NEAR_LINE_MARGIN
    on42 = att_x >= line - C.OFFSIDE_TOLERANCE
    onL = att_x >= L
    nc = np.ones(len(att_x), bool)
    if carrier_pos >= 0:
        nc[carrier_pos] = False
    has_c = carrier_pos >= 0
    c_near = bool(has_c and on42[carrier_pos] and band[carrier_pos])
    return dict(
        line42=line,
        n_near42_excl=int((on42 & band & nc).sum()),
        n_near42_incl=int((on42 & band).sum()),
        carrier_near42=c_near,
        carrier_in_band=bool(has_c and band[carrier_pos]),
        n_offside_border=int(((np.abs(att_x - line) <= OFFSIDE_BORDERLINE_M) & nc).sum()),
        n_offside_border_thr=int(
            ((np.abs(att_x - (line - C.OFFSIDE_TOLERANCE)) <= OFFSIDE_BORDERLINE_M) & nc).sum()),
        n_nearL_incl=int((onL & band).sum()),
        n_nearL_excl=int((onL & band & nc).sum()),
    )


def depth_and_lateral(gx, gy, bx, by):
    """d_obs = projection of GK on the G->B line; lateral = signed perpendicular offset
    (positive = counter-clockwise side of G->B). G = (0, 0)."""
    gx, gy, bx, by = (np.asarray(v, dtype=np.float64) for v in (gx, gy, bx, by))
    nb = np.hypot(bx, by)
    return (gx * bx + gy * by) / nb, (bx * gy - by * gx) / nb


# ---------------------------------------------------------------------------
# Per-match processing
# ---------------------------------------------------------------------------
def _opts_dict(opts: FrameOptions) -> dict:
    return dataclasses.asdict(opts)


def build_frames(md: MatchData, opts: FrameOptions):
    """Return (frames DataFrame, player arrays dict, report dict) for one match."""
    rule = require(opts, "player_count_rule")
    polyorder = require(opts, "sg_polyorder")
    clip = require(opts, "speed_clip")
    flick = require(opts, "flicker_no_prev")
    require(opts, "window_anchor")
    pool = require(opts, "carrier_pool")
    # G-06 undecided -> n_near_line is NaN; the variants are stored as separate columns
    nl_rule = None if opts.near_line_def is None else require(opts, "near_line_def")
    seq_break = require(opts, "seq_break_on_missing")
    team_src = require(opts, "attacking_team_source")
    chain = require(opts, "flicker_chain_rule")
    wait_rule = require(opts, "seq_wait_boundary")
    ball_out = require(opts, "ball_out_of_pitch")

    n = len(md.ts)
    rep = dict(mid=md.mid, options=_opts_dict(opts), code_version=CODE_VERSION)
    gk = identify_goalkeepers(md.team_of, md.positions, md.starting)
    rep["gk_pids"] = {t: str(md.pids[gk[t]]) for t in (0, 1)}

    cards = []
    if rule == "red_card_adjusted":
        fix = require(opts, "fix_misassigned_period")
        ev = fix_event_periods(md.events, md.ev_periods, fix)
        cards = dismissals(ev)
    rep["dismissals"] = cards
    exp = expected_counts(md.period, md.ts, cards, rule)
    gk_ok, cnt_ok = missing_filter(md.X, md.team_of, gk, exp)
    pass1 = md.alive & gk_ok & cnt_ok

    # owner must exist on frames passing step 1 (plan has no rule for missing owner)
    if (pass1 & (md.own < 0)).any():
        raise NotImplementedError(f"{md.mid}: {(pass1 & (md.own < 0)).sum()} alive frames without "
                                  "ball_owning_team; plan has no rule (question needed)")

    flip, med = gk_flip_table(md.X, md.period, md.alive, gk)
    rep["gk_median_x"] = {f"{t}_{p}": v for (t, p), v in med.items()}
    rep["flip"] = {f"{t}_{p}": v for (t, p), v in flip.items()}

    # velocities on 25 fps alive runs (before any frame selection), raw frame then rotated
    alive_runs = contiguous_runs(md.alive, md.period, md.frame_id)
    vel_runs = [r for r in alive_runs if r[1] - r[0] >= C.MIN_SEGMENT_FRAMES]
    VX, VY, vstats = sg_velocity(md.X, md.Y, vel_runs, polyorder, clip, md.fps)
    vstats["alive_runs"] = len(alive_runs)
    vstats["short_alive_runs"] = len(alive_runs) - len(vel_runs)
    vstats["short_alive_run_frames"] = int(sum(e - s for s, e in alive_runs) - sum(e - s for s, e in vel_runs))
    rep["velocity"] = vstats

    seq_runs = contiguous_runs(pass1 if seq_break else md.alive, md.period, md.frame_id)
    seq_id, seq_team, seq_start, n_seq = possession_sequences(md.own, seq_runs, flick, chain)
    rep["n_sequences_total"] = int(n_seq)
    warm = np.zeros(n, bool)
    a = seq_id >= 0
    warm[a] = sequence_wait_ok(md.ts[a] - md.ts[seq_start[a]], wait_rule)

    att =seq_team.copy() if team_src == "sequence" else np.where(seq_id >= 0, md.own, -1)
    dfn = np.where(att >= 0, 1 - att, -1)
    fflag = frame_flip(dfn, md.period, flip)
    Xr, Yr = rotate_xy(md.X, md.Y, fflag)
    BXr, BYr = rotate_xy(md.BX, md.BY, fflag)
    VXr, VYr = rotate_vel(VX, VY, fflag)

    # 3-3-3 ball carrier
    present = ~np.isnan(md.X)
    dist = np.hypot(Xr - BXr[:, None], Yr - BYr[:, None])
    dist[~present] = np.inf
    is_att = md.team_of[None, :] == att[:, None]
    d_att = np.where(is_att, dist, np.inf)
    near_att = np.nan_to_num(d_att.min(1), nan=np.inf) <= C.BALL_CARRIER_RADIUS
    if pool == "attacking":
        carrier = d_att.argmin(1)
        carrier_ok = near_att
    else:  # all22: nearest of the 22 must be an attacker (condition 3 itself unchanged)
        carrier = dist.argmin(1)
        carrier_ok = near_att & is_att[np.arange(n), carrier]
    ball_ok = ~np.isnan(BXr)
    # G-52: ball outside the pitch, applied at the |B| step (carrier test uses the observed ball)
    in_pitch = ball_in_pitch(BXr, BYr)
    if ball_out == "clip":
        BXr, BYr = clip_to_pitch(BXr, BYr)
    bdist = np.hypot(BXr, BYr)
    far = np.nan_to_num(bdist, nan=-1.0) >= C.MIN_BALL_GOAL_DIST

    k = window_index(md.ts, md.fps)
    s_seq = pass1 & (seq_id >= 0)
    s_warm = s_seq & warm
    s_car = s_warm & near_att
    s_car2 = s_car & carrier_ok
    s_pitch = s_car2 & (in_pitch | (ball_out == "clip"))
    s_far = s_pitch & far
    sel = first_per_window(s_far, md.period, k)

    rep["funnel"] = dict(
        total=n, not_alive=int((~md.alive).sum()),
        gk_missing=int((md.alive & ~gk_ok).sum()),
        player_count_mismatch=int((md.alive & gk_ok & ~cnt_ok).sum()),
        pass_step1=int(pass1.sum()),
        seq_unassigned=int((pass1 & (seq_id < 0)).sum()),
        seq_warmup_lt2s=int((s_seq & ~warm).sum()),
        no_attacker_within_2m=int((s_warm & ~near_att).sum()),
        of_which_ball_missing=int((s_warm & ~ball_ok).sum()),
        carrier_is_defender=int((s_car & ~carrier_ok).sum()),
        ball_out_of_pitch_dropped=int((s_car2 & ~s_pitch).sum()),
        ball_out_of_pitch_clipped=int((s_car2 & ~in_pitch & ball_ok).sum()) if ball_out == "clip" else 0,
        ball_goal_lt30=int((s_pitch & ~far).sum()),
        not_first_in_window=int((s_far & ~sel).sum()),
        selected=int(sel.sum()),
    )
    rep["count_hist_alive"] = {str(t): {str(c): int(v) for c, v in zip(*np.unique(
        present[md.alive][:, md.team_of == t].sum(1), return_counts=True))} for t in (0, 1)}

    idx = np.where(sel)[0]
    rows, arrs = [], {k_: [] for k_ in ("def_xy", "def_v", "def_pid", "att_xy", "att_v", "att_pid")}
    for i in idx:
        at, de = int(att[i]), int(dfn[i])
        g = gk[de]
        dm = (md.team_of == de) & present[i]
        am = (md.team_of == at) & present[i]
        dfield = dm.copy()
        dfield[g] = False
        dj = np.r_[g, np.where(dfield)[0]]
        aj = np.where(am)[0]
        c = int(carrier[i])
        L = float(Xr[i, dfield].min())
        dpress = np.hypot(Xr[i, dfield] - Xr[i, c], Yr[i, dfield] - Yr[i, c]).min()
        cpos = int(np.where(aj == c)[0][0]) if c in aj else -1
        nl = (np.nan if nl_rule is None else
              near_line_attackers(Xr[i, aj], cpos, Xr[i, dm], Xr[i, dfield], BXr[i], nl_rule))
        nlv = near_line_variants(Xr[i, aj], cpos, Xr[i, dm], Xr[i, dfield], BXr[i])
        d_obs, lat = depth_and_lateral(Xr[i, g], Yr[i, g], BXr[i], BYr[i])
        rows.append(dict(
            frame_uid=f"{md.mid}_{int(md.period[i])}_{int(md.frame_id[i])}", match_id=md.mid,
            period=int(md.period[i]), frame_id=int(md.frame_id[i]), timestamp=float(md.ts[i]),
            window_k=int(k[i]), seq_uid=f"{md.mid}_{int(seq_id[i])}", seq_id=int(seq_id[i]),
            att_team=at, def_team=de, own_raw=int(md.own[i]), rotated=bool(fflag[i]),
            carrier_pid=str(md.pids[c]), carrier_dist=float(dist[i, c]),
            gk_pid=str(md.pids[g]), gk_x=float(Xr[i, g]), gk_y=float(Yr[i, g]),
            gk_vx=float(VXr[i, g]), gk_vy=float(VYr[i, g]),
            ball_x=float(BXr[i]), ball_y=float(BYr[i]), B=float(bdist[i]),
            L=L, pressure=int(dpress <= C.PRESSURE_RADIUS), press_dist=float(dpress),
            n_near_line=nl, **nlv,
            d_obs=float(d_obs), lateral=float(lat),
            n_def=int(dm.sum()), n_att=int(am.sum()),
        ))
        for side, jj in (("def", dj), ("att", aj)):
            xy = np.full((11, 2), np.nan)
            v = np.full((11, 2), np.nan)
            pid = np.full(11, "", dtype=object)
            xy[:len(jj)] = np.c_[Xr[i, jj], Yr[i, jj]]
            v[:len(jj)] = np.c_[VXr[i, jj], VYr[i, jj]]
            pid[:len(jj)] = md.pids[jj]
            arrs[f"{side}_xy"].append(xy)
            arrs[f"{side}_v"].append(v)
            arrs[f"{side}_pid"].append(pid)
    frames = pd.DataFrame(rows)
    arrays = {k_: (np.array(v, dtype=np.float64) if not k_.endswith("pid") else np.array(v, dtype=str))
              for k_, v in arrs.items()}
    arrays["frame_uid"] = frames["frame_uid"].to_numpy(dtype=str) if len(frames) else np.array([], str)
    rep["ball_clipped_selected"] = int((sel & ~in_pitch).sum()) if ball_out == "clip" else 0
    rep["n_sequences_selected"] = int(frames["seq_id"].nunique()) if len(frames) else 0
    rep["velocity_nan_selected_gk"] = int(frames["gk_vx"].isna().sum()) if len(frames) else 0
    return frames, arrays, rep


def process_match(mid: str, opts: FrameOptions, out_dir: Path = FRAMES_OUT_DIR,
                  raw_dir: Path = C.RAW_IDSSE_DIR, cache_dir: Path = RAW_CACHE_DIR,
                  force: bool = False, players_dir: Path | None = None) -> dict:
    """Build and save one match; skip if outputs exist for the same options (resumable).
    Frames + report go to out_dir, the player arrays to players_dir (default: out_dir)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    players_dir = out_dir if players_dir is None else Path(players_dir)
    players_dir.mkdir(parents=True, exist_ok=True)
    rep_f = out_dir / f"{mid}_report.json"
    if not force and rep_f.exists():
        old = json.loads(rep_f.read_text())
        if old.get("options") == _opts_dict(opts) and old.get("code_version") == CODE_VERSION:
            return old
    t0 = time.time()
    md = load_match(mid, raw_dir, cache_dir)
    frames, arrays, rep = build_frames(md, opts)
    frames.to_parquet(out_dir / f"{mid}_frames.parquet", index=False)
    np.savez_compressed(players_dir / f"{mid}_players.npz", **arrays)
    rep["seconds"] = round(time.time() - t0, 1)
    rep_f.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    return rep


def combine(out_dir: Path = FRAMES_OUT_DIR, mids=C.IDSSE_MATCH_IDS,
            dest: Path = C.DERIVED_DIR / "frames.parquet") -> pd.DataFrame:
    df = pd.concat([pd.read_parquet(Path(out_dir) / f"{m}_frames.parquet") for m in mids], ignore_index=True)
    df.to_parquet(dest, index=False)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mids", nargs="*", default=list(C.IDSSE_MATCH_IDS))
    ap.add_argument("--out-dir", default=str(FRAMES_OUT_DIR))
    ap.add_argument("--players-dir", default=str(PLAYERS_OUT_DIR))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    from gk_sweeper.decided import frame_options
    opts = frame_options()  # user decisions (decided.py); G-06 stays None (variants stored)
    for m in args.mids:
        rep = process_match(m, opts, Path(args.out_dir), force=args.force,
                            players_dir=Path(args.players_dir))
        print(m, json.dumps(rep["funnel"]), flush=True)
        gc.collect()
    combine(Path(args.out_dir), args.mids)


if __name__ == "__main__":
    main()
