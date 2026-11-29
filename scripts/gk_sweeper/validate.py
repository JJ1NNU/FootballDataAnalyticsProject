"""Validation checks (plan section 5). Implemented here: 5-1 coordinates, 5-2 event sync (S05).

Choices the plan does not pin down are switches in ``S05Options`` (and ``load_frames.FrameOptions``
for G-01 / G-12b). Every switch defaults to None; using a None switch raises NotImplementedError.
Switch ids refer to docs/gk-sweeper/orchestration/questions/R*.md ("NEW-S05-*" = raised in S05).

Diagnostics (``s51_table``, ``s52_curves``) need no undecided switch; judgments do.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from gk_sweeper import config as C
from gk_sweeper import load_frames as LF

# plan 5-1: GK x within 5-25 m, gap L - x_GK within 10-35 m (inclusive bounds)
S51_GK_X_RANGE = (5.0, 25.0)
S51_GAP_RANGE = (10.0, 35.0)
# plan 5-2: offsets searched over -2..+2 s in 0.04 s steps; plan threshold text "<= 3 m"
SYNC_OFFSET_MIN, SYNC_OFFSET_MAX, SYNC_OFFSET_STEP = -2.0, 2.0, 0.04
PLAN_SYNC_THRESHOLD_M = 3.0  # plan text only; the applied value is S05Options.sync_threshold_m (G-12)
SYNC_EVENT_TYPE = "PASS"     # plan 5-2 "패스 시작 좌표"
S05_OUT = {"s51": C.DERIVED_DIR / "s05_coords.json", "s52": C.DERIVED_DIR / "s05_sync.json"}
CHECK_DIR = LF.CACHE_DIR / "check_s05"


def sync_offsets_grid() -> np.ndarray:
    n = int(round((SYNC_OFFSET_MAX - SYNC_OFFSET_MIN) / SYNC_OFFSET_STEP)) + 1
    return np.round(SYNC_OFFSET_MIN + SYNC_OFFSET_STEP * np.arange(n), 2)


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class S05Options:
    # G-16: frames for 5-1. 'filtered_alive_all_possession' = alive frames passing 3-2-2
    #        (G-01 rule from FrameOptions), possession not filtered.
    s51_frames: str | None = None
    # NEW-S05-1: meaning of "하프별로 부호가 뒤집히면" (5-1).
    #   'rotated_positive' = rotated GK x median and gap median are > 0 in every half of the team;
    #   'raw_side_swap'    = raw GK side (median X > 52.5) swaps between halves and the two
    #                        teams are on opposite sides in each half.
    s51_sign_rule: str | None = None
    # G-12: 5-2 reference point: event start vs 'ball' or 'passer' (event player) position.
    sync_reference: str | None = None
    # G-12: pass threshold on the per-half median distance (plan text 3.0; R1 (a) proposes 3.5).
    sync_threshold_m: float | None = None
    # G-12: half still above threshold after the search: 'stop' (raise) or 'exclude_half'.
    sync_fail_action: str | None = None
    # NEW-S05-2: equal medians in the search: 'min_abs' = smallest |offset|.
    offset_tie_rule: str | None = None
    # NEW-S05-3: 'search_if_exceeds' = offset 0 when the offset-0 median passes, search only
    #   otherwise (plan text "넘으면 ... 탐색"); 'always_best' = always apply the best offset.
    offset_apply_rule: str | None = None


_ALLOWED = {
    "s51_frames": ("filtered_alive_all_possession",),
    "s51_sign_rule": ("rotated_positive", "raw_side_swap"),
    "sync_reference": ("ball", "passer"),
    "sync_fail_action": ("stop", "exclude_half"),
    "offset_tie_rule": ("min_abs",),
    "offset_apply_rule": ("search_if_exceeds", "always_best"),
}
_PENDING_ID = {
    "s51_frames": "G-16", "s51_sign_rule": "NEW-S05-1", "sync_reference": "G-12",
    "sync_threshold_m": "G-12", "sync_fail_action": "G-12", "offset_tie_rule": "NEW-S05-2",
    "offset_apply_rule": "NEW-S05-3",
}


def require(opts: S05Options, name: str):
    val = getattr(opts, name)
    if val is None:
        raise NotImplementedError(
            f"{_PENDING_ID[name]} pending: S05Options.{name} is undecided (user decision needed).")
    if name == "sync_threshold_m":
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not val > 0:
            raise ValueError(f"S05Options.sync_threshold_m={val!r} must be a positive number")
        return float(val)
    if val not in _ALLOWED[name]:
        raise ValueError(f"S05Options.{name}={val!r} not in {_ALLOWED[name]}")
    return val


class SyncCheckFailed(RuntimeError):
    """5-2 failed for at least one half and sync_fail_action == 'stop' (plan has no remedy)."""

    def __init__(self, msg, table):
        super().__init__(msg)
        self.table = table


# ---------------------------------------------------------------------------
# 5-1 coordinates
# ---------------------------------------------------------------------------
def step1_mask(md: LF.MatchData, fopts: LF.FrameOptions, gk: dict) -> tuple[np.ndarray, dict]:
    """alive & 3-2-2 (GK present, per-team count == expected; G-01 rule). Same steps as
    load_frames.build_frames, composed from its public functions."""
    rule = LF.require(fopts, "player_count_rule")
    cards = []
    if rule == "red_card_adjusted":
        ev = LF.fix_event_periods(md.events, md.ev_periods, LF.require(fopts, "fix_misassigned_period"))
        cards = LF.dismissals(ev)
    exp = LF.expected_counts(md.period, md.ts, cards, rule)
    gk_ok, cnt_ok = LF.missing_filter(md.X, md.team_of, gk, exp)
    m = md.alive & gk_ok & cnt_ok
    counts = dict(total=int(len(m)), not_alive=int((~md.alive).sum()),
                  gk_missing=int((md.alive & ~gk_ok).sum()),
                  player_count_mismatch=int((md.alive & gk_ok & ~cnt_ok).sum()), used=int(m.sum()))
    return m, counts


def s51_frame_mask(md: LF.MatchData, fopts: LF.FrameOptions, opts: S05Options, gk: dict):
    src = require(opts, "s51_frames")
    if src == "filtered_alive_all_possession":
        return step1_mask(md, fopts, gk)
    raise ValueError(src)


def s51_table(X, period, team_of, gk: dict, flip: dict, mask) -> pd.DataFrame:
    """Per (team, period) over frames in ``mask``: raw GK X median, rotated GK x median, and
    median of L - x_GK, L = min x of the team's present field players (each team rotated with
    its own 3-2-3 flip, i.e. as the defending team), plus range flags."""
    X = np.asarray(X, dtype=np.float64)
    period = np.asarray(period)
    team_of = np.asarray(team_of)
    rows = []
    for t in (0, 1):
        field = (team_of == t)
        field[gk[t]] = False
        for p in sorted(int(v) for v in np.unique(period)):  # every half; empty -> NaN, fails range
            m = mask & (period == p)
            f = bool(flip[(t, p)])
            xg = X[m, gk[t]]
            xf = X[m][:, field]
            xg_r = C.PITCH_LENGTH - xg if f else xg
            if m.any():
                L = np.nanmin(C.PITCH_LENGTH - xf, axis=1) if f else np.nanmin(xf, axis=1)
                raw, gx, gap = float(np.median(xg)), float(np.median(xg_r)), float(np.median(L - xg_r))
            else:
                raw = gx = gap = float("nan")
            rows.append(dict(team=t, period=p, n_frames=int(m.sum()), flip=f,
                             raw_gk_x_med=raw, gk_x_med=gx, gap_med=gap,
                             gk_x_in_range=S51_GK_X_RANGE[0] <= gx <= S51_GK_X_RANGE[1],
                             gap_in_range=S51_GAP_RANGE[0] <= gap <= S51_GAP_RANGE[1]))
    return pd.DataFrame(rows)


def s51_sign_ok(tab: pd.DataFrame, rule: str) -> pd.Series:
    """Per-row sign verdict (True = no sign flip) under the chosen reading of 5-1."""
    if rule == "rotated_positive":
        pos = (tab["gk_x_med"] > 0) & (tab["gap_med"] > 0)
        return pos.groupby(tab["team"]).transform("all")
    if rule == "raw_side_swap":
        side = tab["raw_gk_x_med"] > C.PITCH_HALF_X
        swap = side.groupby(tab["team"]).transform(lambda s: s.nunique() == len(s))
        opp = side.groupby(tab["period"]).transform(lambda s: s.nunique() == len(s))
        return swap & opp
    raise ValueError(rule)


def s51_judge(tab: pd.DataFrame, opts: S05Options) -> pd.DataFrame:
    rule = require(opts, "s51_sign_rule")
    out = tab.copy()
    out["sign_ok"] = s51_sign_ok(out, rule)
    out["pass"] = out["gk_x_in_range"] & out["gap_in_range"] & out["sign_ok"]
    return out


def run_s51(md: LF.MatchData, fopts: LF.FrameOptions, opts: S05Options) -> dict:
    gk = LF.identify_goalkeepers(md.team_of, md.positions, md.starting)
    mask, counts = s51_frame_mask(md, fopts, opts, gk)
    flip, _ = LF.gk_flip_table(md.X, md.period, md.alive, gk)
    tab = s51_judge(s51_table(md.X, md.period, md.team_of, gk, flip, mask), opts)
    tab.insert(0, "match_id", md.mid)
    return dict(table=tab, frame_counts=counts)


# ---------------------------------------------------------------------------
# 5-2 sync
# ---------------------------------------------------------------------------
def pass_events(md: LF.MatchData, fix_misassigned_period: bool) -> tuple[pd.DataFrame, dict]:
    """PASS events with start coordinates, after the G-12b period fix (load_frames)."""
    ev = LF.fix_event_periods(md.events, md.ev_periods, bool(fix_misassigned_period))
    is_pass = ev["type"] == SYNC_EVENT_TYPE
    has_xy = ev["x_m"].notna() & ev["y_m"].notna()
    counts = dict(n_pass=int(is_pass.sum()), pass_no_start_xy=int((is_pass & ~has_xy).sum()),
                  pass_period_fixed=int((is_pass & ev["period_misassigned"]).sum()))
    return ev[is_pass & has_xy].reset_index(drop=True), counts


def _ref_xy(md: LF.MatchData, ev: pd.DataFrame, reference: str):
    """Per-event lookup: returns f(k) -> (x, y) of the reference at tracking indices k."""
    if reference == "ball":
        return lambda k: (md.BX[k], md.BY[k]), np.zeros(len(ev), bool)
    if reference == "passer":
        pidx = {str(p): i for i, p in enumerate(md.pids)}
        j = np.array([pidx.get(str(p), -1) for p in ev["pid"]], dtype=np.int64)
        unknown = j < 0
        jj = np.maximum(j, 0)
        def f(k):
            x, y = md.X[k, jj], md.Y[k, jj]
            return np.where(unknown, np.nan, x), np.where(unknown, np.nan, y)
        return f, unknown
    raise ValueError(reference)


def event_distances(md: LF.MatchData, ev: pd.DataFrame, offset_s: float, reference: str):
    """Distance between event start (raw per-half metres) and the reference at the tracking
    frame nearest ts + offset_s in the same period (load_frames.nearest_frame). Returns
    (distance array with NaN where unavailable, matched indices, unknown-passer mask)."""
    f, unknown = _ref_xy(md, ev, reference)
    k = LF.nearest_frame(md.period, md.ts, ev["period"].to_numpy(), ev["ts"].to_numpy() + offset_s)
    d = np.full(len(ev), np.nan)
    ok = k >= 0
    x, y = f(np.maximum(k, 0))
    d[ok] = np.hypot(x[ok] - ev["x_m"].to_numpy()[ok], y[ok] - ev["y_m"].to_numpy()[ok])
    return d, k, unknown


def s52_curves(md: LF.MatchData, ev: pd.DataFrame, reference: str, offsets=None) -> dict:
    """{period: DataFrame(offset, median, n_used)} over the offset grid (no judgment)."""
    offsets = sync_offsets_grid() if offsets is None else np.asarray(offsets, dtype=np.float64)
    out = {}
    for p in sorted(int(v) for v in ev["period"].unique()):
        e = ev[ev["period"] == p].reset_index(drop=True)
        meds, ns = [], []
        for o in offsets:
            d, _, _ = event_distances(md, e, float(o), reference)
            ns.append(int(np.isfinite(d).sum()))
            meds.append(float(np.nanmedian(d)) if ns[-1] else np.nan)
        out[p] = pd.DataFrame(dict(offset=offsets, median=meds, n_used=ns))
    return out


def choose_offset(offsets, medians, tie_rule: str) -> float:
    """Offset with the smallest median. Exactly equal medians -> tie_rule ('min_abs').
    A tie left after the rule (e.g. -o and +o) raises (no rule)."""
    offsets = np.asarray(offsets, dtype=np.float64)
    medians = np.asarray(medians, dtype=np.float64)
    if not np.isfinite(medians).any():
        raise ValueError("no finite median in the offset search")
    best = np.nanmin(medians)
    cand = offsets[medians == best]
    if len(cand) == 1:
        return float(cand[0])
    if tie_rule != "min_abs":
        raise ValueError(tie_rule)
    a = np.abs(cand)
    cand = cand[np.isclose(a, a.min(), atol=1e-9)]
    if len(cand) != 1:
        raise ValueError(f"offset tie unresolved by min_abs: {cand.tolist()} (question needed)")
    return float(cand[0])


def s52_half_rows(md: LF.MatchData, ev: pd.DataFrame, reference: str, tie_rule: str) -> list:
    """Per period diagnostics: offset-0 median, best offset (tie_rule), drop counts."""
    rows = []
    curves = s52_curves(md, ev, reference)
    for p, cur in curves.items():
        e = ev[ev["period"] == p].reset_index(drop=True)
        d0, k0, unknown = event_distances(md, e, 0.0, reference)
        best = choose_offset(cur["offset"], cur["median"], tie_rule)
        bm = float(cur.loc[np.isclose(cur["offset"], best), "median"].iloc[0])
        rows.append(dict(
            match_id=md.mid, period=int(p), reference=reference, n_events=len(e),
            n_unknown_player=int(unknown.sum()), n_ref_nan_at0=int((~np.isfinite(d0) & ~unknown).sum()),
            n_used_at0=int(np.isfinite(d0).sum()), n_used_at_best=int(cur.loc[np.isclose(cur["offset"], best), "n_used"].iloc[0]),
            n_negative_ts=int((e["ts"] < 0).sum()),
            max_abs_dt_at0=float(np.max(np.abs(md.ts[k0] - e["ts"].to_numpy()))) if len(e) else np.nan,
            median_at0=float(np.nanmedian(d0)), best_offset=best, median_at_best=bm,
            best_at_boundary=bool(np.isclose(abs(best), SYNC_OFFSET_MAX))))
    return rows


def run_s52(md: LF.MatchData, fopts: LF.FrameOptions, opts: S05Options) -> dict:
    """5-2 for one match: judgment table and {(match_id, period): offset_s} (rotate_events form)."""
    reference = require(opts, "sync_reference")
    thr = require(opts, "sync_threshold_m")
    action = require(opts, "sync_fail_action")
    tie = require(opts, "offset_tie_rule")
    apply_rule = require(opts, "offset_apply_rule")
    fix = LF.require(fopts, "fix_misassigned_period")
    ev, ev_counts = pass_events(md, fix)
    tab = pd.DataFrame(s52_half_rows(md, ev, reference, tie))
    pass0 = tab["median_at0"] <= thr
    if apply_rule == "search_if_exceeds":
        tab["searched"] = ~pass0
        tab["offset_s"] = np.where(pass0, 0.0, tab["best_offset"])
        tab["median_applied"] = np.where(pass0, tab["median_at0"], tab["median_at_best"])
    else:
        tab["searched"] = True
        tab["offset_s"] = tab["best_offset"]
        tab["median_applied"] = tab["median_at_best"]
    tab["threshold_m"] = thr
    tab["pass"] = tab["median_applied"] <= thr
    tab["excluded"] = False
    if (~tab["pass"]).any():
        if action == "stop":
            bad = tab.loc[~tab["pass"], ["match_id", "period", "median_applied"]].to_dict("records")
            raise SyncCheckFailed(f"5-2 above {thr} m after search: {bad}", tab)
        tab.loc[~tab["pass"], "excluded"] = True
    offsets = {(md.mid, int(r.period)): float(r.offset_s) for r in tab.itertuples()}
    return dict(table=tab, offsets=offsets, event_counts=ev_counts,
                excluded_halves=[(md.mid, int(r.period)) for r in tab.itertuples() if r.excluded])


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def offsets_to_json(offsets: dict) -> dict:
    return {f"{m}_{p}": float(o) for (m, p), o in offsets.items()}


def offsets_from_json(d: dict) -> dict:
    """Inverse of offsets_to_json -> {(match_id, period): offset_s} for rotate_events."""
    out = {}
    for k, v in d.items():
        m, p = k.rsplit("_", 1)
        out[(m, int(p))] = float(v)
    return out


def save_s05_json(obj: dict, path: Path) -> Path:
    """Write a JSON-safe copy (DataFrames -> records, tuple keys -> 'mid_period')."""
    def conv(v):
        if isinstance(v, pd.DataFrame):
            return json.loads(v.to_json(orient="records"))
        if isinstance(v, dict):
            return {(f"{k[0]}_{k[1]}" if isinstance(k, tuple) else str(k)): conv(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [conv(x) for x in v]
        if isinstance(v, (np.generic,)):
            return v.item()
        if dataclasses.is_dataclass(v):
            return dataclasses.asdict(v)
        return v
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(conv(obj), ensure_ascii=False, indent=1, default=str))
    return path


def run_s05(mids, fopts: LF.FrameOptions, opts: S05Options, out: dict = S05_OUT) -> dict:
    """Both checks, one match at a time (resumable per-match JSON next to the outputs)."""
    s51, s52, offs, excl = [], [], {}, []
    for m in mids:
        part = Path(out["s52"]).with_name(f"s05_{m}.json")
        if part.exists():
            d = json.loads(part.read_text())
            if d.get("options") == dataclasses.asdict(opts) and d.get("frame_options") == dataclasses.asdict(fopts):
                s51.append(pd.DataFrame(d["s51"]["table"]))
                s52.append(pd.DataFrame(d["s52"]["table"]))
                offs.update(offsets_from_json(d["s52"]["offsets"]))
                excl += [tuple(x) for x in d["s52"]["excluded_halves"]]
                continue
        t0 = time.time()
        md = LF.load_match(m)
        r51 = run_s51(md, fopts, opts)
        r52 = run_s52(md, fopts, opts)
        del md
        save_s05_json(dict(options=opts, frame_options=fopts, s51=r51, s52=r52,
                           seconds=round(time.time() - t0, 1)), part)
        s51.append(r51["table"])
        s52.append(r52["table"])
        offs.update(r52["offsets"])
        excl += r52["excluded_halves"]
    t51, t52 = pd.concat(s51, ignore_index=True), pd.concat(s52, ignore_index=True)
    save_s05_json(dict(options=opts, frame_options=fopts, table=t51, all_pass=bool(t51["pass"].all())), out["s51"])
    save_s05_json(dict(options=opts, frame_options=fopts, table=t52, offsets=offsets_to_json(offs),
                       excluded_halves=excl, all_pass=bool(t52["pass"].all())), out["s52"])
    return dict(s51=t51, s52=t52, offsets=offs, excluded_halves=excl)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mids", nargs="*", default=list(C.IDSSE_MATCH_IDS))
    args = ap.parse_args(argv)
    # all switches undecided until the user decides (raises NotImplementedError)
    run_s05(args.mids, LF.FrameOptions(), S05Options())


if __name__ == "__main__":
    main()
