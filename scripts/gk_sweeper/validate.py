"""Validation checks (plan section 5). Implemented here: 5-1 coordinates, 5-2 event sync (S05),
5-3 C validation (S07, switches in ``S53Options``).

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
from gk_sweeper import obso as O

# plan 5-1: GK x within 5-25 m, gap L - x_GK within 10-35 m (inclusive bounds)
S51_GK_X_RANGE = (5.0, 25.0)
S51_GAP_RANGE = (10.0, 35.0)
# plan 5-2: offsets searched over -2..+2 s in 0.04 s steps; threshold 3.5 m (D-031)
SYNC_OFFSET_MIN, SYNC_OFFSET_MAX, SYNC_OFFSET_STEP = -2.0, 2.0, 0.04
PLAN_SYNC_THRESHOLD_M = 3.5  # plan 5-2 (D-031); the applied value is S05Options.sync_threshold_m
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
    #   'both'             = both checks must pass (G-64 (a), D-048).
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
    # G-67: event exactly between two frames: 'earlier' = previous frame (D-048).
    sync_frame_tie: str | None = None


_ALLOWED = {
    "s51_frames": ("filtered_alive_all_possession",),
    "s51_sign_rule": ("rotated_positive", "raw_side_swap", "both"),
    "sync_reference": ("ball", "passer"),
    "sync_fail_action": ("stop", "exclude_half"),
    "offset_tie_rule": ("min_abs",),
    "offset_apply_rule": ("search_if_exceeds", "always_best"),
    "sync_frame_tie": ("earlier",),
}
_PENDING_ID = {
    "s51_frames": "G-16", "s51_sign_rule": "NEW-S05-1", "sync_reference": "G-12",
    "sync_threshold_m": "G-12", "sync_fail_action": "G-12", "offset_tie_rule": "NEW-S05-2",
    "offset_apply_rule": "NEW-S05-3", "sync_frame_tie": "G-67",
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
    if rule == "both":  # G-64 (a), D-048
        return s51_sign_ok(tab, "rotated_positive") & s51_sign_ok(tab, "raw_side_swap")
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


def event_distances(md: LF.MatchData, ev: pd.DataFrame, offset_s: float, reference: str,
                    frame_tie: str | None = None):
    """Distance between event start (raw per-half metres) and the reference at the tracking
    frame nearest ts + offset_s in the same period (load_frames.nearest_frame, tie rule
    ``frame_tie``: None = legacy, 'earlier' = G-67). Returns
    (distance array with NaN where unavailable, matched indices, unknown-passer mask)."""
    f, unknown = _ref_xy(md, ev, reference)
    k = LF.nearest_frame(md.period, md.ts, ev["period"].to_numpy(), ev["ts"].to_numpy() + offset_s,
                         tie=frame_tie)
    d = np.full(len(ev), np.nan)
    ok = k >= 0
    x, y = f(np.maximum(k, 0))
    d[ok] = np.hypot(x[ok] - ev["x_m"].to_numpy()[ok], y[ok] - ev["y_m"].to_numpy()[ok])
    return d, k, unknown


def s52_curves(md: LF.MatchData, ev: pd.DataFrame, reference: str, offsets=None,
               frame_tie: str | None = None) -> dict:
    """{period: DataFrame(offset, median, n_used)} over the offset grid (no judgment)."""
    offsets = sync_offsets_grid() if offsets is None else np.asarray(offsets, dtype=np.float64)
    out = {}
    for p in sorted(int(v) for v in ev["period"].unique()):
        e = ev[ev["period"] == p].reset_index(drop=True)
        meds, ns = [], []
        for o in offsets:
            d, _, _ = event_distances(md, e, float(o), reference, frame_tie)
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


def s52_half_rows(md: LF.MatchData, ev: pd.DataFrame, reference: str, tie_rule: str,
                  frame_tie: str | None = None, curves: dict | None = None) -> list:
    """Per period diagnostics: offset-0 median, best offset (tie_rule), drop counts."""
    rows = []
    curves = s52_curves(md, ev, reference, frame_tie=frame_tie) if curves is None else curves
    for p, cur in curves.items():
        e = ev[ev["period"] == p].reset_index(drop=True)
        d0, k0, unknown = event_distances(md, e, 0.0, reference, frame_tie)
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
    frame_tie = require(opts, "sync_frame_tie")
    fix = LF.require(fopts, "fix_misassigned_period")
    ev, ev_counts = pass_events(md, fix)
    curves = s52_curves(md, ev, reference, frame_tie=frame_tie)
    tab = pd.DataFrame(s52_half_rows(md, ev, reference, tie, frame_tie, curves))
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
    return dict(table=tab, offsets=offsets, event_counts=ev_counts, curves=curves,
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


S05_REPORT_DIR = C.REPO_ROOT / "docs" / "gk-sweeper" / "report"


def load_s05_curves(mids, out: dict = S05_OUT) -> pd.DataFrame:
    """Offset-search curves of every half from the per-match S05 JSON files."""
    rows = []
    for m in mids:
        d = json.loads(Path(out["s52"]).with_name(f"s05_{m}.json").read_text())
        for p, cur in d["s52"]["curves"].items():
            c = pd.DataFrame(cur)
            c.insert(0, "period", int(p))
            c.insert(0, "match_id", m)
            rows.append(c)
    return pd.concat(rows, ignore_index=True)


def export_s05_report(res: dict, mids, report_dir: Path = S05_REPORT_DIR, out: dict = S05_OUT) -> list:
    """Report tables (E04-*.csv) and figures (E04-*.png) for 5-1 / 5-2."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tab_dir, fig_dir = Path(report_dir) / "tables", Path(report_dir) / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    t51, t52 = res["s51"].copy(), res["s52"].copy()
    curves = load_s05_curves(mids, out)
    paths = []
    for name, df in (("E04-coords.csv", t51), ("E04-sync.csv", t52), ("E04-sync-curves.csv", curves)):
        df.to_csv(tab_dir / name, index=False, float_format="%.4f")
        paths.append(tab_dir / name)

    # Figure 1: 5-1 GK x and gap per team-half, with the plan ranges
    lab = [f"{r.match_id} T{r.team} H{r.period}" for r in t51.itertuples()]
    y = np.arange(len(t51))
    fig, axes = plt.subplots(1, 2, figsize=(9, 7), sharey=True)
    for ax, col, rng, title in ((axes[0], "gk_x_med", S51_GK_X_RANGE, "GK x median (m)"),
                                (axes[1], "gap_med", S51_GAP_RANGE, "L - x_GK median (m)")):
        ax.axvspan(*rng, color="C2", alpha=0.15, label=f"plan range {rng[0]:g}-{rng[1]:g} m")
        ax.scatter(t51[col], y, c=np.where(t51["pass"], "C0", "C3"), s=18, zorder=3)
        ax.set_xlabel(title)
        ax.set_xlim(0, 40)
        ax.grid(axis="x", alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    axes[0].set_yticks(y, lab, fontsize=7)
    axes[0].invert_yaxis()
    fig.suptitle("E04 (5-1): goalkeeper depth and gap to the last defender, per team and half")
    fig.tight_layout()
    fig.savefig(fig_dir / "E04-coords.png", dpi=130)
    plt.close(fig)
    paths.append(fig_dir / "E04-coords.png")

    # Figure 2: 5-2 per-half median distance at offset 0 and as applied, threshold line
    lab = [f"{r.match_id} H{r.period}" for r in t52.itertuples()]
    x = np.arange(len(t52))
    thr = float(t52["threshold_m"].iloc[0])
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - 0.2, t52["median_at0"], 0.4, color="C7", label="offset 0")
    ax.bar(x + 0.2, t52["median_applied"], 0.4, color="C0", label="applied offset")
    ax.axhline(thr, color="C3", ls="--", label=f"threshold {thr:g} m")
    for r, xi in zip(t52.itertuples(), x):
        if r.searched:
            ax.annotate(f"{r.offset_s:+.2f} s", (xi + 0.2, r.median_applied), ha="center",
                        va="bottom", fontsize=7)
    ax.set_xticks(x, lab, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("median passer distance (m)")
    ax.set_title("E04 (5-2): event start vs passer tracking position, per half")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "E04-sync.png", dpi=130)
    plt.close(fig)
    paths.append(fig_dir / "E04-sync.png")
    return paths


# ---------------------------------------------------------------------------
# 5-3 C validation (S07)
# ---------------------------------------------------------------------------
# Plan 5-3: behind-the-line passes, end point = ball position at the next event's frame
# (or, D-024, at the strict first touch: S53Options.endpoint_rule), label = next event's team is
# the attacking team, C(end point) under two parameter sets.
# Undecided choices are switches in S53Options (None -> NotImplementedError). obso switches
# (G-17, G-45, G-18, G-46) are passed through to obso unchanged (obso raises on None).
S53_OUTCOME_TYPES = tuple(C.V53_OUTCOME_EVENT_TYPES)       # plan 5-3
S53_EXCLUDE_TYPES = tuple(C.V53_EXCLUDE_EVENT_TYPES)       # plan 5-3
S53_OFFSIDE_TYPE = "GENERIC:Offside"                       # G-24 recommendation (exclusion)
S53_CALIB_BINS = 10                                        # brief: calibration curve, 10 bins
S53_SET_NAMES = ("main", "laurie")                         # main = Spearman MAP + GK x3 box only
S53_FRAME_TIE_TOL_S = 1e-6  # |dt_left - dt_right| below this counts as an exact tie (G-67)
CHECK_DIR_S07 = LF.CACHE_DIR / "check_s07"
S53_OUT_FINAL = C.DERIVED_DIR / "s07_c_validation"  # only after the switches are decided


@dataclass(frozen=True)
class S53Options:
    # G-23: pass population. 'open_play_all' = PASS without SetPieceType qualifier;
    #   'analysis_frame_conditions' = additionally the pass frame satisfies a caller-given
    #   3-3 condition mask (frame_cond_mask argument).
    s53_pass_population: str | None = None
    # G-24: next event. 'next_in_list' = first later event whose type is in the 5-3 list; an
    #   excluded type (FOUL_COMMITTED, GENERIC:Delete, GENERIC:Offside) met first -> excluded.
    #   'immediate_next' = the very next event; excluded type -> excluded; any other type not in
    #   the list (incl. Offside, BALL_OUT, ...) -> excluded as 'next_not_outcome_type'.
    s53_next_event: str | None = None
    # G-55: matched frame without ball_owning_team (LF.EVENT_MISSING_OWNER values).
    s53_missing_owner: str | None = None
    # G-67: equidistant frames: 'earlier' = previous frame; 'as_load_frames' = LF.nearest_frame.
    s53_frame_tie: str | None = None
    # NEW-S07-1: tracking frames checked for dead ball: 'pass_to_before_next' = [k_pass, k_next),
    #   'pass_to_next' = [k_pass, k_next].
    s53_dead_window: str | None = None
    # NEW-S07-2: defending team of the pass: 'tracking_non_owner' (3-2-3 event rule at the pass
    #   frame) or 'opponent_of_passer' (1 - pass event team). Attacking team = 1 - defending.
    s53_defending_team: str | None = None
    # NEW-S07-3: ball carrier row for obso.onside_mask (matters only with G-18 = True):
    #   'passer' = the pass event player; 'nearest_attacker' = attacker nearest the ball.
    s53_carrier: str | None = None
    # NEW-S07-4: log-loss probability clip eps (p -> [eps, 1 - eps]); C can be exactly 0 or 1
    #   with the Laurie shortcuts (G-17), which makes the unclipped log loss infinite.
    s53_logloss_clip: float | None = None
    # NEW-S07-5: calibration bins: 'equal_width' (0.1 wide on [0, 1]) or 'quantile' (deciles).
    s53_calib_bins: str | None = None
    # NEW-S07-6: equal log loss of the two sets: 'stop' (raise, ask) or 'keep_main'.
    s53_tie_rule: str | None = None
    # D-024 (G-68): pass end point. 'next_event_ball' = ball at the next event's frame (plan text);
    #   'strict_first_touch' = ball at the first frame after the pass where a player is within
    #   touch_radius_m of the ball AND the ball's speed or direction changes abruptly.
    endpoint_rule: str | None = None
    # D-024 thresholds (pending, measured in check_touch): |speed change| (m/s) and direction
    #   change (deg) at the frame; a frame counts when either reaches its threshold (>=).
    touch_speed_change_mps: float | None = None
    touch_angle_change_deg: float | None = None
    # D-024: 2 m, the plan's ball-carrier radius (3-3-3).
    touch_radius_m: float | None = C.BALL_CARRIER_RADIUS
    # NEW-S07-7: frames compared for the change at frame k: 'adjacent_frames' = SG velocity at
    #   k-1 vs k; 'sg_half_window' = SG velocity at k-3 vs k+3 (the two 7-frame windows meet at k).
    touch_compare: str | None = None
    # NEW-S07-8: frames right after the pass excluded from the touch search (0 = none; 3 = k <=
    #   k_pass + 3, where the 'sg_half_window' comparison still contains the kick itself).
    touch_skip_after_pass_frames: int | None = None


_S53_ALLOWED = {
    "s53_pass_population": ("open_play_all", "analysis_frame_conditions"),
    "s53_next_event": ("next_in_list", "immediate_next"),
    "s53_missing_owner": tuple(LF.EVENT_MISSING_OWNER),
    "s53_frame_tie": ("earlier", "as_load_frames"),
    "s53_dead_window": ("pass_to_before_next", "pass_to_next"),
    "s53_defending_team": ("tracking_non_owner", "opponent_of_passer"),
    "s53_carrier": ("passer", "nearest_attacker"),
    "s53_calib_bins": ("equal_width", "quantile"),
    "s53_tie_rule": ("stop", "keep_main"),
    "endpoint_rule": ("next_event_ball", "strict_first_touch"),
    "touch_compare": ("adjacent_frames", "sg_half_window"),
}
_S53_NUMERIC = ("s53_logloss_clip", "touch_speed_change_mps", "touch_angle_change_deg", "touch_radius_m")
S53_TOUCH_LAG = {"adjacent_frames": (1, 0), "sg_half_window": (C.SG_WINDOW // 2, C.SG_WINDOW // 2)}
_S53_PENDING_ID = {
    "s53_pass_population": "G-23", "s53_next_event": "G-24", "s53_missing_owner": "G-55",
    "s53_frame_tie": "G-67", "s53_dead_window": "NEW-S07-1", "s53_defending_team": "NEW-S07-2",
    "s53_carrier": "NEW-S07-3", "s53_logloss_clip": "NEW-S07-4", "s53_calib_bins": "NEW-S07-5",
    "s53_tie_rule": "NEW-S07-6", "endpoint_rule": "G-68", "touch_speed_change_mps": "D-024 thresholds",
    "touch_angle_change_deg": "D-024 thresholds", "touch_radius_m": "D-024", "touch_compare": "NEW-S07-7",
    "touch_skip_after_pass_frames": "NEW-S07-8",
}


def require53(opts: S53Options, name: str):
    val = getattr(opts, name)
    if val is None:
        raise NotImplementedError(
            f"{_S53_PENDING_ID[name]} pending: S53Options.{name} is undecided (user decision needed).")
    if name == "touch_skip_after_pass_frames":
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or val < 0:
            raise ValueError(f"S53Options.{name}={val!r} must be an int >= 0")
        return int(val)
    if name in _S53_NUMERIC:
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not np.isfinite(val):
            raise ValueError(f"S53Options.{name}={val!r} must be a finite number")
        if name == "s53_logloss_clip" and not 0 <= val < 0.5:
            raise ValueError(f"S53Options.s53_logloss_clip={val!r} must be in [0, 0.5)")
        if name != "s53_logloss_clip" and not val > 0:
            raise ValueError(f"S53Options.{name}={val!r} must be > 0")
        return float(val)
    if val not in _S53_ALLOWED[name]:
        raise ValueError(f"S53Options.{name}={val!r} not in {_S53_ALLOWED[name]}")
    return val


class S53TieUnresolved(RuntimeError):
    """Both sets have the same log loss and s53_tie_rule == 'stop'."""


# --- events -----------------------------------------------------------------
def event_kind(type_, name) -> str:
    """kloppy event_type, with generic events written 'GENERIC:<event_name>' (plan 5-3)."""
    t = str(type_)
    return f"GENERIC:{name}" if t.lower() == "generic" else t


def load_event_extras(mid: str, raw_dir: Path = C.RAW_IDSSE_DIR,
                      cache_dir: Path = LF.RAW_CACHE_DIR) -> pd.DataFrame:
    """Per event (same order as MatchData.events): SetPieceType qualifier and the
    TacklingGame raw_event['WinnerTeam'] mapped to the tracking team index (-1 if none).
    The cached MatchData.events has neither, so the event XML is read again with kloppy."""
    from kloppy import sportec

    meta_xml, _, ev_xml = LF._raw_files(mid, raw_dir)
    meta = json.loads((Path(cache_dir) / f"{mid}_meta.json").read_text())
    tid = {t["team_id"]: k for k, t in enumerate(meta["teams"])}
    ds = sportec.load_event(event_data=ev_xml, meta_data=meta_xml)
    rows = []
    for e in ds.events:
        sp = [q.value for q in (e.qualifiers or []) if type(q).__name__ == "SetPieceQualifier"]
        raw = e.raw_event if isinstance(e.raw_event, dict) else {}
        wt = raw.get("WinnerTeam")
        et = e.event_type.value if hasattr(e.event_type, "value") else str(e.event_type)
        rows.append(dict(kind=event_kind(et, e.event_name), period_raw=int(e.period.id),
                         set_piece=(str(sp[0].value if hasattr(sp[0], "value") else sp[0]) if sp else None),
                         winner_team=tid.get(wt, -1) if wt is not None else -1))
    return pd.DataFrame(rows)


def s53_events(md: LF.MatchData, extras: pd.DataFrame, fix_misassigned_period: bool) -> pd.DataFrame:
    """Events with kind, set_piece and outcome team, after the G-12b fix, stably sorted by
    (period, ts) so that 'next event' follows time order once misassigned events move."""
    ev = md.events.copy()
    if len(extras) != len(ev):
        raise ValueError(f"{md.mid}: extras {len(extras)} rows vs events {len(ev)}")
    kind = [event_kind(t, n) for t, n in zip(ev["type"], ev["name"])]
    if list(extras["kind"]) != kind or not (extras["period_raw"].to_numpy() == ev["period"].to_numpy()).all():
        raise ValueError(f"{md.mid}: extras are not aligned with the cached events")
    ev["kind"] = kind
    ev["set_piece"] = extras["set_piece"].to_numpy()
    ev["winner_team"] = extras["winner_team"].to_numpy()
    ev["orig_index"] = np.arange(len(ev))
    ev = LF.fix_event_periods(ev, md.ev_periods, bool(fix_misassigned_period))
    ev = ev.sort_values(["period", "ts", "orig_index"], kind="stable").reset_index(drop=True)
    # outcome team: TacklingGame -> WinnerTeam (S00 audit), otherwise the event team
    tg = ev["kind"] == "GENERIC:TacklingGame"
    ev["outcome_team"] = np.where(tg, ev["winner_team"], ev["team"]).astype(np.int64)
    return ev


def s53_nearest_frame(trk_period, trk_ts, period, ts, tie: str) -> np.ndarray:
    """Nearest tracking frame in the same period (-1 if none). tie='earlier' resolves an
    exact midpoint (within S53_FRAME_TIE_TOL_S) to the previous frame (G-67)."""
    if tie == "as_load_frames":
        return LF.nearest_frame(trk_period, trk_ts, period, ts)
    if tie != "earlier":
        raise ValueError(tie)
    period = np.asarray(period)
    ts = np.asarray(ts, dtype=np.float64)
    out = np.full(len(ts), -1, dtype=np.int64)
    for p in np.unique(period):
        fr = np.where(np.asarray(trk_period) == p)[0]
        if len(fr) == 0:
            continue
        tp = np.asarray(trk_ts)[fr]
        m = np.where(period == p)[0]
        j = np.clip(np.searchsorted(tp, ts[m]), 1, len(tp) - 1)
        dl, dr = ts[m] - tp[j - 1], tp[j] - ts[m]
        left = dl <= dr + S53_FRAME_TIE_TOL_S
        out[m] = fr[np.where(left, j - 1, j)]
    return out


def find_next_events(ev: pd.DataFrame, pass_rows, rule: str) -> list:
    """For each pass row: (next_row or -1, reason or None) under G-24 rule.
    Reasons: 'next_excluded_type', 'next_not_outcome_type', 'no_next_event',
    'next_other_period'."""
    kinds = ev["kind"].to_numpy()
    per = ev["period"].to_numpy()
    excl = set(S53_EXCLUDE_TYPES)
    outc = set(S53_OUTCOME_TYPES)
    out = []
    for i in pass_rows:
        j = i + 1
        res = (-1, "no_next_event")
        if rule == "immediate_next":
            if j < len(ev):
                k = kinds[j]
                if per[j] != per[i]:
                    res = (-1, "next_other_period")
                elif k in excl:
                    res = (-1, "next_excluded_type")
                elif k in outc:
                    res = (j, None)
                else:
                    res = (-1, "next_not_outcome_type")
        elif rule == "next_in_list":
            stop = excl | {S53_OFFSIDE_TYPE}
            while j < len(ev):
                if per[j] != per[i]:
                    res = (-1, "next_other_period")
                    break
                if kinds[j] in stop:
                    res = (-1, "next_excluded_type")
                    break
                if kinds[j] in outc:
                    res = (j, None)
                    break
                j += 1
        else:
            raise ValueError(rule)
        out.append(res)
    return out


def dead_between(alive, k_pass: int, k_next: int, window: str) -> bool:
    hi = k_next if window == "pass_to_before_next" else k_next + 1
    if window not in _S53_ALLOWED["s53_dead_window"]:
        raise ValueError(window)
    return bool((~np.asarray(alive[k_pass:hi], bool)).any())


def behind_line(end_x: float, line_x: float) -> bool:
    """Behind-the-line pass (plan 5-3): end point deeper than L, i.e. end x < L (rotated)."""
    return bool(end_x < line_x)


# --- D-024 strict first touch ------------------------------------------------
def ball_velocity(BX, BY, alive, period, frame_id, polyorder: int, fps: float = C.IDSSE_FPS):
    """Ball velocity by the load_frames SG rule (window 7, deriv 1, mode 'interp') per alive run
    (>= 7 frames) and per contiguous non-NaN ball segment; no speed cap (the 12 m/s cap is for
    players). Returns (VBX, VBY, seg) with seg = segment id (-1 where no velocity)."""
    from scipy.signal import savgol_filter

    BX = np.asarray(BX, dtype=np.float64)
    BY = np.asarray(BY, dtype=np.float64)
    VX = np.full(len(BX), np.nan)
    VY = np.full(len(BX), np.nan)
    seg_id = np.full(len(BX), -1, dtype=np.int64)
    kw = dict(window_length=C.SG_WINDOW, polyorder=int(polyorder), deriv=C.SG_DERIV,
              delta=1.0 / fps, mode="interp")
    sid = 0
    for s, e in LF.contiguous_runs(alive, period, frame_id):
        if e - s < C.MIN_SEGMENT_FRAMES:
            continue
        ok = np.isfinite(BX[s:e]) & np.isfinite(BY[s:e])
        idx = np.where(ok)[0]
        if len(idx) == 0:
            continue
        for seg in np.split(idx, np.where(np.diff(idx) != 1)[0] + 1):
            if len(seg) < C.MIN_SEGMENT_FRAMES:
                continue
            g = s + seg
            VX[g] = savgol_filter(BX[g], **kw)
            VY[g] = savgol_filter(BY[g], **kw)
            seg_id[g] = sid
            sid += 1
    return VX, VY, seg_id


def touch_changes(VBX, VBY, seg, compare: str):
    """Per frame k: (|speed change| m/s, direction change deg) between the ball velocity at
    k - a and k + b (S53_TOUCH_LAG[compare]); NaN when either end is missing, the two ends lie
    in different SG segments, or (direction only) either speed is 0."""
    if compare not in S53_TOUCH_LAG:
        raise ValueError(compare)
    a, b = S53_TOUCH_LAG[compare]
    VBX, VBY, seg = np.asarray(VBX, float), np.asarray(VBY, float), np.asarray(seg)
    n = len(VBX)
    ds = np.full(n, np.nan)
    da = np.full(n, np.nan)
    if n <= a + b:
        return ds, da
    k = np.arange(a, n - b)
    i0, i1 = k - a, k + b
    same = (seg[i0] >= 0) & (seg[i0] == seg[i1])
    s0, s1 = np.hypot(VBX[i0], VBY[i0]), np.hypot(VBX[i1], VBY[i1])
    dsp = np.abs(s1 - s0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cosang = (VBX[i0] * VBX[i1] + VBY[i0] * VBY[i1]) / (s0 * s1)
    ang = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
    ang = np.where((s0 > 0) & (s1 > 0), ang, np.nan)
    ds[k] = np.where(same, dsp, np.nan)
    da[k] = np.where(same, ang, np.nan)
    return ds, da


def first_touch(bx, by, px, py, k_pass: int, k_stop: int, passer: int, dspeed, dangle,
                radius: float, speed_thr: float, angle_thr: float, skip_after_pass: int = 0) -> dict:
    """D-024 end point: first k in (k_pass, k_stop] with a player within `radius` of the ball
    and (dspeed[k] >= speed_thr or dangle[k] >= angle_thr). The passer is ignored while still
    within `radius` right after the pass (initial run only; passer < 0 = unknown, no exclusion).
    px, py: (n, players). The touching player is the nearest eligible player within radius.
    skip_after_pass: frames k <= k_pass + skip_after_pass are not candidates (the passer's
    initial run is still tracked through them)."""
    px, py = np.asarray(px), np.asarray(py)
    passer_left = passer < 0
    for k in range(int(k_pass) + 1, int(k_stop) + 1):
        d = np.hypot(px[k] - bx[k], py[k] - by[k])
        d = np.where(np.isfinite(d), d, np.inf)
        if not passer_left:
            if d[passer] <= radius:
                d[passer] = np.inf
            else:
                passer_left = True
        if k <= k_pass + skip_after_pass or not (d <= radius).any():
            continue
        if (np.nan_to_num(dspeed[k], nan=-np.inf) >= speed_thr
                or np.nan_to_num(dangle[k], nan=-np.inf) >= angle_thr):
            return dict(k_end=k, player=int(np.argmin(d)), missing=False)
    return dict(k_end=-1, player=-1, missing=True)


def touch_stop_frame(alive, k_pass: int, k_next: int) -> int:
    """Last frame of the touch search: k_next, or the frame before the first dead frame."""
    dead = np.where(~np.asarray(alive[k_pass + 1:k_next + 1], bool))[0]
    return int(k_pass + dead[0]) if len(dead) else int(k_next)


# --- C at a point ------------------------------------------------------------
def ppcf_at_point(point, ball_xy, att_xy, att_v, def_xy, def_v, gk_index: int, carrier_index: int,
                  params, *, laurie_shortcuts=None, integration_start=None,
                  exempt_ball_carrier=None, ppcf_overflow=None) -> dict:
    """C at one point (not a cell centre), composed from obso's PPCF functions with the same
    inputs as obso.evaluate_gk_state: offside line with the actual GK, GK lambda x3 only in
    the box (params.gk_lambda_box_only), ball travel |r - B| / params.ball_speed."""
    cell = np.asarray(point, dtype=np.float64).reshape(1, 2)
    ball = np.asarray(ball_xy, dtype=np.float64)
    keep = O.onside_mask(att_xy, def_xy, ball, carrier_index, exempt_ball_carrier=exempt_ball_carrier)
    t_ball = np.hypot(cell[:, 0] - ball[0], cell[:, 1] - ball[1]) / params.ball_speed
    tti_att = O.time_to_intercept(cell, np.asarray(att_xy)[keep], np.asarray(att_v)[keep], params, "attacking")
    tti_def = O.time_to_intercept(cell, def_xy, def_v, params, "defending")
    lam = O.defender_lambdas(cell, tti_def.shape[1], gk_index, params)
    pa, pdf, nc = O.ppcf_from_tti(t_ball, tti_att, tti_def, lam, params,
                                  laurie_shortcuts=laurie_shortcuts, integration_start=integration_start,
                                  ppcf_overflow=ppcf_overflow)
    return dict(C=float(pa[0]), C_def=float(pdf[0]), not_converged=bool(nc[0]),
                n_offside=int((~keep).sum()))


def s53_param_sets() -> dict:
    """main = Spearman MAP; laurie = sigma_t, lambda, kappa from LaurieOnTracking only.
    Both keep the GK x3-in-box rule and every other parameter (plan 5-3)."""
    main = O.SPEARMAN_PARAMS
    laurie = dataclasses.replace(main, sigma_t=C.LOT_SIGMA_T, lambda_att=C.LOT_LAMBDA,
                                 kappa_def=C.LOT_KAPPA_DEF)
    assert main.gk_lambda_box_only and laurie.gk_lambda_box_only
    return {"main": main, "laurie": laurie}


# --- per match ---------------------------------------------------------------
def s53_match(md: LF.MatchData, extras: pd.DataFrame, fopts: LF.FrameOptions, opts: S53Options,
              sync_offsets: dict | None, obso_kw: dict, frame_cond_mask=None) -> pd.DataFrame:
    """One row per PASS event with the exclusion reason (None = used), label and C per set.

    sync_offsets: {(match_id, period): offset_s} from 5-2 (G-12/G-66); None raises.
    obso_kw: laurie_shortcuts (G-17), integration_start (G-45), exempt_ball_carrier (G-18),
    ppcf_overflow (G-46); obso raises on None values.
    """
    if sync_offsets is None:
        raise NotImplementedError("G-12/G-66 pending: s53_match(sync_offsets=...) (5-2 offset table)")
    population = require53(opts, "s53_pass_population")
    next_rule = require53(opts, "s53_next_event")
    missing_owner = require53(opts, "s53_missing_owner")
    tie = require53(opts, "s53_frame_tie")
    window = require53(opts, "s53_dead_window")
    def_rule = require53(opts, "s53_defending_team")
    carrier_rule = require53(opts, "s53_carrier")
    endpoint = require53(opts, "endpoint_rule")
    if endpoint == "strict_first_touch":
        t_radius = require53(opts, "touch_radius_m")
        t_speed = require53(opts, "touch_speed_change_mps")
        t_angle = require53(opts, "touch_angle_change_deg")
        t_cmp = require53(opts, "touch_compare")
        t_skip = require53(opts, "touch_skip_after_pass_frames")
    fix = LF.require(fopts, "fix_misassigned_period")
    rule = LF.require(fopts, "player_count_rule")
    polyorder = LF.require(fopts, "sg_polyorder")
    clip = LF.require(fopts, "speed_clip")
    if population == "analysis_frame_conditions" and frame_cond_mask is None:
        raise ValueError("analysis_frame_conditions needs frame_cond_mask (3-3 conditions per frame)")

    ev = s53_events(md, extras, fix)
    per = ev["period"].to_numpy()
    off = np.zeros(len(ev))
    for p in np.unique(per):
        key = (md.mid, int(p))
        if key not in sync_offsets:
            raise KeyError(f"sync_offsets has no entry for {key}")
        off[per == p] = float(sync_offsets[key])
    k_ev = s53_nearest_frame(md.period, md.ts, per, ev["ts"].to_numpy() + off, tie)

    gk = LF.identify_goalkeepers(md.team_of, md.positions, md.starting)
    flip, _ = LF.gk_flip_table(md.X, md.period, md.alive, gk)
    cards = LF.dismissals(ev) if rule == "red_card_adjusted" else []
    exp = LF.expected_counts(md.period, md.ts, cards, rule)
    gk_ok, cnt_ok = LF.missing_filter(md.X, md.team_of, gk, exp)
    runs = [r for r in LF.contiguous_runs(md.alive, md.period, md.frame_id)
            if r[1] - r[0] >= C.MIN_SEGMENT_FRAMES]
    VX, VY, _ = LF.sg_velocity(md.X, md.Y, runs, polyorder, clip, md.fps)
    pidx = {str(p): i for i, p in enumerate(md.pids)}
    sets = s53_param_sets()
    if endpoint == "strict_first_touch":
        VBX, VBY, bseg = ball_velocity(md.BX, md.BY, md.alive, md.period, md.frame_id, polyorder, md.fps)
        dspeed, dangle = touch_changes(VBX, VBY, bseg, t_cmp)

    is_pass = (ev["kind"] == "PASS").to_numpy()
    pass_rows = np.where(is_pass)[0]
    nxt = find_next_events(ev, pass_rows, next_rule)
    rows = []
    for i, (j, reason) in zip(pass_rows, nxt):
        r = dict(match_id=md.mid, event_row=int(i), orig_index=int(ev.at[i, "orig_index"]),
                 period=int(per[i]), ts=float(ev.at[i, "ts"]), pass_team=int(ev.at[i, "team"]),
                 set_piece=ev.at[i, "set_piece"] if isinstance(ev.at[i, "set_piece"], str) else None,
                 k_pass=int(k_ev[i]), next_row=int(j),
                 next_kind=ev.at[j, "kind"] if j >= 0 else None, k_next=int(k_ev[j]) if j >= 0 else -1,
                 reason=None, behind=False, label=np.nan, team_mismatch=False,
                 k_end=-1, t_end_s=np.nan, touch_missing=False, touch_pid=None, touch_team=-1,
                 outcome_team=int(ev.at[j, "outcome_team"]) if j >= 0 else -1,
                 touch_outcome_mismatch=False)
        rows.append(r)
        kp = r["k_pass"]
        if isinstance(r["set_piece"], str):
            r["reason"] = "set_piece"
            continue
        if kp < 0:
            r["reason"] = "no_pass_frame"
            continue
        if population == "analysis_frame_conditions" and not bool(frame_cond_mask[kp]):
            r["reason"] = "not_analysis_frame"
            continue
        if reason is not None:
            r["reason"] = reason
            continue
        kn = r["k_next"]
        if kn < kp:
            r["reason"] = "next_frame_before_pass"
            continue
        if dead_between(md.alive, kp, kn, window):
            r["reason"] = "dead_before_next"
            continue
        if not (gk_ok[kp] and cnt_ok[kp]):
            r["reason"] = "player_filter"
            continue
        if endpoint == "strict_first_touch":
            ft = first_touch(md.BX, md.BY, md.X, md.Y, kp, touch_stop_frame(md.alive, kp, kn),
                             pidx.get(str(ev.at[i, "pid"]), -1), dspeed, dangle, t_radius, t_speed, t_angle,
                             t_skip)
            if ft["missing"]:
                r["touch_missing"] = True
                r["reason"] = "no_touch_detected"
                continue
            ke = int(ft["k_end"])
            r.update(touch_pid=str(md.pids[ft["player"]]), touch_team=int(md.team_of[ft["player"]]))
            r["touch_outcome_mismatch"] = bool(r["outcome_team"] >= 0 and r["touch_team"] != r["outcome_team"])
        else:
            ke = kn
        r["k_end"] = ke
        r["t_end_s"] = float(md.ts[ke] - md.ts[kp])
        own = int(md.own[kp])
        if def_rule == "opponent_of_passer":
            dfn = 1 - r["pass_team"] if r["pass_team"] >= 0 else -1
        elif own >= 0:
            dfn = 1 - own
        elif missing_owner == "opponent_of_event_team" and r["pass_team"] >= 0:
            dfn = 1 - r["pass_team"]
        else:
            dfn = -1
        if dfn < 0:
            r["reason"] = "no_defending_team"
            continue
        att = 1 - dfn
        r["team_mismatch"] = bool(own >= 0 and own != r["pass_team"])
        f = bool(flip[(dfn, r["period"])])
        bx, by = LF.rotate_xy(md.BX[kp], md.BY[kp], f)
        ex, ey = LF.rotate_xy(md.BX[ke], md.BY[ke], f)
        if not np.isfinite([bx, by, ex, ey]).all():
            r["reason"] = "ball_missing"
            continue
        X, Y = LF.rotate_xy(md.X[kp], md.Y[kp], f)
        vx, vy = LF.rotate_vel(VX[kp], VY[kp], f)
        present = np.isfinite(md.X[kp])
        a_idx = np.where(present & (md.team_of == att))[0]
        d_idx = np.where(present & (md.team_of == dfn))[0]
        field = d_idx[d_idx != gk[dfn]]
        line = float(np.min(X[field]))
        r.update(ball_x=float(bx), ball_y=float(by), end_x=float(ex), end_y=float(ey), L=line)
        r["behind"] = behind_line(float(ex), line)
        if not r["behind"]:
            r["reason"] = "not_behind_line"
            continue
        if not np.isfinite(np.r_[vx[a_idx], vy[a_idx], vx[d_idx], vy[d_idx]]).all():
            r["reason"] = "velocity_missing"
            continue
        if carrier_rule == "passer":
            c = pidx.get(str(ev.at[i, "pid"]), -1)
            hit = np.where(a_idx == c)[0]
            if len(hit) != 1:
                r["reason"] = "carrier_missing"
                continue
            ci = int(hit[0])
        else:
            ci = int(np.argmin(np.hypot(X[a_idx] - bx, Y[a_idx] - by)))
        out_team = int(ev.at[r["next_row"], "outcome_team"])
        if out_team < 0:
            r["reason"] = "next_no_team"
            continue
        r["label"] = float(out_team == att)
        gki = int(np.where(d_idx == gk[dfn])[0][0])
        att_xy = np.c_[X[a_idx], Y[a_idx]]
        def_xy = np.c_[X[d_idx], Y[d_idx]]
        att_v, def_v = np.c_[vx[a_idx], vy[a_idx]], np.c_[vx[d_idx], vy[d_idx]]
        for name, prm in sets.items():
            res = ppcf_at_point((ex, ey), (bx, by), att_xy, att_v, def_xy, def_v, gki, ci, prm, **obso_kw)
            r[f"C_{name}"] = res["C"]
            r[f"Cdef_{name}"] = res["C_def"]
            r[f"nc_{name}"] = res["not_converged"]
        r["n_offside"] = res["n_offside"]
    return pd.DataFrame(rows)


# --- metrics -----------------------------------------------------------------
def auc_score(y, p) -> float:
    """Mann-Whitney AUC with average ranks for ties (NaN if one class is empty)."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = pd.Series(p).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def log_loss(y, p, eps: float) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    with np.errstate(divide="ignore", invalid="ignore"):
        ll = -(y * np.log(p) + (1.0 - y) * np.log1p(-p))
    ll = np.where((y == 1) & (p == 1.0) | (y == 0) & (p == 0.0), 0.0, ll)
    return float(np.mean(ll))


def calibration_table(y, p, mode: str, n_bins: int = S53_CALIB_BINS) -> pd.DataFrame:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    if mode == "equal_width":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif mode == "quantile":
        edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
    else:
        raise ValueError(mode)
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    rows = []
    for k in range(n_bins):
        m = b == k
        rows.append(dict(bin=k, lo=float(edges[k]), hi=float(edges[k + 1]), n=int(m.sum()),
                         mean_pred=float(p[m].mean()) if m.any() else np.nan,
                         obs_rate=float(y[m].mean()) if m.any() else np.nan))
    return pd.DataFrame(rows)


def s53_metrics(tab: pd.DataFrame, opts: S53Options) -> dict:
    eps = require53(opts, "s53_logloss_clip")
    calib = require53(opts, "s53_calib_bins")
    used = tab[tab["reason"].isna()]
    y = used["label"].to_numpy(float)
    out = dict(n=int(len(used)), n_pos=int((y == 1).sum()), sets={})
    for s in S53_SET_NAMES:
        p = used[f"C_{s}"].to_numpy(float)
        out["sets"][s] = dict(
            auc=auc_score(y, p), log_loss=log_loss(y, p, eps),
            n_p0=int((p == 0).sum()), n_p1=int((p == 1).sum()),
            n_not_converged=int(used[f"nc_{s}"].sum()), mean_pred=float(p.mean()) if len(p) else np.nan,
            calibration=calibration_table(y, p, calib))
    return out


def select_set(metrics: dict, opts: S53Options) -> str:
    """Set with the smaller log loss (plan 5-3; AUC is reported but never decides)."""
    tie = require53(opts, "s53_tie_rule")
    a, b = (metrics["sets"][s]["log_loss"] for s in S53_SET_NAMES)
    if a == b:
        if tie == "stop":
            raise S53TieUnresolved(f"equal log loss {a} for both sets (question needed)")
        return "main"
    return S53_SET_NAMES[0] if a < b else S53_SET_NAMES[1]


def s53_exclusion_counts(tab: pd.DataFrame) -> dict:
    return {str(k): int(v) for k, v in tab["reason"].fillna("used").value_counts().items()}


# --- run and persistence -------------------------------------------------------
def save_s53(per_pass: pd.DataFrame, metrics: dict, selected, opts: S53Options, fopts: LF.FrameOptions,
             obso_kw: dict, out_dir: Path = CHECK_DIR_S07) -> dict:
    """Per-pass CSV and a JSON summary. Default output is data/cache (undecided switches);
    use S53_OUT_FINAL only after every switch is decided."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pp = out_dir / "s53_passes.csv"
    per_pass.to_csv(pp, index=False)
    summ = dict(options=opts, frame_options=fopts, obso_kw=obso_kw, selected=selected,
                exclusions=s53_exclusion_counts(per_pass),
                metrics={k: v for k, v in metrics.items() if k != "sets"},
                sets={s: {k: v for k, v in m.items()} for s, m in metrics["sets"].items()})
    js = save_s05_json(summ, out_dir / "s53_summary.json")
    return dict(passes=pp, summary=js)


def run_s53(mids, fopts: LF.FrameOptions, opts: S53Options, sync_offsets: dict | None,
            obso_kw: dict, out_dir: Path = CHECK_DIR_S07, frame_cond_masks: dict | None = None) -> dict:
    """5-3 over matches, one at a time (per-match CSV kept for resuming)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for m in mids:
        part = out_dir / f"s53_{m}.csv"
        if part.exists():
            parts.append(pd.read_csv(part))
            continue
        md = LF.load_match(m)
        tab = s53_match(md, load_event_extras(m), fopts, opts, sync_offsets, obso_kw,
                        None if frame_cond_masks is None else frame_cond_masks[m])
        del md
        tab.to_csv(part, index=False)
        parts.append(tab)
    per_pass = pd.concat(parts, ignore_index=True)
    per_pass["reason"] = per_pass["reason"].where(per_pass["reason"].notna(), None)
    metrics = s53_metrics(per_pass, opts)
    selected = select_set(metrics, opts)
    paths = save_s53(per_pass, metrics, selected, opts, fopts, obso_kw, out_dir)
    return dict(per_pass=per_pass, metrics=metrics, selected=selected, paths=paths)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mids", nargs="*", default=list(C.IDSSE_MATCH_IDS))
    args = ap.parse_args(argv)
    from gk_sweeper import decided as D
    # decided values (decided.py); G-67 frame tie from EVENTS (D-048)
    res = run_s05(args.mids, D.frame_options(), D.s05_options(sync_frame_tie=D.EVENTS["frame_tie"]))
    export_s05_report(res, args.mids)


if __name__ == "__main__":
    main()
