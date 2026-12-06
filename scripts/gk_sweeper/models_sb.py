"""StatsBomb learned components: xG_set, xG_empty, p_shot (plan 4-3).

Design principle (plan 2): no learned component takes the goalkeeper position as an
input. The GK state enters only through the sample split (xG_set: normal position,
xG_empty: empty goal, M: in between; M is used for c / s_w in S04).

Choices the plan leaves open are switches in ``SBOptions``. Every switch defaults to
None, and a code path that needs a None switch raises NotImplementedError, so nothing
runs on an undecided setting.

    switch             question  values
    gam_smoothing      G-07      'default' | 'gridsearch'
    xg_empty_fit       G-08      'unpenalized' | 'sklearn_l2'
    xg_set_extrap      G-09      'clip_distance' | 'ray_intersection' | 'zero_beyond_rho' (D-042)
    pshot_rho_sample   G-44      'all_receipts' | 'attacking_half'
    pshot_extrap       G-48      'clip_distance' | 'ray_intersection' | 'zero_beyond_rho' (D-042)
    reverse_rules      G-10      'joint_xg_only'
    pshot_label_rule   G-11      'a' | 'b'

Coordinates after ``sb_to_goal_frame``: defended goal centre G = (0, 0), posts at
(0, +-3.66), the pitch extends to +x (plan 3-2-3, 4-3).
"""

from __future__ import annotations

import json
import pickle
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from scipy.special import expit

from .config import (
    CV_FOLDS,
    DERIVED_DIR,
    EXTRAP_PERCENTILE,
    GOAL_POST_Y,
    GRID_X_CENTERS,
    GRID_Y_CENTERS,
    PITCH_HALF_X,
    PITCH_LENGTH,
    PSHOT_LABEL_ACTIONS,
    PSHOT_SET_PIECE_PASS_TYPES,
    PSHOT_SKIP_ACTIONS,
    RAW_SB_EVENTS_DIR,
    RAW_SB_MATCHES_FILE,
    SB_MATCHES_CSV,
    SB_PITCH_LENGTH,
    SB_PITCH_WIDTH,
    SB_SHOTS_CSV,
    SEED,
    XG_EMPTY_GK_MIN_DIST,
    XG_FILTER_EXCLUDE_BODY_PART,
    XG_FILTER_GENDER,
    XG_FILTER_HAS_FREEZE,
    XG_FILTER_SHOT_TYPE,
    XG_SET_GK_MAX_DIST,
)

MODELS_DIR = DERIVED_DIR / "models"  # plan 8; GPU code reads from here
GAM_GRID_LAMBDAS = np.logspace(-3, 3, 11)  # G-07 'gridsearch' candidate (R1)
N_GAM_TERMS = 2  # s(dist) + s(angle)


def gam_lambda_grid() -> np.ndarray:
    """Diagonal lambda grid for G-07 'gridsearch': shape (11, 2), the same lambda for
    both smooth terms (R1 wording: 11 points). pygam uses the rows of a 2-D ndarray
    directly (no Cartesian product); a list of 1-D arrays would give 11**2 combos."""
    return np.column_stack([GAM_GRID_LAMBDAS] * N_GAM_TERMS)
PROB_CLIP = 1e-15  # numerical guard for log loss only

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
_ALLOWED = {
    "gam_smoothing": ("default", "gridsearch"),
    "xg_empty_fit": ("unpenalized", "sklearn_l2"),
    "xg_set_extrap": ("clip_distance", "ray_intersection", "zero_beyond_rho"),
    "pshot_rho_sample": ("all_receipts", "attacking_half"),
    "pshot_extrap": ("clip_distance", "ray_intersection", "zero_beyond_rho"),
    "reverse_rules": ("joint_xg_only",),
    "pshot_label_rule": ("a", "b"),
}


@dataclass(frozen=True)
class SBOptions:
    """Undecided choices (see module docstring). None = not decided yet."""

    gam_smoothing: str | None = None  # G-07, applies to xG_set and p_shot GAMs
    xg_empty_fit: str | None = None  # G-08
    xg_set_extrap: str | None = None  # G-09
    pshot_rho_sample: str | None = None  # G-44
    pshot_extrap: str | None = None  # G-48: how p_shot is "fixed at the boundary value"
    reverse_rules: str | None = None  # G-10 (sensitivity variant only)
    pshot_label_rule: str | None = None  # G-11

    def require(self, name: str) -> str:
        """Return the value of switch ``name``; raise if undecided or unknown."""
        value = getattr(self, name)
        if value is None:
            raise NotImplementedError(
                f"SBOptions.{name} is undecided (None); a user decision is required."
            )
        if value not in _ALLOWED[name]:
            raise NotImplementedError(f"SBOptions.{name}={value!r} is not implemented.")
        return value


# ---------------------------------------------------------------------------
# Geometry (plan 4-3)
# ---------------------------------------------------------------------------
def sb_to_goal_frame(x, y):
    """StatsBomb (120 x 80, attacking x=120) -> metres, defended goal at origin.

    x' = (120 - x) * 105 / 120, y' = (y - 40) * 68 / 80 (plan 4-3).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xp = (SB_PITCH_LENGTH - x) * PITCH_LENGTH / SB_PITCH_LENGTH
    yp = (y - SB_PITCH_WIDTH / 2.0) * 68.0 / SB_PITCH_WIDTH
    return xp, yp


def goal_distance(x, y):
    """|r - G| with G = (0, 0)."""
    return np.hypot(np.asarray(x, dtype=float), np.asarray(y, dtype=float))


def opening_angle(x, y):
    """Angle (rad) subtended at (x, y) by the posts (0, +-3.66).

    atan2(|cross|, dot) of the two post vectors; pi on the goal mouth, 0 on the goal
    line outside the posts.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ax, ay = -x, GOAL_POST_Y - y
    bx, by = -x, -GOAL_POST_Y - y
    cross = ax * by - ay * bx
    dot = ax * bx + ay * by
    return np.arctan2(np.abs(cross), dot)


def in_shot_triangle(px, py, sx, sy):
    """Closed test: point p inside triangle (shot s, post (0, +3.66), post (0, -3.66)).

    Points on an edge count as inside. The plan text does not state this; boundary
    inclusion is required to reproduce the plan's sample size 46,825. Sign-based, so
    orientation independent.
    """
    px, py, sx, sy = (np.asarray(a, dtype=float) for a in (px, py, sx, sy))
    q = GOAL_POST_Y

    def cr(ax, ay, bx, by, cx, cy):
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    d1 = cr(sx, sy, 0.0, q, px, py)
    d2 = cr(0.0, q, 0.0, -q, px, py)
    d3 = cr(0.0, -q, sx, sy, px, py)
    has_neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
    has_pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
    return ~(has_neg & has_pos)


# ---------------------------------------------------------------------------
# Shot samples (plan 4-3, 4-4)
# ---------------------------------------------------------------------------
def load_shots(shots_csv: Path = SB_SHOTS_CSV, matches_csv: Path = SB_MATCHES_CSV):
    """shots.csv joined with matches.csv ``gender``; adds goal-frame columns."""
    shots = pd.read_csv(shots_csv)
    matches = pd.read_csv(matches_csv, usecols=["match_id", "gender"])
    df = shots.merge(matches, on="match_id", how="left", validate="many_to_one")
    df["X"], df["Y"] = sb_to_goal_frame(df["x"], df["y"])
    df["GX"], df["GY"] = sb_to_goal_frame(df["gk_x"], df["gk_y"])
    df["dist"] = goal_distance(df["X"], df["Y"])
    df["angle"] = opening_angle(df["X"], df["Y"])
    df["gk_goal_dist"] = goal_distance(df["GX"], df["GY"])
    return df


def common_filter(df: pd.DataFrame) -> pd.DataFrame:
    """xG common filter (plan 4-3): male, freeze frame, open play, no header, GK coords."""
    keep = (
        (df["gender"] == XG_FILTER_GENDER)
        & (df["has_freeze"] == XG_FILTER_HAS_FREEZE)
        & (df["shot_type"] == XG_FILTER_SHOT_TYPE)
        & (df["body_part"] != XG_FILTER_EXCLUDE_BODY_PART)
        & df["gk_x"].notna()
        & df["gk_y"].notna()
    )
    return df.loc[keep].copy()


def split_samples(
    df: pd.DataFrame,
    set_radius: float = XG_SET_GK_MAX_DIST,
    empty_radius: float = XG_EMPTY_GK_MIN_DIST,
) -> pd.DataFrame:
    """Add boolean columns is_set / is_empty / is_mid to a common-filtered frame.

    is_set: GK inside the shot triangle and |GK - G| <= set_radius.
    is_empty: GK outside the triangle and |GK - G| >= empty_radius.
    is_mid (sample M): common filter minus set minus empty (plan 4-4).
    """
    out = df.copy()
    tri = in_shot_triangle(out["GX"], out["GY"], out["X"], out["Y"])
    out["gk_in_triangle"] = tri
    out["is_set"] = tri & (out["gk_goal_dist"] <= set_radius)
    out["is_empty"] = (~tri) & (out["gk_goal_dist"] >= empty_radius)
    out["is_mid"] = ~(out["is_set"] | out["is_empty"])
    return out


def sample_counts(df_split: pd.DataFrame) -> dict:
    return {
        "common": int(len(df_split)),
        "set": int(df_split["is_set"].sum()),
        "set_goals": int(df_split.loc[df_split["is_set"], "goal"].sum()),
        "empty": int(df_split["is_empty"].sum()),
        "empty_goals": int(df_split.loc[df_split["is_empty"], "goal"].sum()),
        "mid": int(df_split["is_mid"].sum()),
        "mid_goals": int(df_split.loc[df_split["is_mid"], "goal"].sum()),
    }


# ---------------------------------------------------------------------------
# p_shot labels (plan 4-3, G-11)
# ---------------------------------------------------------------------------
_DECIDE = frozenset(PSHOT_LABEL_ACTIONS)  # Pass, Shot, Dispossessed, Miscontrol
_SKIP_OWN = frozenset(a for a in PSHOT_SKIP_ACTIONS if a in ("Carry", "Dribble"))
_SKIP_OPP = frozenset(a for a in PSHOT_SKIP_ACTIONS if a in ("Pressure", "Duel"))
_TOUCH = _DECIDE | _SKIP_OWN  # ball events in the plan's lists; by another player -> 0
_SET_PIECES = frozenset(PSHOT_SET_PIECE_PASS_TYPES)
# G-11 (a): out-of-list events that end the scan with 0 (R1 G-11 text)
_A_OPP_END = frozenset({"Block", "Interception", "Clearance", "Goal Keeper", "Ball Recovery"})
_A_MATE_END = frozenset({"Ball Receipt*"})
_A_SELF_END = frozenset({"Foul Won"})


def label_receipt(events: list, i: int, rule: str) -> tuple[int, str]:
    """p_shot label of receipt ``events[i]`` and the reason string.

    Scan forward inside the same possession and period. Receiver's first
    Pass/Shot/Dispossessed/Miscontrol decides (Shot -> 1). Own Carry/Dribble and
    opponent Pressure/Duel are skipped. A listed ball event by another player -> 0.
    Possession/period/match end without a decision -> 0. Events outside the lists:
    rule 'b' -> 0; rule 'a' -> 0 for opponent Block/Interception/Clearance/
    Goal Keeper/Ball Recovery, teammate Ball Receipt*, own Foul Won; otherwise skip.
    """
    if rule not in _ALLOWED["pshot_label_rule"]:
        raise NotImplementedError(f"pshot_label_rule={rule!r}")
    r = events[i]
    pid, tid = r["player"]["id"], r["team"]["id"]
    poss, period = r["possession"], r["period"]
    for e in events[i + 1:]:
        if e["possession"] != poss or e["period"] != period:
            return 0, "possession_end"
        t = e["type"]["name"]
        if e.get("player", {}).get("id") == pid:
            who = "self"
        elif e.get("team", {}).get("id") == tid:
            who = "mate"
        else:
            who = "opp"
        if who == "self":
            if t in _DECIDE:
                return int(t == "Shot"), f"decide_{t}"
            if t in _SKIP_OWN:
                continue
        elif who == "opp" and t in _SKIP_OPP:
            continue
        if who != "self" and t in _TOUCH:
            return 0, f"other_touch_{who}_{t}"
        # event outside the plan's lists
        if rule == "b":
            return 0, f"oolist_{who}_{t}"
        if (
            (who == "opp" and t in _A_OPP_END)
            or (who == "mate" and t in _A_MATE_END)
            or (who == "self" and t in _A_SELF_END)
        ):
            return 0, f"oolist_{who}_{t}"
    return 0, "match_end"


def match_receipts(events: list, match_id, rules: Iterable[str]) -> tuple[list, dict]:
    """Eligible receipts of one match: successful Ball Receipt* whose related pass
    is not a set piece (plan 4-3). Returns (rows, counters)."""
    rules = tuple(rules)
    by_id = {e["id"]: e for e in events}
    rows, st = [], {"receipt": 0, "success": 0, "no_pass": 0, "setpiece": 0, "noloc": 0}
    for i, e in enumerate(events):
        if e["type"]["name"] != "Ball Receipt*":
            continue
        st["receipt"] += 1
        if e.get("ball_receipt", {}).get("outcome"):
            continue  # outcome present = Incomplete
        st["success"] += 1
        passes = [
            by_id[k] for k in e.get("related_events", [])
            if k in by_id and by_id[k]["type"]["name"] == "Pass"
        ]
        if not passes:
            st["no_pass"] += 1
            continue
        if passes[0]["pass"].get("type", {}).get("name") in _SET_PIECES:
            st["setpiece"] += 1
            continue
        if "location" not in e:
            st["noloc"] += 1
            continue
        row = {"match_id": match_id, "sx": e["location"][0], "sy": e["location"][1]}
        for rule in rules:
            row[f"y_{rule}"], row[f"reason_{rule}"] = label_receipt(events, i, rule)
        rows.append(row)
    return rows, st


def pshot_match_ids(matches_file: Path = RAW_SB_MATCHES_FILE) -> list:
    with open(matches_file) as fh:
        return sorted(int(m["match_id"]) for m in json.load(fh))


def build_receipts(
    rules: Iterable[str],
    events_dir: Path = RAW_SB_EVENTS_DIR,
    match_ids: Iterable | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Stream event files one match at a time (memory) and label receipts."""
    rules = tuple(rules)
    for rule in rules:
        if rule not in _ALLOWED["pshot_label_rule"]:
            raise NotImplementedError(f"pshot_label_rule={rule!r}")
    if match_ids is None:
        match_ids = pshot_match_ids()
    rows, total = [], {}
    for mid in match_ids:
        with open(Path(events_dir) / f"{mid}.json") as fh:
            events = json.load(fh)
        r, st = match_receipts(events, mid, rules)
        del events
        rows.extend(r)
        for k, v in st.items():
            total[k] = total.get(k, 0) + v
    df = pd.DataFrame(rows)
    df["X"], df["Y"] = sb_to_goal_frame(df["sx"], df["sy"])
    df["dist"] = goal_distance(df["X"], df["Y"])
    df["angle"] = opening_angle(df["X"], df["Y"])
    return df, total


# ---------------------------------------------------------------------------
# Model fitting
# ---------------------------------------------------------------------------
def _check_gam_converged(gam) -> None:
    diffs = getattr(gam, "logs_", {}).get("diffs", [])
    if not diffs or not diffs[-1] < gam.tol:
        raise RuntimeError("pygam PIRLS did not converge (plan has no remedy: stop).")


def fit_gam(X: np.ndarray, y: np.ndarray, smoothing: str):
    """Logistic GAM s(dist) + s(angle) (plan 4-3). ``smoothing`` = G-07 value."""
    from pygam import LogisticGAM, s

    gam = LogisticGAM(s(0) + s(1))
    if smoothing == "default":
        gam.fit(X, y)
    elif smoothing == "gridsearch":
        # explicit diagonal grid (11 candidates), see gam_lambda_grid()
        gam.gridsearch(X, y, lam=gam_lambda_grid(), objective="UBRE", progress=False)
    else:
        raise NotImplementedError(f"gam_smoothing={smoothing!r}")
    _check_gam_converged(gam)
    return gam


def fit_xg_empty(dist: np.ndarray, y: np.ndarray, method: str) -> tuple[float, float]:
    """logit P(goal) = a + b * dist (plan 4-3). ``method`` = G-08 value."""
    dist = np.asarray(dist, dtype=float)
    y = np.asarray(y, dtype=float)
    if method == "unpenalized":
        import statsmodels.api as sm

        res = sm.Logit(y, sm.add_constant(dist)).fit(disp=0)
        if not res.mle_retvals["converged"]:
            raise RuntimeError("xG_empty Logit did not converge (plan has no remedy: stop).")
        return float(res.params[0]), float(res.params[1])
    if method == "sklearn_l2":
        from sklearn.linear_model import LogisticRegression

        lr = LogisticRegression().fit(dist[:, None], y)
        return float(lr.intercept_[0]), float(lr.coef_[0, 0])
    raise NotImplementedError(f"xg_empty_fit={method!r}")


def extrap_limit(dist: np.ndarray) -> float:
    """rho = 99th percentile of training distance (np.percentile, linear)."""
    return float(np.percentile(np.asarray(dist, dtype=float), EXTRAP_PERCENTILE))


@dataclass
class SBComponents:
    options: SBOptions
    xg_set_gam: object
    rho_set: float
    xg_empty_a: float
    xg_empty_b: float
    rho_empty: float
    pshot_gam: object | None = None
    rho_pshot: float | None = None
    info: dict = field(default_factory=dict)


def fit_xg_components(opts: SBOptions, shots_split: pd.DataFrame) -> SBComponents:
    """Fit xG_set (GAM) and xG_empty (logistic) on a split shot frame."""
    smoothing = opts.require("gam_smoothing")
    method = opts.require("xg_empty_fit")
    st = shots_split.loc[shots_split["is_set"]]
    em = shots_split.loc[shots_split["is_empty"]]
    gam = fit_gam(st[["dist", "angle"]].to_numpy(), st["goal"].to_numpy(), smoothing)
    a, b = fit_xg_empty(em["dist"].to_numpy(), em["goal"].to_numpy(), method)
    return SBComponents(
        options=opts,
        xg_set_gam=gam,
        rho_set=extrap_limit(st["dist"]),
        xg_empty_a=a,
        xg_empty_b=b,
        rho_empty=extrap_limit(em["dist"]),
        info={"counts": sample_counts(shots_split)},
    )


def pshot_rho(receipts: pd.DataFrame, sample: str) -> float:
    """G-44: rho_pshot from all receipts or from receipts in the attacking half."""
    if sample == "all_receipts":
        return extrap_limit(receipts["dist"])
    if sample == "attacking_half":
        return extrap_limit(receipts.loc[receipts["X"] < PITCH_HALF_X, "dist"])
    raise NotImplementedError(f"pshot_rho_sample={sample!r}")


def add_pshot(comp: SBComponents, receipts: pd.DataFrame) -> SBComponents:
    """Fit the p_shot GAM on labelled receipts (label column per G-11)."""
    opts = comp.options
    rule = opts.require("pshot_label_rule")
    smoothing = opts.require("gam_smoothing")
    sample = opts.require("pshot_rho_sample")
    y = receipts[f"y_{rule}"].to_numpy()
    comp.pshot_gam = fit_gam(receipts[["dist", "angle"]].to_numpy(), y, smoothing)
    comp.rho_pshot = pshot_rho(receipts, sample)
    comp.info["pshot"] = {"n": int(len(y)), "positives": int(y.sum()), "rate": float(y.mean())}
    return comp


# ---------------------------------------------------------------------------
# Prediction with extrapolation rules (plan 4-3, G-09, G-10, G-44, G-48)
# ---------------------------------------------------------------------------
def _gam_features(x, y, rho: float, rule: str):
    """(dist, angle) at which a GAM is evaluated, with "fixed at the boundary" beyond rho.

    'clip_distance': dist -> min(dist, rho), angle of the actual point.
    'ray_intersection': beyond rho, use the point rho * r / |r| (dist rho, its angle).
    'zero_beyond_rho': the actual point (the caller sets the value to 0 beyond rho, D-042).
    Inside rho all rules give the actual point; the first two are continuous at |r| = rho.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    d = goal_distance(x, y)
    out = d > rho
    if rule == "clip_distance":
        ang = opening_angle(x, y)
    elif rule == "ray_intersection":
        scale = np.where(out, rho / np.where(d > 0, d, 1.0), 1.0)
        ang = opening_angle(x * scale, y * scale)
    elif rule == "zero_beyond_rho":
        return d, opening_angle(x, y)
    else:
        raise NotImplementedError(f"extrapolation rule {rule!r}")
    return np.minimum(d, rho), ang


def _zero_beyond(p, x, y, rho: float, rule: str) -> np.ndarray:
    """D-042 'zero_beyond_rho': value 0 where |r - G| > rho; other rules unchanged."""
    if rule != "zero_beyond_rho":
        return p
    return np.where(goal_distance(x, y) > rho, 0.0, p)


def _predict_gam(gam, feats) -> np.ndarray:
    dd, aa = feats
    shape = dd.shape
    p = gam.predict_proba(np.column_stack([dd.ravel(), aa.ravel()]))
    return np.asarray(p, dtype=float).reshape(shape)


def _check_variant(opts: SBOptions, variant: str) -> None:
    if variant == "reverse":
        opts.require("reverse_rules")
    elif variant != "main":
        raise ValueError(f"variant must be 'main' or 'reverse', got {variant!r}")


def predict_xg_set(comp: SBComponents, x, y, variant: str = "main") -> np.ndarray:
    """xG_set(r). main: beyond rho_set per the G-09 rule (D-042: 0, 'zero_beyond_rho').
    reverse (G-10 'joint_xg_only'): beyond rho_set -> 0."""
    opts = comp.options
    _check_variant(opts, variant)
    rule = opts.require("xg_set_extrap")
    if variant == "reverse" and rule == "zero_beyond_rho":
        # G-10 reverse of the D-042 main rule is not defined (pending confirmation)
        raise NotImplementedError("G-10 pending: reverse xG_set under 'zero_beyond_rho' (D-042 conflict)")
    feats = _gam_features(x, y, comp.rho_set, rule)
    p = _zero_beyond(_predict_gam(comp.xg_set_gam, feats), x, y, comp.rho_set, rule)
    if variant == "reverse":
        p = np.where(goal_distance(x, y) > comp.rho_set, 0.0, p)
    return p


def predict_xg_empty(comp: SBComponents, x, y, variant: str = "main") -> np.ndarray:
    """xG_empty(r) = expit(a + b |r|). main: 0 beyond rho_empty.
    reverse (G-10 'joint_xg_only'): beyond rho_empty fixed at expit(a + b rho_empty)."""
    _check_variant(comp.options, variant)
    d = goal_distance(x, y)
    if variant == "main":
        return np.where(d > comp.rho_empty, 0.0, expit(comp.xg_empty_a + comp.xg_empty_b * d))
    return expit(comp.xg_empty_a + comp.xg_empty_b * np.minimum(d, comp.rho_empty))


def predict_pshot(comp: SBComponents, x, y, variant: str = "main") -> np.ndarray:
    """p_shot(r); beyond rho_pshot fixed at the boundary value (G-48 switch rule).
    G-10 'joint_xg_only' leaves p_shot unchanged in the reverse variant."""
    opts = comp.options
    _check_variant(opts, variant)
    if comp.pshot_gam is None:
        raise RuntimeError("p_shot model not fitted (call add_pshot).")
    rule = opts.require("pshot_extrap")
    p = _predict_gam(comp.pshot_gam, _gam_features(x, y, comp.rho_pshot, rule))
    return _zero_beyond(p, x, y, comp.rho_pshot, rule)


# ---------------------------------------------------------------------------
# Cross-validation (plan 4-3 validation)
# ---------------------------------------------------------------------------
def _metrics(y, p) -> tuple[float, float]:
    p = np.clip(np.asarray(p, dtype=float), PROB_CLIP, 1 - PROB_CLIP)
    y = np.asarray(y, dtype=float)
    ll = -np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))
    br = np.mean((p - y) ** 2)
    return float(ll), float(br)


def cv_folds(groups: np.ndarray, n: int) -> np.ndarray:
    """Match-level GroupKFold (5 folds, shuffle, seed 2026); fold index per row."""
    from sklearn.model_selection import GroupKFold

    gkf = GroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    fold = np.full(n, -1, dtype=int)
    for k, (_, te) in enumerate(gkf.split(np.zeros(n), np.zeros(n), groups)):
        fold[te] = k
    return fold


def cross_validate(
    fit_predict: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    reference: dict | None = None,
) -> pd.DataFrame:
    """Out-of-fold log loss and Brier (pooled, fold mean, fold SD).

    ``fit_predict(X_train, y_train, X_test) -> p_test``. ``reference`` maps a name to
    fixed probabilities (e.g. StatsBomb ``xg``) scored on the same folds.
    """
    y = np.asarray(y)
    fold = cv_folds(np.asarray(groups), len(y))
    oof = np.empty(len(y), dtype=float)
    for k in range(CV_FOLDS):
        tr, te = fold != k, fold == k
        oof[te] = fit_predict(X[tr], y[tr], X[te])
    preds = {"model": oof}
    preds.update(reference or {})
    rows = []
    for name, p in preds.items():
        per = np.array([_metrics(y[fold == k], np.asarray(p)[fold == k]) for k in range(CV_FOLDS)])
        ll, br = _metrics(y, p)
        rows.append({
            "name": name, "n": int(len(y)), "logloss_pooled": ll, "brier_pooled": br,
            "logloss_fold_mean": per[:, 0].mean(), "logloss_fold_sd": per[:, 0].std(ddof=1),
            "brier_fold_mean": per[:, 1].mean(), "brier_fold_sd": per[:, 1].std(ddof=1),
        })
    return pd.DataFrame(rows)


def cv_xg_set(opts: SBOptions, shots_split: pd.DataFrame) -> pd.DataFrame:
    smoothing = opts.require("gam_smoothing")
    st = shots_split.loc[shots_split["is_set"]]

    def fp(Xtr, ytr, Xte):
        return fit_gam(Xtr, ytr, smoothing).predict_proba(Xte)

    return cross_validate(
        fp, st[["dist", "angle"]].to_numpy(), st["goal"].to_numpy(), st["match_id"].to_numpy(),
        reference={"statsbomb_xg": st["xg"].to_numpy()},
    )


def cv_xg_empty(opts: SBOptions, shots_split: pd.DataFrame) -> pd.DataFrame:
    method = opts.require("xg_empty_fit")
    em = shots_split.loc[shots_split["is_empty"]]

    def fp(Xtr, ytr, Xte):
        a, b = fit_xg_empty(Xtr[:, 0], ytr, method)
        return expit(a + b * Xte[:, 0])

    return cross_validate(
        fp, em[["dist"]].to_numpy(), em["goal"].to_numpy(), em["match_id"].to_numpy(),
        reference={"statsbomb_xg": em["xg"].to_numpy()},
    )


def cv_pshot(opts: SBOptions, receipts: pd.DataFrame) -> pd.DataFrame:
    """p_shot has no StatsBomb counterpart; model metrics only."""
    smoothing = opts.require("gam_smoothing")
    rule = opts.require("pshot_label_rule")

    def fp(Xtr, ytr, Xte):
        return fit_gam(Xtr, ytr, smoothing).predict_proba(Xte)

    return cross_validate(
        fp, receipts[["dist", "angle"]].to_numpy(), receipts[f"y_{rule}"].to_numpy(),
        receipts["match_id"].to_numpy(),
    )


# ---------------------------------------------------------------------------
# Persistence: pickle + GPU lookup table (npz)
# ---------------------------------------------------------------------------
def build_lookup(comp: SBComponents, include_reverse: bool = True) -> dict:
    """Values at the plan 4-2 OBSO cell centres, arrays shaped (n_x=53, n_y=34).

    Ball-carrier position B (G-19) is not a cell centre: evaluate it on CPU with
    ``predict_*`` and pass it per frame; xG_empty can also be computed on GPU from
    the stored (a, b, rho_empty).
    """
    xc = np.asarray(GRID_X_CENTERS, dtype=float)
    yc = np.asarray(GRID_Y_CENTERS, dtype=float)
    X, Y = np.meshgrid(xc, yc, indexing="ij")
    out = {
        "x_centers": xc, "y_centers": yc,
        "xg_set": predict_xg_set(comp, X, Y),
        "xg_empty": predict_xg_empty(comp, X, Y),
        "rho_set": np.float64(comp.rho_set),
        "rho_empty": np.float64(comp.rho_empty),
        "xg_empty_a": np.float64(comp.xg_empty_a),
        "xg_empty_b": np.float64(comp.xg_empty_b),
    }
    if comp.pshot_gam is not None:
        out["p_shot"] = predict_pshot(comp, X, Y)
        out["rho_pshot"] = np.float64(comp.rho_pshot)
    if include_reverse:
        out["xg_set_reverse"] = predict_xg_set(comp, X, Y, "reverse")
        out["xg_empty_reverse"] = predict_xg_empty(comp, X, Y, "reverse")
    return out


def save_components(comp: SBComponents, out_dir: Path = MODELS_DIR,
                    include_reverse: bool = True) -> dict:
    """Write sb_components.pkl, sb_lookup.npz and sb_options.json to ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "pickle": out_dir / "sb_components.pkl",
        "lookup": out_dir / "sb_lookup.npz",
        "options": out_dir / "sb_options.json",
    }
    with open(paths["pickle"], "wb") as fh:
        pickle.dump(comp, fh, protocol=pickle.HIGHEST_PROTOCOL)
    np.savez(paths["lookup"], **build_lookup(comp, include_reverse))
    with open(paths["options"], "w") as fh:
        json.dump({"options": asdict(comp.options), "info": comp.info}, fh, indent=1)
    return paths


def load_components(path: Path = MODELS_DIR / "sb_components.pkl") -> SBComponents:
    with open(path, "rb") as fh:
        return pickle.load(fh)


# ---------------------------------------------------------------------------
# End-to-end (run only after the switches are decided)
# ---------------------------------------------------------------------------
def fit_all(opts: SBOptions, receipts: pd.DataFrame | None = None) -> SBComponents:
    shots = split_samples(common_filter(load_shots()))
    comp = fit_xg_components(opts, shots)
    if receipts is None:
        receipts, st = build_receipts([opts.require("pshot_label_rule")])
        comp.info["receipt_counts"] = st
    return add_pshot(comp, receipts)


if __name__ == "__main__":  # pragma: no cover
    warnings.warn("Run fit_all(SBOptions(...)) after the S03 switches are decided.")
