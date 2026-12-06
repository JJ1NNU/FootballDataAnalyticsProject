"""Figures: representative scenes, RQ2 coefficients/maps, RQ3 distributions, validation tables (plan section 8).

Skeleton only (S01). Implementation follows the plan clause(s) above.

E01 (S02, plan 3-3/3-4): analysis-frame tables and figures, built directly from
frames.parquet and frames/<mid>_report.json. Deterministic (no randomness, fixed
bins, Agg backend, no timestamp metadata).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gk_sweeper import config as C

REPORT_DIR = C.REPO_ROOT / "docs" / "gk-sweeper" / "report"
TABLES_DIR = REPORT_DIR / "tables"
FIGURES_DIR = REPORT_DIR / "figures"

# plan 4-6 descriptive-statistics bins for |B| (30-45, 45-60, >=60 m)
B_BINS = (30.0, 45.0, 60.0, np.inf)
B_BIN_LABELS = ("30-45 m", "45-60 m", ">=60 m")

# exclusion steps in the order of plan 3-3 (keys of report.json 'funnel')
FUNNEL_STEPS = (
    "total", "not_alive", "gk_missing", "player_count_mismatch", "pass_step1",
    "seq_unassigned", "seq_warmup_lt2s", "no_attacker_within_2m", "carrier_is_defender",
    "ball_out_of_pitch_dropped", "ball_goal_lt30", "not_first_in_window", "selected",
)

# G-06 near-line variants stored by load_frames.near_line_variants (undecided, discussion only)
NEAR_LINE_COLS = (
    ("a", "n_near42_excl"), ("b", "n_near42_incl"), ("e", "n_nearL_incl"),
    ("e_excl", "n_nearL_excl"), ("d", "n_offside_border"), ("d_thr", "n_offside_border_thr"),
)


def _load_e01(derived: Path = C.DERIVED_DIR):
    df = pd.read_parquet(derived / "frames.parquet")
    reps = {m: json.loads((derived / "frames" / f"{m}_report.json").read_text())
            for m in C.IDSSE_MATCH_IDS}
    return df, reps


def e01_tables(derived: Path = C.DERIVED_DIR, out_dir: Path = TABLES_DIR) -> dict:
    """Write E01-matches.csv, E01-funnel.csv, E01-variables.csv, E01-near-line.csv."""
    df, reps = _load_e01(derived)
    out_dir.mkdir(parents=True, exist_ok=True)
    g = df.groupby("match_id")
    m = pd.DataFrame({
        "frames": g.size(),
        "sequences_selected": g["seq_uid"].nunique(),
        "sequences_total": pd.Series({k: r["n_sequences_total"] for k, r in reps.items()}),
        "frames_10men_def": g["n_def"].apply(lambda s: int((s == 10).sum())),
        "frames_10men_att": g["n_att"].apply(lambda s: int((s == 10).sum())),
        "B_median": g["B"].median().round(2),
        "L_median": g["L"].median().round(2),
        "pressure_rate": g["pressure"].mean().round(4),
        "d_obs_median": g["d_obs"].median().round(2),
        "seconds": pd.Series({k: r["seconds"] for k, r in reps.items()}),
    }).loc[list(C.IDSSE_MATCH_IDS)]
    tot = m.sum(numeric_only=True)
    tot["sequences_selected"] = df["seq_uid"].nunique()
    for c, s in (("B_median", "B"), ("L_median", "L"), ("d_obs_median", "d_obs")):
        tot[c] = round(float(df[s].median()), 2)
    tot["pressure_rate"] = round(float(df["pressure"].mean()), 4)
    m.loc["total"] = tot
    for c in ("frames", "sequences_selected", "sequences_total", "frames_10men_def", "frames_10men_att"):
        m[c] = m[c].astype(int)
    m.index.name = "match_id"
    m.to_csv(out_dir / "E01-matches.csv")

    f = pd.DataFrame({k: {s: r["funnel"][s] for s in FUNNEL_STEPS} for k, r in reps.items()})
    f["total"] = f.sum(axis=1)
    f.index.name = "step"
    f.to_csv(out_dir / "E01-funnel.csv")

    q = [0.05, 0.25, 0.5, 0.75, 0.95]
    rows = {}
    for c in ("B", "L", "press_dist", "d_obs", "lateral", "carrier_dist"):
        s = df[c]
        rows[c] = dict(n=len(s), mean=s.mean(), min=s.min(),
                       **{f"p{int(x * 100)}": s.quantile(x) for x in q}, max=s.max())
    v = pd.DataFrame(rows).T.round(3)
    v.index.name = "variable"
    v.to_csv(out_dir / "E01-variables.csv")

    nl = {}
    for tag, c in NEAR_LINE_COLS:
        s = df[c]
        nl[tag] = dict(column=c, mean=round(float(s.mean()), 3),
                       share_ge1=round(float((s > 0).mean()), 4),
                       **{f"n{k}": int((s == k).sum()) for k in range(8)})
    for tag, c in (("c", "carrier_near42"), ("carrier_in_band", "carrier_in_band")):
        nl[tag] = dict(column=c, mean=round(float(df[c].mean()), 4),
                       share_ge1=round(float(df[c].mean()), 4))
    n = pd.DataFrame(nl).T
    n.index.name = "variant"
    n.to_csv(out_dir / "E01-near-line.csv")
    return dict(matches=m, funnel=f, variables=v, near_line=n)


def _fig_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"svg.hashsalt": "2026", "font.size": 9})
    return plt


def fig_e01_b_l_hist(df: pd.DataFrame, path: Path) -> Path:
    """E01 figure 1: histograms of |B| and L (2 panels), 2 m bins."""
    plt = _fig_setup()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].hist(df["B"], bins=np.arange(30, 112, 2), color="#4c72b0", edgecolor="white")
    ax[0].axvline(df["B"].median(), color="k", ls="--", lw=1,
                  label=f"median {df['B'].median():.1f} m")
    ax[0].set_xlabel("|B|: ball distance to own goal (m)")
    ax[1].hist(df["L"], bins=np.arange(0, 80, 2), color="#55a868", edgecolor="white")
    ax[1].axvline(df["L"].median(), color="k", ls="--", lw=1,
                  label=f"median {df['L'].median():.1f} m")
    ax[1].set_xlabel("L: defensive line height (m from own goal line)")
    for a in ax:
        a.set_ylabel("frames")
        a.legend(frameon=False)
    fig.suptitle(f"Analysis frames (n = {len(df):,}, 7 matches)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, metadata={"Software": None})
    plt.close(fig)
    return path


def fig_e01_dobs_box(df: pd.DataFrame, path: Path) -> Path:
    """E01 figure 2: observed GK depth d_obs by |B| bin (plan 4-6 bins), box plot.
    Whiskers 1.5 IQR; outliers drawn; y axis cut at 60 m (the 4-1 grid cap) with the
    number of frames above it annotated."""
    plt = _fig_setup()
    b = pd.cut(df["B"], list(B_BINS), right=False, labels=list(B_BIN_LABELS))
    data = [df.loc[b == lab, "d_obs"].to_numpy() for lab in B_BIN_LABELS]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.boxplot(data, tick_labels=[f"{lab}\n(n = {len(d):,})" for lab, d in zip(B_BIN_LABELS, data)],
               flierprops=dict(marker=".", markersize=2, alpha=0.4))
    ax.set_ylim(0, 62)
    for i, d in enumerate(data, start=1):
        k = int((d > 60).sum())
        if k:
            ax.annotate(f"{k} frames > 60 m", (i, 60), ha="center", va="top", fontsize=8)
    ax.set_xlabel("|B| bin (ball distance to own goal)")
    ax.set_ylabel("d_obs: observed GK depth (m)")
    ax.set_title("Observed GK depth by ball distance")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, metadata={"Software": None})
    plt.close(fig)
    return path


def e01_all(derived: Path = C.DERIVED_DIR) -> None:
    """Build all E01 tables and figures."""
    df, _ = _load_e01(derived)
    e01_tables(derived)
    fig_e01_b_l_hist(df, FIGURES_DIR / "E01-B-L-hist.png")
    fig_e01_dobs_box(df, FIGURES_DIR / "E01-dobs-by-B.png")


if __name__ == "__main__":
    e01_all()
