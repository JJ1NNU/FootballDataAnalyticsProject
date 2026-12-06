"""Counterfactual GK depth grid and per-frame metrics (plan 4-1, 4-5).

``curve_metrics`` holds the plan 4-5 metric functions. The command-line driver below runs
obso_torch over frames: one process per device, ``--shard k/N`` takes the k-th (0-based)
contiguous block of the frame_uid-sorted frames, results are written per chunk and
finished chunks are skipped on re-run (resumable).

    python -m gk_sweeper.run_counterfactual --frames-dir DIR --lookup sb_lookup.npz \
        --out OUT --device cuda:0 --shard 0/2 --chunk-size 200 --c -0.7 --s-w 0.3 --b 0.25 \
        --laurie-shortcuts true --exempt-ball-carrier true --ball-cell-eval-at-B false \
        --dobs-mode projected --ppcf-overflow normalize_if_over_1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

from . import config as cfg


def curve_metrics(depths, O, *, d_obs=None, O_obs=None,
                  tie_rel: float = cfg.TIE_REL, delta: float = cfg.DELTA,
                  epsilon: float = cfg.EPSILON, r_floor: float = cfg.R_DENOM_FLOOR) -> dict:
    """Per-frame metrics from a curve O(d) on the grid D (plan 4-5).

    depths: increasing grid D (d_top = depths[-1]); O: O(d) on D.
    d_obs, O_obs: depth used for RQ3 and O evaluated there (optional). Which d_obs
    (raw or clipped to [1, d_max]) is passed is the caller's choice (pending G-33).
    Ties (D-039): depths with O(d) - min O < tie_rel * min O tie with the minimum and the
    smallest such d is d*; the minimising depth itself always qualifies (also if min O = 0).
    """
    d = np.asarray(depths, dtype=np.float64)
    o = np.asarray(O, dtype=np.float64)
    if d.ndim != 1 or d.size == 0 or d.shape != o.shape:
        raise ValueError("depths and O must be non-empty 1-D arrays of equal length")
    if np.any(np.diff(d) <= 0):
        raise ValueError("depths must be strictly increasing")
    o_min = float(o.min())
    tie = (o - o_min < tie_rel * o_min) | (o == o_min)
    i_star = int(np.flatnonzero(tie)[0])  # ties -> smallest d
    o_star = float(o[i_star])
    allow = max(delta * o_star, epsilon)
    ok = (o - o_star) <= allow
    i_hi = i_star
    while i_hi + 1 < d.size and ok[i_hi + 1]:
        i_hi += 1
    i_lo = i_star
    while i_lo - 1 >= 0 and ok[i_lo - 1]:
        i_lo -= 1
    if i_star == 0:
        shape = "min_at_lowest"
    elif i_star == d.size - 1:
        shape = "min_at_highest"
    else:
        shape = "interior"
    d_O = float(o.max() - o_min)
    out = {
        "d_star": float(d[i_star]),
        "d_hi": float(d[i_hi]),
        "d_lo": float(d[i_lo]),
        "d_top": float(d[-1]),
        "censored_right": bool(i_hi == d.size - 1),
        "censored_left": bool(d[i_lo] == cfg.DEPTH_GRID_START),
        "shape": shape,
        "O_star": o_star,
        "O_min": o_min,
        "delta_O": d_O,
        "R": d_O / max(o_min, r_floor),
        "delta_d": float("nan"),
        "E": float("nan"),
    }
    if d_obs is not None:
        out["delta_d"] = float(d_obs) - out["d_star"]
    if O_obs is not None:
        out["E"] = max(0.0, float(O_obs) - o_star)
    # TODO(G-21): "outside observed range" flag (d_obs 95th percentile per |B| x L bin)
    # is not implemented until the bin definition is decided.
    return out


# ---------------------------------------------------------------------------
# Command-line driver (S09): shards, chunks, resume, run metadata
# ---------------------------------------------------------------------------
CODE_FILES = ("obso.py", "obso_torch.py", "geometry.py", "config.py", "run_counterfactual.py")
_BOOL = {"true": True, "false": False}


def code_hash() -> str:
    """SHA-256 over the source files that determine the numbers."""
    h = hashlib.sha256()
    here = Path(__file__).resolve().parent
    for name in CODE_FILES:
        h.update(name.encode())
        h.update((here / name).read_bytes())
    return h.hexdigest()


def parse_shard(text: str) -> tuple[int, int]:
    """'k/N' with 0 <= k < N (0-based)."""
    try:
        k, n = (int(v) for v in text.split("/"))
    except ValueError:
        raise ValueError(f"--shard must look like k/N, got {text!r}") from None
    if n < 1 or not 0 <= k < n:
        raise ValueError(f"--shard {text}: need 0 <= k < N")
    return k, n


def shard_indices(uids, k: int, n: int) -> np.ndarray:
    """Positions (into ``uids``) of the k-th contiguous block after sorting by frame_uid."""
    uids = np.asarray(uids, dtype=str)
    if np.unique(uids).size != uids.size:
        raise ValueError("frame_uid values are not unique")
    order = np.argsort(uids, kind="stable")
    return np.array_split(order, n)[k]


def curves_table(frames, results, variant_names=()):
    """Long table: one row per (frame, grid depth) plus one 'obs' row per frame."""
    import pandas as pd

    rows = []
    for fr, r in zip(frames, results):
        uid = fr.meta.get("frame_uid", fr.meta.get("frame_id"))
        common = dict(frame_uid=str(uid), d_max=r["d_max"], d_top=r["d_top"],
                      d_obs=r["d_obs"], d_obs_clipped=r["d_obs_clipped"])
        for j, d in enumerate(r["depths"]):
            row = dict(common, kind="grid", d=float(d), O=r["O"][j], sum_TC=r["sum_TC"][j],
                       mean_w=r["mean_w"][j], n_not_converged=int(r["n_not_converged"][j]),
                       n_offside=int(r["n_offside"][j]),
                       n_fp64_recomputed=int(r["n_fp64_recomputed"][j]))
            for v in variant_names:
                row[f"O__{v}"] = r["variants"][v]["O"][j]
            rows.append(row)
        row = dict(common, kind="obs", d=float(r["d_obs_clipped"]), O=r["O_obs"],
                   sum_TC=r["sum_TC_obs"], mean_w=r["mean_w_obs"],
                   n_not_converged=int(r["n_not_converged_obs"]), n_offside=-1,
                   n_fp64_recomputed=int(r["n_fp64_recomputed_obs"]))
        for v in variant_names:
            row[f"O__{v}"] = r["variants"][v]["O_obs"]
        rows.append(row)
    return pd.DataFrame(rows)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Counterfactual GK curves (obso_torch), chunked and resumable.")
    p.add_argument("--frames-dir", required=True, type=Path,
                   help="directory with <mid>_frames.parquet (S02)")
    p.add_argument("--players-dir", type=Path, default=None,
                   help="directory with <mid>_players.npz (S02; default: --frames-dir)")
    p.add_argument("--matches", nargs="*", default=None, help="match ids (default: all found)")
    p.add_argument("--lookup", required=True, type=Path, help="sb_lookup.npz (S03)")
    p.add_argument("--sb-components", type=Path, default=None,
                   help="sb_components.pkl; needed for model values at B when --ball-cell-eval-at-B true")
    p.add_argument("--out", required=True, type=Path, help="output directory")
    p.add_argument("--device", default="cpu", help="cpu | cuda:0 | cuda:1")
    p.add_argument("--shard", default="0/1", help="k/N, 0-based k")
    p.add_argument("--chunk-size", type=int, default=200, help="frames per saved chunk")
    p.add_argument("--batch-size", type=int, default=16, help="frames per device batch")
    p.add_argument("--max-chunks", type=int, default=None,
                   help="stop after computing this many new chunks (session time limits)")
    p.add_argument("--params", choices=("spearman", "laurie"), default="spearman")
    p.add_argument("--c", type=float, required=True)
    p.add_argument("--s-w", type=float, required=True)
    p.add_argument("--b", type=float, required=True)
    p.add_argument("--step", type=int, default=cfg.DEPTH_GRID_STEP)
    p.add_argument("--laurie-shortcuts", choices=_BOOL, default=None)               # G-17
    p.add_argument("--integration-start", choices=("ball_arrival", "zero"), default=None)  # G-45
    p.add_argument("--exempt-ball-carrier", choices=_BOOL, default=None)            # G-18
    p.add_argument("--ball-cell-eval-at-B", choices=_BOOL, default=None)            # G-19
    p.add_argument("--dobs-mode", choices=("projected", "observed"), default=None)  # G-20
    p.add_argument("--ppcf-overflow", choices=("keep", "normalize_if_over_1"), default=None)  # G-46
    p.add_argument("--w-ball-speed-rule", choices=("same_as_ppcf", "fixed_15"), default=None)  # G-32
    p.add_argument("--variants", type=Path, default=None,
                   help="JSON list of cheap 5-6 variants (pending G-30/G-31; default none). "
                        "Model overrides name lookup keys, e.g. {\"name\": \"rev\", \"xg_set\": \"xg_set_reverse\"}")
    return p


def _opt(v):
    return None if v is None else _BOOL.get(v, v)


def _load_frames(frames_dir: Path, matches, players_dir: Path | None = None):
    from .obso_torch import load_match_frames

    if matches is None:
        matches = sorted(f.name[: -len("_frames.parquet")] for f in frames_dir.glob("*_frames.parquet"))
    if not matches:
        raise FileNotFoundError(f"no *_frames.parquet in {frames_dir}")
    frames = []
    for mid in matches:
        frames += load_match_frames(frames_dir / f"{mid}_frames.parquet",
                                    (players_dir or frames_dir) / f"{mid}_players.npz")
    return frames, list(matches)


def _models(lookup, frames, at_b, comp, override=None):
    """Model inputs for frames; ``override`` maps model name -> lookup key."""
    from .obso_torch import _GridModel, ball_eval_from_components, frame_models

    if override is None:
        if at_b and comp is None:
            raise ValueError("--ball-cell-eval-at-B true needs --sb-components")
        f = ball_eval_from_components(comp) if at_b else None
        return frame_models(lookup, frames, at_b, f)
    out = {}
    for name, key in override.items():
        if key not in lookup:
            raise ValueError(f"variant model key {key!r} not in lookup")
        if not at_b:
            out[name] = lookup[key]
        else:
            ev = ball_eval_from_components(comp, "reverse" if key.endswith("_reverse") else "main")
            out[name] = [_GridModel(lookup[key], ev(np.asarray(f.ball_xy, float))[name]) for f in frames]
    return out


def run(args) -> dict:
    """Compute the shard's missing chunks; returns a summary of this invocation."""
    import torch

    from . import obso, obso_torch

    k, n = parse_shard(args.shard)
    if args.chunk_size < 1:
        raise ValueError("--chunk-size must be >= 1")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    variants = json.loads(Path(args.variants).read_text()) if args.variants else []
    sw = dict(laurie_shortcuts=_opt(args.laurie_shortcuts), integration_start=args.integration_start,
              exempt_ball_carrier=_opt(args.exempt_ball_carrier),
              ball_cell_eval_at_B=_opt(args.ball_cell_eval_at_B), dobs_mode=args.dobs_mode,
              ppcf_overflow=args.ppcf_overflow, w_ball_speed_rule=args.w_ball_speed_rule)
    options = dict(sw, params=args.params, c=args.c, s_w=args.s_w, b=args.b, step=args.step,
                   chunk_size=args.chunk_size, n_shards=n, variants=variants,
                   lookup=str(args.lookup), frames_dir=str(args.frames_dir), matches=args.matches)
    opt_file = out / "options.json"
    if opt_file.exists():
        old = json.loads(opt_file.read_text())
        if old != json.loads(json.dumps(options)):
            raise ValueError(f"{opt_file} differs from the current options; use a new --out")
    else:
        opt_file.write_text(json.dumps(options, indent=1))

    params = obso.SPEARMAN_PARAMS if args.params == "spearman" else obso.LAURIE_PARAMS
    frames, matches = _load_frames(Path(args.frames_dir), args.matches,
                                   None if args.players_dir is None else Path(args.players_dir))
    uids = [f.meta["frame_uid"] for f in frames]
    mine = shard_indices(uids, k, n)
    chunks = [mine[i:i + args.chunk_size] for i in range(0, mine.size, args.chunk_size)]
    lookup = obso_torch.load_lookup(args.lookup)
    comp = None
    if args.sb_components is not None:
        from .models_sb import load_components
        comp = load_components(args.sb_components)
    at_b = sw["ball_cell_eval_at_B"]
    var_spec = [dict(name=v["name"], **{kk: vv for kk, vv in v.items()
                                        if kk != "name" and kk not in obso_torch._MODEL_KEYS})
                for v in variants]
    meta = dict(code_hash=code_hash(), options=options, shard=args.shard, device=args.device,
                batch_size=args.batch_size, torch=torch.__version__, host=socket.gethostname(),
                start=time.strftime("%Y-%m-%dT%H:%M:%S%z"), n_frames_shard=int(mine.size),
                n_chunks=len(chunks), computed=[], skipped=[])
    meta_file = out / f"meta_shard{k}of{n}.json"
    history = json.loads(meta_file.read_text()) if meta_file.exists() else {"runs": []}
    n_new = 0
    for j, idx in enumerate(chunks):
        dest = out / f"curves_shard{k}of{n}_chunk{j:05d}.parquet"
        if dest.exists():
            meta["skipped"].append(j)
            continue
        if args.max_chunks is not None and n_new >= args.max_chunks:
            break
        t0 = time.time()
        fr = [frames[i] for i in idx]
        models = _models(lookup, fr, at_b, comp)
        vs = []
        for v, spec in zip(variants, var_spec):
            ov = {m: v[m] for m in obso_torch._MODEL_KEYS if m in v}
            vs.append(dict(spec, **_models(lookup, fr, at_b, comp, ov)) if ov else spec)
        res = obso_torch.counterfactual_curves(
            fr, models["p_shot"], models["xg_set"], models["xg_empty"], c=args.c, s_w=args.s_w,
            b=args.b, params=params, step=args.step, device=args.device,
            batch_size=args.batch_size, variants=vs, **sw)
        df = curves_table(fr, res, [v["name"] for v in variants])
        df.insert(1, "chunk", j)
        tmp = dest.with_suffix(".parquet.tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, dest)
        meta["computed"].append({"chunk": j, "n_frames": len(fr), "seconds": round(time.time() - t0, 3),
                                 "n_not_converged": int(df["n_not_converged"].sum()),
                                 "n_fp64_recomputed": int(df["n_fp64_recomputed"].sum())})
        n_new += 1
    meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    meta["complete"] = all((out / f"curves_shard{k}of{n}_chunk{j:05d}.parquet").exists()
                           for j in range(len(chunks)))
    history["runs"].append(meta)
    meta_file.write_text(json.dumps(history, indent=1))
    return meta


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    meta = run(args)
    print(json.dumps({k: meta[k] for k in ("shard", "device", "n_chunks", "complete")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
