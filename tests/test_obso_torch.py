"""obso_torch.py (FP32) against the obso.py FP64 reference; CLI shards, chunks, resume.

Comparison criterion (plan 4-7, D-039): |dO| <= 1e-5 * |O_cpu| + 1e-12. The superseded
absolute criterion 1e-7 (D-021) is printed for information only (run with -s). The FP64
recomputation of near-threshold PPCF rows (D-041) is on by default.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from gk_sweeper import config as cfg  # noqa: E402
from gk_sweeper import obso, obso_torch as ot  # noqa: E402
from gk_sweeper import run_counterfactual as rc  # noqa: E402
from gk_sweeper.geometry import dist_to_A  # noqa: E402

REL, ABS_FLOOR = cfg.GPU_CPU_REL, cfg.GPU_CPU_ABS
OLD_ABS = 1e-7  # D-021, superseded by D-039; printed only
N_FRAMES = 20


def _fake_models():
    def dist(xy):
        return np.hypot(xy[..., 0], xy[..., 1])
    return (lambda xy: 0.6 * np.exp(-dist(xy) / 10),
            lambda xy: 0.4 * np.exp(-dist(xy) / 12),
            lambda xy: 0.9 * np.exp(-dist(xy) / 40))


def synth_frames(n=N_FRAMES, seed=2026):
    """Random frames with |B| >= 30; frame 3 has 10 defenders, frame 5 has 10 attackers."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        ball = np.array([rng.uniform(30, 104), rng.uniform(-33, 33)])
        if np.hypot(*ball) < 30:
            continue
        k = len(out)
        na = 10 if k == 5 else 11
        nd = 10 if k == 3 else 11
        att = np.column_stack([rng.uniform(5, 104, na), rng.uniform(-33, 33, na)])
        car = int(rng.integers(na))
        att[car] = ball + rng.uniform(-1.4, 1.4, 2)
        dfn = np.column_stack([rng.uniform(5, 70, nd), rng.uniform(-33, 33, nd)])
        g = int(rng.integers(nd))
        dfn[g] = [rng.uniform(0.5, 25), rng.uniform(-6, 6)]
        out.append(obso.Frame(att, rng.normal(0, 2.5, (na, 2)), dfn, rng.normal(0, 2.5, (nd, 2)),
                              gk_index=g, carrier_index=car, ball_xy=ball,
                              meta={"frame_id": f"S_{k:03d}", "frame_uid": f"S_{k:03d}"}))
    return out


COMBOS = {
    "LT_ET_BT_keep_proj": dict(laurie_shortcuts=True, exempt_ball_carrier=True,
                               ball_cell_eval_at_B=True, ppcf_overflow="keep", dobs_mode="projected"),
    "LT_EF_BF_norm_obs": dict(laurie_shortcuts=True, exempt_ball_carrier=False,
                              ball_cell_eval_at_B=False, ppcf_overflow="normalize_if_over_1",
                              dobs_mode="observed"),
    "LF_ET_BF_norm_proj": dict(laurie_shortcuts=False, integration_start="ball_arrival",
                               exempt_ball_carrier=True, ball_cell_eval_at_B=False,
                               ppcf_overflow="normalize_if_over_1", dobs_mode="projected"),
    "LF_EF_BT_keep_obs": dict(laurie_shortcuts=False, integration_start="ball_arrival",
                              exempt_ball_carrier=False, ball_cell_eval_at_B=True,
                              ppcf_overflow="keep", dobs_mode="observed"),
    "LF_zero_ET_BT_norm": dict(laurie_shortcuts=False, integration_start="zero",
                               exempt_ball_carrier=True, ball_cell_eval_at_B=True,
                               ppcf_overflow="normalize_if_over_1", dobs_mode="projected"),
    "laurie_set_allbox_LT": dict(laurie_shortcuts=True, exempt_ball_carrier=True,
                                 ball_cell_eval_at_B=True, ppcf_overflow="keep",
                                 dobs_mode="projected",
                                 params=obso.PPCFParams(cfg.LOT_SIGMA_T, cfg.LOT_LAMBDA,
                                                        cfg.LOT_KAPPA_DEF,
                                                        gk_lambda_box_only=False)),
}
# GK_TORCH_FAST=1: only two representative combinations (shortcuts on with the decided
# switches, and the shortcut-free 'zero' start that showed the most decision flips).
FAST_COMBOS = ("LT_ET_BT_keep_proj", "LF_zero_ET_BT_norm")
CHECK_COMBOS = (FAST_COMBOS if os.environ.get("GK_TORCH_FAST") == "1" else tuple(COMBOS))
SCORE = dict(c=-0.7, s_w=0.3, b=0.25)
METRIC_KEYS_EXACT = ("d_star", "d_hi", "d_lo", "d_top", "censored_right", "censored_left", "shape")
METRIC_KEYS_CONT = ("O_star", "O_min", "delta_O", "R", "delta_d", "E")


@pytest.fixture(scope="module")
def frames():
    return synth_frames()


@pytest.fixture(scope="module")
def computed(frames):
    ps, xs, xe = _fake_models()
    out = {}
    for name in CHECK_COMBOS:
        sw = COMBOS[name]
        ref = [obso.counterfactual_curve(f, ps, xs, xe, **SCORE, **sw) for f in frames]
        got = ot.counterfactual_curves(frames, ps, xs, xe, **SCORE, batch_size=7, **sw)
        out[name] = (ref, got)
    return out


def _err(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = np.abs(a - b)
    return d, d / np.maximum(np.abs(b), 1e-300)


@pytest.mark.parametrize("name", CHECK_COMBOS)
def test_matches_cpu_reference(computed, name):
    ref, got = computed[name]
    o_ref = np.concatenate([np.r_[r["O"], r["O_obs"]] for r in ref])
    o_got = np.concatenate([np.r_[g["O"], g["O_obs"]] for g in got])
    d, rel = _err(o_got, o_ref)
    tc_d, tc_rel = _err(np.concatenate([np.r_[g["sum_TC"], g["sum_TC_obs"]] for g in got]),
                        np.concatenate([np.r_[r["sum_TC"], r["sum_TC_obs"]] for r in ref]))
    mw_ref = np.concatenate([np.r_[r["mean_w"], r["mean_w_obs"]] for r in ref])
    mw_d, _ = _err(np.concatenate([np.r_[g["mean_w"], g["mean_w_obs"]] for g in got]), mw_ref)
    print(f"\n[{name}] n={o_ref.size} O range [{o_ref.min():.2e}, {o_ref.max():.2e}] "
          f"max|dO|={d.max():.3e} max rel={rel.max():.3e} "
          f"abs<=1e-7: {bool((d <= OLD_ABS).all())} rel<=1e-5: "
          f"{bool((d <= REL * np.abs(o_ref) + ABS_FLOOR).all())} | "
          f"sumTC max|d|={tc_d.max():.2e} rel={tc_rel.max():.2e} | mean_w max|d|={mw_d.max():.2e}")
    assert np.all(d <= REL * np.abs(o_ref) + ABS_FLOOR)
    assert np.all(tc_d <= REL * np.abs(np.concatenate(
        [np.r_[r["sum_TC"], r["sum_TC_obs"]] for r in ref])) + ABS_FLOOR)
    assert np.all(mw_d <= REL * np.abs(mw_ref) + ABS_FLOOR)
    for r, g in zip(ref, got):
        assert np.array_equal(r["depths"], g["depths"])
        assert np.array_equal(r["n_not_converged"], g["n_not_converged"])
        assert np.array_equal(r["n_offside"], g["n_offside"])
        assert r["n_not_converged_total"] == g["n_not_converged_total"]
        assert g["n_fp64_recomputed"].shape == g["O"].shape
        assert g["n_fp64_recomputed_total"] == g["n_fp64_recomputed"].sum() + g["n_fp64_recomputed_obs"]
        for k in ("d_max", "d_top", "d_obs", "d_obs_clipped"):
            assert r[k] == g[k]


@pytest.mark.parametrize("name", CHECK_COMBOS)
def test_curve_metrics_match(computed, name):
    ref, got = computed[name]
    worst = 0.0
    for r, g in zip(ref, got):
        mr = rc.curve_metrics(r["depths"], r["O"], d_obs=r["d_obs_clipped"], O_obs=r["O_obs"])
        mg = rc.curve_metrics(g["depths"], g["O"], d_obs=g["d_obs_clipped"], O_obs=g["O_obs"])
        for k in METRIC_KEYS_EXACT:
            assert mr[k] == mg[k], (k, mr[k], mg[k])
        for k in METRIC_KEYS_CONT:
            a, b = mg[k], mr[k]
            assert abs(a - b) <= REL * abs(b) + 1e-10, (k, a, b)
            if b:
                worst = max(worst, abs(a - b) / abs(b))
    print(f"\n[{name}] 4-5 metrics: discrete identical, max rel diff continuous {worst:.2e}")


def test_batch_size_does_not_change_results(frames):
    ps, xs, xe = _fake_models()
    sw = COMBOS["LT_ET_BT_keep_proj"]
    a = ot.counterfactual_curves(frames[:7], ps, xs, xe, **SCORE, batch_size=1, **sw)
    b = ot.counterfactual_curves(frames[:7], ps, xs, xe, **SCORE, batch_size=7, **sw)
    # Not bit-identical on CPU: vectorised kernels round SIMD body and scalar tail
    # elements differently (1 ulp in C), so only a tight tolerance is asserted. Chunked
    # runs are still reproducible because chunk composition is fixed (CLI test).
    for x, y in zip(a, b):
        assert np.allclose(x["O"], y["O"], rtol=1e-8, atol=0)
        assert x["O_obs"] == pytest.approx(y["O_obs"], rel=1e-8)


def test_variant_hook_reuses_C(frames):
    ps, xs, xe = _fake_models()
    sw = COMBOS["LF_ET_BF_norm_proj"]
    fr = frames[:3]
    var = [dict(name="c_plus", c=-0.4), dict(name="tau0_alpha2", tau=0.0, t_alpha=2.0),
           dict(name="xgset0", xg_set=np.zeros(obso.NX * obso.NY))]
    base = ot.counterfactual_curves(fr, ps, xs, xe, **SCORE, variants=var, **sw)
    alt_c = ot.counterfactual_curves(fr, ps, xs, xe, c=-0.4, s_w=0.3, b=0.25, **sw)
    alt_t = ot.counterfactual_curves(fr, ps, xs, xe, **SCORE, tau=0.0, t_alpha=2.0, **sw)
    for b0, ac, at in zip(base, alt_c, alt_t):
        assert np.array_equal(b0["variants"]["c_plus"]["O"], ac["O"])
        assert b0["variants"]["c_plus"]["O_obs"] == ac["O_obs"]
        assert np.array_equal(b0["variants"]["tau0_alpha2"]["O"], at["O"])
        assert np.all(b0["variants"]["xgset0"]["O"] <= b0["O"])
    with pytest.raises(ValueError, match="unsupported"):
        ot.counterfactual_curves(fr, ps, xs, xe, **SCORE, variants=[dict(name="x", sigma_t=1)], **sw)


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------
def test_dist_to_A_port():
    rng = np.random.default_rng(1)
    g = np.column_stack([rng.uniform(-2, 60, 4000), rng.uniform(-34, 34, 4000)])
    r = np.column_stack([rng.uniform(0, 105, 4000), rng.uniform(-34, 34, 4000)])
    r[:50, 0] = 0.0  # degenerate shot points on the goal line
    ref = dist_to_A(g, r)
    t = [torch.as_tensor(v, dtype=torch.float32) for v in (g[:, 0], g[:, 1], r[:, 0], r[:, 1])]
    got = ot.dist_to_A_torch(*t).numpy()
    # FP32 near-tangent segment clipping amplifies input rounding (~4e-6 m) ~30x.
    assert np.all(np.abs(got - ref) <= 1e-5 * ref + 2e-4)
    assert np.all(got[ref == 0] < 1e-5)


def test_w_port_zero_inside_monotone_and_floor():
    tn = torch.linspace(0, 20, 401, dtype=torch.float32)[:, None]
    ta = torch.tensor([[0.5, 2.0, 4.0, 30.0]], dtype=torch.float32)
    for c, s_w in [(-0.7, 0.3), (0.5, 0.05), (-2.0, 1.5), (-2.0, 0.05)]:
        w = ot.return_failure_prob_torch(tn, ta, c, s_w).numpy()
        ref = obso.return_failure_prob(tn.double().numpy(), ta.double().numpy(), c, s_w)
        assert np.all(w[0] == 0.0)
        assert np.all(np.diff(w, axis=0) >= 0) and np.all((w >= 0) & (w <= 1))
        assert np.max(np.abs(w - ref)) < 1e-6


# ---------------------------------------------------------------------------
# D-041: FP64 recomputation of near-threshold PPCF rows
# ---------------------------------------------------------------------------
def _rand_rows(n, seed, laurie_like=True):
    rng = np.random.default_rng(seed)
    t_ball = rng.uniform(0.0, 5.0, n)
    ta = rng.uniform(0.7, 12.0, (n, 11))
    td = rng.uniform(0.7, 12.0, (n, 11))
    ta[rng.random((n, 11)) < 0.1] = np.inf  # offside / absent
    lam = np.full((n, 11), obso.SPEARMAN_PARAMS.lambda_def)
    lam[: n // 2, 0] *= cfg.GK_LAMBDA_MULT
    return t_ball, ta, td, lam


@pytest.mark.parametrize("laurie,start", [(True, "ball_arrival"), (False, "ball_arrival"),
                                          (False, "zero")])
def test_ppcf_rows_fp64_equals_reference(laurie, start):
    """In FP64 the row integrator is the reference ppcf_from_tti (same decisions)."""
    prm = obso.SPEARMAN_PARAMS
    t_ball, ta, td, lam = _rand_rows(400, 5)
    pa, pd_, nc = obso.ppcf_from_tti(t_ball, ta, td,
                                      lam, prm, laurie_shortcuts=laurie,
                                      integration_start=None if laurie else start,
                                      ppcf_overflow="normalize_if_over_1")
    t0 = t_ball - prm.dt if start == "ball_arrival" else np.full(t_ball.shape, -prm.dt)
    ns = np.ceil((t_ball + prm.t_max - t0) / prm.dt).astype(np.int64)
    T = lambda x: torch.as_tensor(x, dtype=torch.float64)  # noqa: E731
    ga, gd, gnc, near = ot._ppcf_rows(T(t_ball), torch.as_tensor(ns), T(ta),
                                      torch.as_tensor(np.isfinite(ta)), T(td),
                                      torch.ones(td.shape, dtype=torch.bool), T(lam), prm,
                                      laurie, start, "normalize_if_over_1")
    assert np.allclose(ga.numpy(), pa, rtol=0, atol=1e-12)
    assert np.allclose(gd.numpy(), pd_, rtol=0, atol=1e-12)
    assert np.array_equal(gnc.numpy(), nc)
    assert near.dtype == torch.bool


def test_near_flags_shortcut_margin():
    """Rows within 1e-5 of the defence-wins shortcut are flagged, clear ones are not."""
    prm = obso.SPEARMAN_PARAMS
    n = 4
    t_ball = np.zeros(n)
    td = np.full((n, 2), 1.0)
    gap = np.array([5e-6, -5e-6, 1e-3, -1e-3])  # tmin_a - max(t_ball, tmin_d) - ttc_def
    ta = np.column_stack([1.0 + prm.ttc_def + gap, np.full(n, 30.0)])
    lam = np.full((n, 2), prm.lambda_def)
    ns = np.full(n, 300, dtype=np.int64)
    T = lambda x: torch.as_tensor(x, dtype=torch.float64)  # noqa: E731
    _, pdef, _, near = ot._ppcf_rows(T(t_ball), torch.as_tensor(ns), T(ta),
                                     torch.ones(ta.shape, dtype=torch.bool), T(td),
                                     torch.ones(td.shape, dtype=torch.bool), T(lam), prm,
                                     True, "ball_arrival", "keep")
    near = near.numpy()
    assert near[0] and near[1]
    assert not near[2]
    assert pdef.numpy()[0] == 1.0 and pdef.numpy()[2] == 1.0 and pdef.numpy()[3] < 1.0


def test_fp64_recompute_removes_cell_flips(frames, monkeypatch):
    """Per-cell C of the FP32 path with D-041 matches the FP64 reference to < 1e-5 in every
    cell (without it, convergence / shortcut flips give |dC| ~ 1e-3 in a few cells)."""
    ps, xs, xe = _fake_models()
    sw = COMBOS["LT_ET_BT_keep_proj"]
    fr = frames  # the flips (2 cells in 20 frames) occur in this set
    cap = []
    orig = ot._score

    def spy(C, fe, ctx, **kw):
        cap.append(C.clone())
        return orig(C, fe, ctx, **kw)
    monkeypatch.setattr(ot, "_score", spy)
    cells, _ = obso.make_grid()
    start = ot._validate_switches(obso.SPEARMAN_PARAMS, sw["laurie_shortcuts"], None,
                                  sw["exempt_ball_carrier"], sw["ball_cell_eval_at_B"],
                                  sw["dobs_mode"], sw["ppcf_overflow"], None)
    ref = []
    for k, f in enumerate(fr):
        hp = ot._host_prep(f, k, {"p_shot": ps, "xg_set": xs, "xg_empty": xe},
                           obso.SPEARMAN_PARAMS, start, sw["ball_cell_eval_at_B"],
                           sw["dobs_mode"], cfg.DEPTH_GRID_STEP, cells)
        prep = obso.prepare_frame(f, ps, xs, xe, obso.SPEARMAN_PARAMS,
                                  ball_cell_eval_at_B=sw["ball_cell_eval_at_B"])
        for xy, v in zip(hp.slot_xy, hp.slot_v):
            ref.append(obso.evaluate_gk_state(
                f, prep, xy, v, obso.SPEARMAN_PARAMS, **SCORE,
                laurie_shortcuts=sw["laurie_shortcuts"],
                exempt_ball_carrier=sw["exempt_ball_carrier"],
                ppcf_overflow=sw["ppcf_overflow"], return_maps=True)["C"])
    ref = np.array(ref)
    worst = {}
    for rec in (False, True):
        cap.clear()
        res = ot.counterfactual_curves(fr, ps, xs, xe, **SCORE, batch_size=len(fr),
                                       fp64_recompute=rec, **sw)
        worst[rec] = float(np.abs(cap[0].numpy().astype(np.float64) - ref).max())
        n = sum(r["n_fp64_recomputed_total"] for r in res)
        assert (n > 0) == rec
    print(f"\nmax per-cell |dC|: FP32 only {worst[False]:.2e}, with D-041 {worst[True]:.2e}")
    assert worst[True] < 1e-5


# ---------------------------------------------------------------------------
# Switches
# ---------------------------------------------------------------------------
BASE_SW = COMBOS["LT_ET_BT_keep_proj"]


@pytest.mark.parametrize("missing,gid", [("laurie_shortcuts", "G-17"),
                                         ("exempt_ball_carrier", "G-18"),
                                         ("ball_cell_eval_at_B", "G-19"),
                                         ("dobs_mode", "G-20"),
                                         ("ppcf_overflow", "G-46")])
def test_switch_none_raises(frames, missing, gid):
    ps, xs, xe = _fake_models()
    kw = dict(BASE_SW)
    kw[missing] = None
    with pytest.raises(NotImplementedError, match=gid):
        ot.counterfactual_curve(frames[0], ps, xs, xe, **SCORE, **kw)


def test_other_pending_switches_raise(frames):
    ps, xs, xe = _fake_models()
    kw = dict(BASE_SW, laurie_shortcuts=False)
    with pytest.raises(NotImplementedError, match="NEW-1"):  # G-45
        ot.counterfactual_curve(frames[0], ps, xs, xe, **SCORE, **kw)
    with pytest.raises(ValueError, match="G-22"):  # step 4 is decided (D-047), others invalid
        ot.counterfactual_curve(frames[0], ps, xs, xe, **SCORE, step=3, **BASE_SW)
    fast = obso.PPCFParams(cfg.PPCF_SIGMA_T, cfg.PPCF_LAMBDA_ATT, cfg.PPCF_KAPPA_DEF,
                           ball_speed=20.0)
    with pytest.raises(NotImplementedError, match="G-32"):
        ot.counterfactual_curve(frames[0], ps, xs, xe, **SCORE, params=fast, **BASE_SW)


def test_nan_velocity_raises_like_reference(frames):
    ps, xs, xe = _fake_models()
    fr = synth_frames(1, seed=9)[0]
    fr.att_v[2] = [np.nan, 0.0]
    with pytest.raises(ValueError, match=r"velocity for player row\(s\) \[2\].*S_000"):
        ot.counterfactual_curve(fr, ps, xs, xe, **SCORE, **BASE_SW)


def test_vram_estimate_monotone():
    a, b = ot.estimate_vram_bytes(1), ot.estimate_vram_bytes(128)
    assert 0 < a < b and b == pytest.approx(128 * a, rel=1e-6)
    assert ot.estimate_vram_bytes(128) < 12e9


# ---------------------------------------------------------------------------
# Adapters and CLI (synthetic S02 / S03 files)
# ---------------------------------------------------------------------------
def _write_match(dirpath, mid, frs):
    rows, arr = [], {k: [] for k in ("def_xy", "def_v", "def_pid", "att_xy", "att_v", "att_pid")}
    for i, f in enumerate(frs):
        g = f.gk_index
        order = np.r_[g, np.delete(np.arange(f.def_xy.shape[0]), g)]
        for side, xy, v, idx in (("def", f.def_xy, f.def_v, order),
                                 ("att", f.att_xy, f.att_v, np.arange(f.att_xy.shape[0]))):
            pxy, pv, pid = np.full((11, 2), np.nan), np.full((11, 2), np.nan), np.full(11, "", object)
            pxy[:idx.size], pv[:idx.size] = xy[idx], v[idx]
            pid[:idx.size] = [f"{side}{j}" for j in idx]
            arr[f"{side}_xy"].append(pxy)
            arr[f"{side}_v"].append(pv)
            arr[f"{side}_pid"].append(pid)
        rows.append(dict(frame_uid=f"{mid}_1_{i:04d}", match_id=mid, carrier_pid=f"att{f.carrier_index}",
                         gk_x=f.def_xy[g, 0], gk_y=f.def_xy[g, 1],
                         ball_x=f.ball_xy[0], ball_y=f.ball_xy[1]))
    df = pd.DataFrame(rows)
    df.to_parquet(dirpath / f"{mid}_frames.parquet", index=False)
    arrays = {k: (np.array(v, float) if not k.endswith("pid") else np.array(v, dtype=str))
              for k, v in arr.items()}
    arrays["frame_uid"] = df["frame_uid"].to_numpy(dtype=str)
    np.savez_compressed(dirpath / f"{mid}_players.npz", **arrays)


@pytest.fixture(scope="module")
def s02_dir(tmp_path_factory, frames):
    d = tmp_path_factory.mktemp("s02")
    _write_match(d, "MB", frames[4:7])
    _write_match(d, "MA", frames[:4])
    cells, _ = obso.make_grid()
    ps, xs, xe = _fake_models()
    X = cells[:, 0].reshape(obso.NX, obso.NY)
    Y = cells[:, 1].reshape(obso.NX, obso.NY)
    xy = np.stack([X, Y], axis=-1)
    np.savez(d / "sb_lookup.npz", x_centers=obso.GRID_X, y_centers=obso.GRID_Y,
             p_shot=ps(xy), xg_set=xs(xy), xg_empty=xe(xy), xg_set_reverse=np.zeros_like(X),
             rho_set=np.float64(34.0))
    return d


def test_adapter_frames_and_lookup(s02_dir, frames):
    fa = ot.load_match_frames(s02_dir / "MA_frames.parquet", s02_dir / "MA_players.npz")
    assert len(fa) == 4
    f3 = fa[3]  # 10 defenders: padded row dropped, GK first
    assert f3.def_xy.shape == (10, 2) and f3.gk_index == 0
    assert np.array_equal(f3.def_xy[0], frames[3].def_xy[frames[3].gk_index])
    assert np.array_equal(f3.att_xy[f3.carrier_index], frames[3].att_xy[frames[3].carrier_index])
    lk = ot.load_lookup(s02_dir / "sb_lookup.npz")
    ps, xs, xe = _fake_models()
    cells, _ = obso.make_grid()
    assert np.allclose(lk["p_shot"], ps(cells), rtol=0, atol=0)
    # G-19 True: grid values + per-frame value at B give the same inputs as the callables.
    ev = lambda b: {"p_shot": ps(b[None])[0], "xg_set": xs(b[None])[0], "xg_empty": xe(b[None])[0]}  # noqa: E731
    m = ot.frame_models(lk, fa, True, ev)
    sw = BASE_SW
    a = ot.counterfactual_curves(fa, m["p_shot"], m["xg_set"], m["xg_empty"], **SCORE, **sw)
    b = ot.counterfactual_curves(fa, ps, xs, xe, **SCORE, **sw)
    for x, y in zip(a, b):
        assert np.array_equal(x["O"], y["O"])
    # The reference consumes the same adapter objects.
    r = obso.counterfactual_curve(fa[0], m["p_shot"][0], m["xg_set"][0], m["xg_empty"][0],
                                  **SCORE, **sw)
    assert np.all(np.abs(r["O"] - a[0]["O"]) <= REL * np.abs(r["O"]) + ABS_FLOOR)


def _cli(s02_dir, out, *extra):
    return ["--frames-dir", str(s02_dir), "--lookup", str(s02_dir / "sb_lookup.npz"),
            "--out", str(out), "--c", "-0.7", "--s-w", "0.3", "--b", "0.25",
            "--laurie-shortcuts", "true", "--exempt-ball-carrier", "true",
            "--ball-cell-eval-at-B", "false", "--dobs-mode", "projected",
            "--ppcf-overflow", "keep", "--chunk-size", "2", "--batch-size", "3", *extra]


def _read(out):
    files = sorted(out.glob("curves_*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.drop(columns="chunk").sort_values(["frame_uid", "kind", "d"]).reset_index(drop=True)


def test_shards_disjoint_and_complete():
    uids = [f"M_{i:03d}" for i in np.random.default_rng(0).permutation(11)]
    parts = [rc.shard_indices(uids, k, 3) for k in range(3)]
    allp = np.concatenate(parts)
    assert sorted(allp.tolist()) == list(range(11))
    assert [np.asarray(uids)[p].tolist() for p in parts][0] == ["M_000", "M_001", "M_002", "M_003"]
    with pytest.raises(ValueError):
        rc.parse_shard("2/2")


def test_cli_shards_and_resume(s02_dir, tmp_path):
    full = tmp_path / "full"
    assert rc.main(_cli(s02_dir, full, "--shard", "0/1")) == 0
    ref = _read(full)
    assert ref["frame_uid"].nunique() == 7 and (ref["kind"] == "obs").sum() == 7

    sh = tmp_path / "sh"
    rc.main(_cli(s02_dir, sh, "--shard", "0/2"))
    rc.main(_cli(s02_dir, sh, "--shard", "1/2"))
    s0 = set(pd.concat([pd.read_parquet(f) for f in sh.glob("curves_shard0of2_*")])["frame_uid"])
    s1 = set(pd.concat([pd.read_parquet(f) for f in sh.glob("curves_shard1of2_*")])["frame_uid"])
    assert not (s0 & s1) and (s0 | s1) == set(ref["frame_uid"])
    pd.testing.assert_frame_equal(_read(sh), ref)

    # Interrupted run: one chunk, then resume; the result equals the uninterrupted run.
    rs = tmp_path / "resume"
    rc.main(_cli(s02_dir, rs, "--shard", "0/1", "--max-chunks", "1"))
    assert len(list(rs.glob("curves_*.parquet"))) == 1
    first = (rs / "curves_shard0of1_chunk00000.parquet").stat().st_mtime_ns
    rc.main(_cli(s02_dir, rs, "--shard", "0/1"))
    assert (rs / "curves_shard0of1_chunk00000.parquet").stat().st_mtime_ns == first  # skipped
    pd.testing.assert_frame_equal(_read(rs), ref)
    meta = json.loads((rs / "meta_shard0of1.json").read_text())
    assert len(meta["runs"]) == 2 and meta["runs"][1]["skipped"] == [0]
    assert meta["runs"][1]["complete"] and len(meta["runs"][0]["code_hash"]) == 64
    with pytest.raises(ValueError, match="differs"):
        rc.main(_cli(s02_dir, rs, "--shard", "0/1", "--chunk-size", "3"))


def test_cli_none_switch_raises(s02_dir, tmp_path):
    argv = _cli(s02_dir, tmp_path / "x")
    i = argv.index("--ppcf-overflow")
    del argv[i:i + 2]
    with pytest.raises(NotImplementedError, match="G-46"):
        rc.main(argv)


def test_cli_variants(s02_dir, tmp_path):
    vf = tmp_path / "v.json"
    vf.write_text(json.dumps([{"name": "c_plus", "c": -0.4},
                              {"name": "xg_set_rev", "xg_set": "xg_set_reverse"}]))
    out = tmp_path / "v"
    rc.main(_cli(s02_dir, out, "--variants", str(vf)))
    df = _read(out)
    assert {"O__c_plus", "O__xg_set_rev"} <= set(df.columns)
    assert np.all(df["O__xg_set_rev"] <= df["O"])
