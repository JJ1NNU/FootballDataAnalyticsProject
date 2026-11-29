"""S06 smoke: one J03WMX frame, all switch combinations. Reference only."""
import glob, itertools, sys, time, resource
import numpy as np
sys.path.insert(0, "/home/user/FootballDataAnalyticsProject/scripts")
from kloppy import sportec
from gk_sweeper import obso
from gk_sweeper.run_counterfactual import curve_metrics

d = "/home/user/FootballDataAnalyticsProject/data/raw/idsse/J03WMX/"
meta = glob.glob(d + "*matchinformation*")[0]; trk = glob.glob(d + "*positions*")[0]
t = time.time()
ds = sportec.load_tracking(meta_data=meta, raw_data=trk, limit=15000, coordinates="kloppy")
print("load s %.1f frames %d maxrss MB %.0f" % (time.time() - t, len(ds.frames),
      resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
teams = ds.metadata.teams
gk = {tm.team_id: [p for p in tm.players if p.starting_position is not None
                   and p.starting_position.name == "Goalkeeper"][0] for tm in teams}

def xy(c):
    return np.array([c.x * 105.0, (c.y - 0.5) * 68.0])

frames = [f for f in ds.frames if f.period.id == 1]
# defending direction per team (first half): GK median X > 52.5 -> rotate
flip = {}
for tm in teams:
    xs = [f.players_data[gk[tm.team_id]].coordinates.x * 105 for f in frames[::50]
          if gk[tm.team_id] in f.players_data and f.players_data[gk[tm.team_id]].coordinates]
    flip[tm.team_id] = np.median(xs) > 52.5

def team_arrays(f, tm, rot):
    ps = [p for p in tm.players if p in f.players_data and f.players_data[p].coordinates is not None]
    a = np.array([xy(f.players_data[p].coordinates) for p in ps])
    if rot:
        a = np.column_stack([105 - a[:, 0], -a[:, 1]])
    return ps, a

chosen = None
for i in range(1, len(frames)):
    f, fp = frames[i], frames[i - 1]
    if f.ball_state.value != "alive" or fp.ball_state.value != "alive" or f.ball_owning_team is None:
        continue
    att_tm = f.ball_owning_team
    def_tm = [tm for tm in teams if tm.team_id != att_tm.team_id][0]
    rot = flip[def_tm.team_id]
    pa, A = team_arrays(f, att_tm, rot); pd_, Dd = team_arrays(f, def_tm, rot)
    if len(pa) != 11 or len(pd_) != 11 or gk[def_tm.team_id] not in pd_:
        continue
    B = xy(f.ball_coordinates)
    if rot:
        B = np.array([105 - B[0], -B[1]])
    if np.hypot(*B) < 30:
        continue
    dist = np.hypot(*(A - B).T)
    if dist.min() > 2.0:
        continue
    pa0, A0 = team_arrays(fp, att_tm, rot); pd0, D0 = team_arrays(fp, def_tm, rot)
    if pa0 != pa or pd0 != pd_:
        continue
    if i < 2500:  # skip the opening minutes so the frame is not a kick-off sequence
        continue
    chosen = (i, f, obso.Frame(A, (A - A0) * 25, Dd, (Dd - D0) * 25,
                               gk_index=pd_.index(gk[def_tm.team_id]),
                               carrier_index=int(dist.argmin()), ball_xy=B))
    break
i, f, fr = chosen
print("frame idx", i, "t=%.2fs" % f.timestamp.total_seconds(), "B", fr.ball_xy.round(2),
      "|B| %.2f" % np.hypot(*fr.ball_xy), "GK", fr.def_xy[fr.gk_index].round(2))
print("def x sorted", np.sort(fr.def_xy[:, 0]).round(1))
print("att x sorted", np.sort(fr.att_xy[:, 0]).round(1))
del ds, frames

dist = lambda q: np.hypot(q[..., 0], q[..., 1])
ps = lambda q: 0.6 * np.exp(-dist(q) / 10)
xs = lambda q: 0.4 * np.exp(-dist(q) / 12)
xe = lambda q: 0.9 * np.exp(-dist(q) / 40)

res = {}
for sc, ex, bc, dm in itertools.product([True, False], [True, False], [True, False],
                                        ["projected", "observed"]):
    t = time.time()
    out = obso.counterfactual_curve(fr, ps, xs, xe, c=-0.7, s_w=0.3, b=0.25,
                                    laurie_shortcuts=sc,
                                    integration_start=None if sc else "ball_arrival",
                                    exempt_ball_carrier=ex, ball_cell_eval_at_B=bc, dobs_mode=dm)
    el = time.time() - t
    m = curve_metrics(out["depths"], out["O"], d_obs=out["d_obs_clipped"], O_obs=out["O_obs"])
    res[(sc, ex, bc, dm)] = (out, m)
    print(f"sc={sc!s:5} ex={ex!s:5} bc={bc!s:5} {dm:9} n_d={out['depths'].size} "
          f"t/depth={el / (out['depths'].size + 1):.3f}s d*={m['d_star']:.0f} d_hi={m['d_hi']:.0f} "
          f"d_lo={m['d_lo']:.0f} cR={m['censored_right']} O*={m['O_star']:.6f} dO={m['delta_O']:.2e} "
          f"R={m['R']:.3f} E={m['E']:.2e} nonconv={out['n_not_converged'].sum()} "
          f"offs={out['n_offside'].min()}-{out['n_offside'].max()}")

base = res[(True, True, True, "projected")][0]
print("depths", base["depths"].tolist())
print("O", np.array2string(base["O"], precision=6))
print("sum_TC", np.array2string(base["sum_TC"], precision=4))
print("mean_w", np.array2string(base["mean_w"], precision=4))
print("d_obs %.2f clipped %.2f O_obs proj %.6f obs %.6f" % (base["d_obs"], base["d_obs_clipped"],
      base["O_obs"], res[(True, True, True, "observed")][0]["O_obs"]))
def mx(a, b):
    return np.max(np.abs(res[a][0]["O"] - res[b][0]["O"]))
print("max|dO| G-17 shortcuts T vs F:", mx((True, True, True, "projected"), (False, True, True, "projected")))
print("max|dO| G-18 exempt T vs F:", mx((True, True, True, "projected"), (True, False, True, "projected")))
print("max|dO| G-19 ballcell T vs F:", mx((True, True, True, "projected"), (True, True, False, "projected")))
# NEW-1 integration start
o0 = obso.counterfactual_curve(fr, ps, xs, xe, c=-0.7, s_w=0.3, b=0.25, laurie_shortcuts=False,
                               integration_start="zero", exempt_ball_carrier=True,
                               ball_cell_eval_at_B=True, dobs_mode="projected")
print("max|dO| NEW-1 start ball_arrival vs zero:", np.max(np.abs(o0["O"] - res[(False, True, True, "projected")][0]["O"])))
# overshoot check on the real frame
prep = obso.prepare_frame(fr, ps, xs, xe, obso.SPEARMAN_PARAMS, ball_cell_eval_at_B=True)
for d in (1.0, 15.0):
    r = obso.evaluate_gk_state(fr, prep, obso.gk_position(fr.ball_xy, d), np.zeros(2), obso.SPEARMAN_PARAMS,
                               c=-0.7, s_w=0.3, b=0.25, laurie_shortcuts=True, exempt_ball_carrier=True,
                               return_maps=True)
    tot = r["C"] + r["C_def"]
    print(f"d={d}: PPCF att+def min {tot.min():.4f} max {tot.max():.4f} n>1 {(tot > 1 + 1e-9).sum()}")
print("maxrss MB %.0f" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
