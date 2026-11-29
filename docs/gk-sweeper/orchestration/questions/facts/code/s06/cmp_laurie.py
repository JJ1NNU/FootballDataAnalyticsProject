import sys, importlib.util, numpy as np, time
spec = importlib.util.spec_from_file_location("mpc", sys.argv[1]); mpc = importlib.util.module_from_spec(spec); spec.loader.exec_module(mpc)
sys.path.insert(0, sys.argv[2]); sys.path.insert(0, sys.argv[3])
from gk_sweeper import obso
from test_obso import _random_frame
prm_l = mpc.default_model_params()
mine = obso.PPCFParams(0.45, 4.3, 1.0, gk_lambda_box_only=False)
worst = 0.0
for seed in range(10):
    fr = _random_frame(seed)
    def team(name, xy, v):
        d = {}
        for j in range(len(xy)):
            d[f"{name}_{j+1}_x"], d[f"{name}_{j+1}_y"] = xy[j]
            d[f"{name}_{j+1}_vx"], d[f"{name}_{j+1}_vy"] = v[j]
        return d
    att = mpc.initialise_players(team("Home", fr.att_xy, fr.att_v), "Home", prm_l, "99")
    dfn = mpc.initialise_players(team("Away", fr.def_xy, fr.def_v), "Away", prm_l, str(fr.gk_index + 1))
    cells, _ = obso.make_grid()
    t_ball = np.hypot(*(cells - fr.ball_xy).T) / 15.0
    ta = obso.time_to_intercept(cells, fr.att_xy, fr.att_v, mine)
    td = obso.time_to_intercept(cells, fr.def_xy, fr.def_v, mine)
    lam = obso.defender_lambdas(cells, 11, fr.gk_index, mine)
    pa, pd, nc = obso.ppcf_from_tti(t_ball, ta, td, lam, mine, laurie_shortcuts=True)
    for k in range(cells.shape[0]):
        ea, ed = mpc.calculate_pitch_control_at_target(cells[k], att, dfn, fr.ball_xy, prm_l)
        worst = max(worst, abs(ea - pa[k]), abs(ed - pd[k]))
print("frames 10 x cells", cells.shape[0], "max abs diff vs original Laurie:", worst)
