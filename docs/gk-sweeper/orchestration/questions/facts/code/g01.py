"""G-01: dismissals vs 3-2 #2 filter, and rough 3-3 analysis-frame counts."""
import sys
import numpy as np
from common import load, alive_runs, MIDS


def rotate(z):
    """Per team x half GK median rule (3-2 #3). Returns rotated player X,Y and ball BX,BY for frames
    where a defending team exists (own in {0,1}); defending team = 1 - own."""
    X, Y, BX, BY = z['X'].copy(), z['Y'].copy(), z['BX'].copy(), z['BY'].copy()
    own, per, alive = z['own'], z['period'], z['alive']
    flip = np.zeros(len(own), bool); meds = {}
    for t in (0, 1):
        g = z['gk'][t][0]
        for p in np.unique(per):
            m = (per == p) & alive
            med = np.nanmedian(z['X'][m, g]); meds[(t, int(p))] = med
            if med > 52.5:
                flip |= (per == p) & (own == 1 - t)
    X[flip] = 105 - X[flip]; Y[flip] = -Y[flip]; BX[flip] = 105 - BX[flip]; BY[flip] = -BY[flip]
    return X, Y, BX, BY, meds


def sequences_ok(z, runs, min_flick=5, wait=2.0):
    """Approximate 3-3 #2: frames >= 2 s after the start of the possession sequence."""
    own, ts = z['own'], z['ts']; ok = np.zeros(len(own), bool)
    for s, e in runs:
        o = own[s:e]
        cut = np.r_[0, np.where(o[1:] != o[:-1])[0] + 1, e - s]
        cur_team, cur_start = None, None
        for a, b in zip(cut[:-1], cut[1:]):
            team = o[a]
            if cur_team is None:
                cur_team, cur_start = team, s + a
            elif (b - a) < min_flick or team == cur_team:
                pass  # flicker absorbed / same team continues
            else:
                cur_team, cur_start = team, s + a
            idx = np.arange(s + a, s + b)
            ok[idx] = (ts[idx] - ts[cur_start]) >= wait
    return ok


def main(mid):
    z = load(mid)
    n = len(z['alive']); alive = z['alive']; per = z['period']; ts = z['ts']
    tm = z['team_of']
    present = ~np.isnan(z['X'])
    cnt = {t: present[:, tm == t].sum(1) for t in (0, 1)}
    gk_ok = present[:, z['gk'][0][0]] & present[:, z['gk'][1][0]]
    # dismissals from card events
    reds = [e for e in z['events'] if e['card'] and ('RED' in e['card'].upper())]
    yell = {}
    for e in z['events']:
        if e['card'] and 'YELLOW' in e['card'].upper() and 'SECOND' not in e['card'].upper():
            yell.setdefault(e['pid'], []).append(e)
    dbl = {k: v for k, v in yell.items() if len(v) > 1}
    exp = {t: np.full(n, 11) for t in (0, 1)}
    names = {p['pid']: (p['name'], p['team']) for p in z['players']}
    red_info = []
    for e in reds:
        t = e['team'] if e['team'] >= 0 else names[e['pid']][1]
        after = (per > e['period']) | ((per == e['period']) & (ts >= e['ts']))
        exp[t][after] -= 1
        red_info.append(f"{e['card']} P{e['period']} {e['ts']:.2f}s {names.get(e['pid'], ('?',))[0]} team{t}")
    fa = alive & (cnt[0] == 11) & (cnt[1] == 11) & gk_ok
    fb = alive & (cnt[0] == exp[0]) & (cnt[1] == exp[1]) & gk_ok
    # reasons for (a) failure in alive frames
    reasons = dict(a_fail=int(alive.sum() - fa.sum()), b_fail=int(alive.sum() - fb.sum()),
                   gk_missing=int((alive & ~gk_ok).sum()),
                   home_ne11=int((alive & (cnt[0] != 11)).sum()), away_ne11=int((alive & (cnt[1] != 11)).sum()),
                   home_ne_exp=int((alive & (cnt[0] != exp[0])).sum()), away_ne_exp=int((alive & (cnt[1] != exp[1])).sum()),
                   cnt_hist_home=dict(zip(*np.unique(cnt[0][alive], return_counts=True))),
                   cnt_hist_away=dict(zip(*np.unique(cnt[1][alive], return_counts=True))))
    X, Y, BX, BY, meds = rotate(z)
    own = z['own']
    d = np.hypot(X - BX[:, None], Y - BY[:, None])
    att_mask = (tm[None, :] == own[:, None])
    dmin_att = np.where(att_mask & present, d, np.inf).min(1)
    near = (own >= 0) & (dmin_att <= 2.0)
    bdist = np.hypot(BX, BY)
    far = bdist >= 30
    runs = alive_runs(z)
    seq = sequences_ok(z, runs)
    win = np.floor(ts + 1e-9).astype(int)

    def nwin(m):
        return len(set(zip(per[m].tolist(), win[m].tolist())))
    out = dict(mid=mid, total=n, alive=int(alive.sum()), pass_a=int(fa.sum()), pass_b=int(fb.sum()),
               reds=red_info, double_yellow=[(names[k][0], len(v)) for k, v in dbl.items()],
               own_minus1_alive=int((alive & (own < 0)).sum()))
    for lab, f in (('a', fa), ('b', fb)):
        m1 = f & near & far
        out[f'win_{lab}_noseq'] = nwin(m1)
        out[f'win_{lab}_seq'] = nwin(m1 & seq)
        out[f'frames_{lab}_noseq'] = int(m1.sum())
    out['gk_medians'] = {k: round(float(v), 1) for k, v in meds.items()}
    out['reasons'] = reasons
    out['period_ts0'] = [float(ts[per == p][0]) for p in np.unique(per)]
    print(out, flush=True)


if __name__ == '__main__':
    for m in (sys.argv[1:] or MIDS):
        main(m)
