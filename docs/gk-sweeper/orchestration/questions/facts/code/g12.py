"""G-12: event-tracking sync check (5-2) with ball and passer references."""
import sys
import numpy as np
from common import load, MIDS

OFFS = np.round(np.arange(-2.0, 2.0001, 0.04), 2)


def nearest(tsp, t):
    j = np.searchsorted(tsp, t)
    j = np.clip(j, 1, len(tsp) - 1)
    left = tsp[j - 1]; right = tsp[j]
    return np.where(np.abs(t - left) <= np.abs(right - t), j - 1, j)


def main(mid):
    z = load(mid)
    pidx = {p['pid']: i for i, p in enumerate(z['players'])}
    rows = []
    for p in (1, 2):
        fr = np.where(z['period'] == p)[0]
        tsp = z['ts'][fr]
        ev = [e for e in z['events'] if e['type'] == 'PASS' and e['period'] == p and not np.isnan(e['x'])]
        et = np.array([e['ts'] for e in ev])
        ex = np.array([e['x'] for e in ev]) * 105; ey = (np.array([e['y'] for e in ev]) - 0.5) * 68
        pi = np.array([pidx.get(e['pid'], -1) for e in ev])
        res = {}
        for ref in ('ball', 'player', 'ball_flip'):
            meds = []
            for o in OFFS:
                k = fr[nearest(tsp, et + o)]
                if ref == 'ball':
                    d = np.hypot(z['BX'][k] - ex, z['BY'][k] - ey)
                elif ref == 'ball_flip':
                    d = np.hypot(z['BX'][k] - (105 - ex), z['BY'][k] + ey)
                else:
                    ok = pi >= 0
                    d = np.full(len(k), np.nan)
                    d[ok] = np.hypot(z['X'][k[ok], pi[ok]] - ex[ok], z['Y'][k[ok], pi[ok]] - ey[ok])
                meds.append(np.nanmedian(d))
            meds = np.array(meds); b = int(np.nanargmin(meds))
            res[ref] = (meds[OFFS == 0][0], OFFS[b], meds[b])
        k0 = fr[nearest(tsp, et)]
        rows.append(dict(mid=mid, half=p, n_pass=len(ev), n_player_found=int((pi >= 0).sum()),
                         ball0=round(res['ball'][0], 2), ball_best_off=res['ball'][1], ball_best=round(res['ball'][2], 2),
                         pl0=round(res['player'][0], 2), pl_best_off=res['player'][1], pl_best=round(res['player'][2], 2),
                         flip0=round(res['ball_flip'][0], 1),
                         max_dt_match=round(float(np.max(np.abs(z['ts'][k0] - et))), 3),
                         ev_ts_range=(round(et.min(), 1), round(et.max(), 1)), trk_ts_range=(round(tsp[0], 1), round(tsp[-1], 1))))
        print(rows[-1], flush=True)


if __name__ == '__main__':
    for m in (sys.argv[1:] or MIDS):
        main(m)
