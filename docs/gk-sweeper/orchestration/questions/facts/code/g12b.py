"""G-12 diagnostics: negative-ts events, alive-only subset, wider offset search, ball-passer distance."""
import numpy as np
from common import load, MIDS
from g12 import nearest

OFFS = np.round(np.arange(-10, 10.0001, 0.04), 2)
for mid in MIDS:
    z = load(mid)
    pidx = {p['pid']: i for i, p in enumerate(z['players'])}
    neg = [(e['type'], e['period'], e['ts']) for e in z['events'] if e['ts'] < 0]
    print(mid, 'negative-ts events:', neg)
    for p in (1, 2):
        fr = np.where(z['period'] == p)[0]; tsp = z['ts'][fr]
        ev = [e for e in z['events'] if e['type'] == 'PASS' and e['period'] == p and e['ts'] >= 0]
        et = np.array([e['ts'] for e in ev]); ex = np.array([e['x'] for e in ev]) * 105
        ey = (np.array([e['y'] for e in ev]) - 0.5) * 68; pi = np.array([pidx[e['pid']] for e in ev])
        k = fr[nearest(tsp, et)]
        db = np.hypot(z['BX'][k] - ex, z['BY'][k] - ey)
        dp = np.hypot(z['X'][k, pi] - ex, z['Y'][k, pi] - ey)
        bp = np.hypot(z['X'][k, pi] - z['BX'][k], z['Y'][k, pi] - z['BY'][k])
        al = z['alive'][k]
        wb = [np.median(np.hypot(z['BX'][fr[nearest(tsp, et + o)]] - ex, z['BY'][fr[nearest(tsp, et + o)]] - ey)) for o in OFFS]
        wp = [np.median(np.hypot(z['X'][fr[nearest(tsp, et + o)], pi] - ex, z['Y'][fr[nearest(tsp, et + o)], pi] - ey)) for o in OFFS]
        ib, ip = int(np.argmin(wb)), int(np.argmin(wp))
        print(f'  H{p}: n {len(ev)} (dropped neg-ts) alive-at-frame {al.mean()*100:.0f}% | ball med all {np.median(db):.2f} alive {np.median(db[al]):.2f} dead {np.median(db[~al]) if (~al).any() else np.nan:.2f} p75 {np.percentile(db,75):.2f} '
              f'| passer med {np.median(dp):.2f} alive {np.median(dp[al]):.2f} | ball-passer med {np.median(bp):.2f} '
              f'| ±10s best ball off {OFFS[ib]} med {wb[ib]:.2f}; passer off {OFFS[ip]} med {wp[ip]:.2f}')
