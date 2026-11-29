"""G-12 extra: negative-ts events mapping to first half; ball-vs-passer tracking distance by ball time shift."""
import numpy as np, datetime as dt
from common import load, MIDS
from g12 import nearest

for mid in MIDS:
    z = load(mid)
    p1s = dt.datetime.fromisoformat(z['ev_periods'][0][1]); p2s = dt.datetime.fromisoformat(z['ev_periods'][1][1])
    gap = (p2s - p1s).total_seconds()
    neg = [e for e in z['events'] if e['ts'] < 0]
    shifted = np.array([e['ts'] + gap for e in neg])
    h1end = (dt.datetime.fromisoformat(z['ev_periods'][0][2]) - p1s).total_seconds()
    inside = ((shifted >= 0) & (shifted <= h1end)).mean() if len(neg) else np.nan
    from collections import Counter
    tot = Counter(e['type'] for e in z['events']); nc = Counter(e['type'] for e in neg)
    pidx = {p['pid']: i for i, p in enumerate(z['players'])}
    out = []
    for p in (1, 2):
        fr = np.where(z['period'] == p)[0]; tsp = z['ts'][fr]
        ev = [e for e in z['events'] if e['type'] == 'PASS' and e['period'] == p and e['ts'] >= 0]
        et = np.array([e['ts'] for e in ev]); pi = np.array([pidx[e['pid']] for e in ev])
        k = fr[nearest(tsp, et)]
        best = (9e9, 0)
        for s in range(-50, 51):  # shift ball by s frames relative to players
            kb = np.clip(k + s, fr[0], fr[-1])
            m = np.median(np.hypot(z['X'][k, pi] - z['BX'][kb], z['Y'][k, pi] - z['BY'][kb]))
            best = min(best, (m, s))
        out.append(f'H{p} ball-passer best ball shift {best[1]*0.04:+.2f}s med {best[0]:.2f}')
    print(mid, f'neg-ts events {len(neg)} (of which in H1 window after +P2-P1 gap: {inside*100:.0f}%), by type {dict(nc)} / totals {dict((k, tot[k]) for k in nc)}', '|', '; '.join(out))
