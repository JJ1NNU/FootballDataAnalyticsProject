"""Shared loaders for the fact-finding scripts (scratch only)."""
import pickle
import numpy as np

C = '/tmp/claude-0/-home-user-FootballDataAnalyticsProject/e6d4318b-0a90-591a-9e11-690c0746cdee/scratchpad/facts/cache/'
MIDS = ['J03WMX', 'J03WN1', 'J03WPY', 'J03WOH', 'J03WQQ', 'J03WOY', 'J03WR9']


def load(mid):
    z = dict(np.load(C + mid + '_trk.npz'))
    m = pickle.load(open(C + mid + '_meta.pkl', 'rb'))
    xy = z['xy'].astype(np.float64)
    z['X'] = xy[..., 0] * 105.0
    z['Y'] = (xy[..., 1] - 0.5) * 68.0
    z['BX'] = z['ball'][:, 0].astype(np.float64) * 105.0
    z['BY'] = (z['ball'][:, 1].astype(np.float64) - 0.5) * 68.0
    del z['xy']
    z.update(m)
    z['team_of'] = np.array([p['team'] for p in m['players']])
    z['gk'] = {t: [i for i, p in enumerate(m['players']) if p['team'] == t and p['starting']
                   and 'goalkeeper' in p['pos'].lower()] for t in (0, 1)}
    return z


def alive_runs(z):
    """Contiguous alive runs within a period (consecutive frame ids). Returns list of (start, end_excl)."""
    a = z['alive']; p = z['period']; f = z['fid']
    brk = np.ones(len(a), bool)
    brk[1:] = (~a[1:]) | (~a[:-1]) | (p[1:] != p[:-1]) | (f[1:] - f[:-1] != 1)
    runs = []
    i = 0; n = len(a)
    starts = np.where(a & brk)[0]
    for s in starts:
        e = s + 1
        while e < n and a[e] and not brk[e]:
            e += 1
        runs.append((s, e))
    return runs
