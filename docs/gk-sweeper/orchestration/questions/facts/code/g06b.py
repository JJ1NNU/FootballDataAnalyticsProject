"""G-06 decomposition: line definition vs carrier inclusion (J03WMX, near&|B|>=30 and near)."""
import numpy as np
from common import load
from g01 import rotate

z = load('J03WMX')
tm = z['team_of']; own = z['own']; alive = z['alive']
present = ~np.isnan(z['X'])
cnt = {t: present[:, tm == t].sum(1) for t in (0, 1)}
gk0, gk1 = z['gk'][0][0], z['gk'][1][0]
fa = alive & (cnt[0] == 11) & (cnt[1] == 11) & present[:, gk0] & present[:, gk1] & (own >= 0)
X, Y, BX, BY, _ = rotate(z)
d = np.hypot(X - BX[:, None], Y - BY[:, None]); d[~present] = np.inf
att = tm[None, :] == own[:, None]
datt = np.where(att, d, np.inf)
near = fa & (datt.min(1) <= 2)
far = np.hypot(BX, BY) >= 30
isgk = np.zeros(len(tm), bool); isgk[[gk0, gk1]] = True
carrier = datt.argmin(1)
for lab, m in (('near', near), ('near&|B|>=30', near & far)):
    st = dict(n=0, line_is_2nd=0, line_is_ball=0, line_is_half=0, gk_ahead_of_L=0, line_ne_L=0, carrier_in_band=0,
              diff_line_only=0, diff_carrier_only=0)
    for i in np.where(m)[0]:
        dm = (tm == 1 - own[i]) & present[i]
        dx = np.sort(X[i, dm]); L = X[i, dm & ~isgk].min(); xg = X[i, [gk0, gk1][1 - own[i]]]
        line = min(dx[1], BX[i], 52.5)
        k = int(np.argmin([dx[1], BX[i], 52.5]))
        st['n'] += 1; st[['line_is_2nd', 'line_is_ball', 'line_is_half'][k]] += 1
        st['gk_ahead_of_L'] += xg > L; st['line_ne_L'] += abs(line - L) > 1e-9
        am = (tm == own[i]) & present[i]; ax = X[i, am]; aj = np.where(am)[0]
        nc = aj != carrier[i]; band = ax <= L + 5
        a = ((ax >= line - 0.2) & band & nc).sum()
        c = ((ax >= L - 0.2) & band & nc).sum()       # line=L (0.2 margin), carrier excluded
        st['diff_line_only'] += a != c
        cx = X[i, carrier[i]]
        st['carrier_in_band'] += (cx >= L) & (cx <= L + 5)
        st['diff_carrier_only'] += ((ax >= L) & band).sum() != ((ax >= L) & band & nc).sum()
    print(lab, {k: (v if k == 'n' else f'{v} ({100*v/st["n"]:.2f}%)') for k, v in st.items()})
