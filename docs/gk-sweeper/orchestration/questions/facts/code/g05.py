"""G-05/G-06 on J03WMX: nearest-to-ball identity and near-line attacker count variants."""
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
datt = np.where(att, d, np.inf); ddef = np.where(~att, d, np.inf)
near = fa & (datt.min(1) <= 2)
far = np.hypot(BX, BY) >= 30
for lab, m in (('near', near), ('near&|B|>=30', near & far)):
    print(lab, 'frames', m.sum(), 'nearest-of-22 is defender: %.2f%%' % (100 * (ddef.min(1)[m] < datt.min(1)[m]).mean()))

isgk = np.zeros(len(tm), bool); isgk[[gk0, gk1]] = True
carrier = datt.argmin(1)
res = {}
for lab, m in (('near', near), ('near&|B|>=30', near & far)):
    idx = np.where(m)[0]
    A_list, B_list, B2_list = [], [], []
    for i in idx:
        dteam = 1 - own[i]
        dm = (tm == dteam) & present[i]
        dx = np.sort(X[i, dm])
        L = X[i, dm & ~isgk].min()
        am = (tm == own[i]) & present[i]
        ax = X[i, am]; aj = np.where(am)[0]
        line = min(dx[1], BX[i], 52.5)
        onside = ax >= line - 0.2
        nearl = ax <= L + 5
        notcar = aj != carrier[i]
        A_list.append(int((onside & nearl & notcar).sum()))
        B_list.append(int(((ax >= L) & nearl).sum()))
        B2_list.append(int(((ax >= L - 0.2) & nearl).sum()))
    A, B, B2 = map(np.array, (A_list, B_list, B2_list))
    print(lab, 'n', len(A), 'mean a %.3f b %.3f b(0.2 margin) %.3f' % (A.mean(), B.mean(), B2.mean()))
    for nm, Bv in (('b', B), ('b_margin', B2)):
        dif = Bv - A
        print(f'  a vs {nm}: differ {100*(dif!=0).mean():.2f}%, mean(b-a) {dif.mean():.3f}, mean|b-a| {np.abs(dif).mean():.3f}, '
              f'dist of b-a {dict(zip(*np.unique(dif, return_counts=True)))}')
