"""G-02: Savitzky-Golay window 7 deriv 1, polyorder 1 vs 2, clipping variants (J03WMX)."""
import numpy as np
from scipy.signal import savgol_filter
from common import load, alive_runs

z = load('J03WMX')
runs = [r for r in alive_runs(z) if r[1] - r[0] >= 7]
V = {1: [], 2: []}; edge = []
nseg = 0; nshort_seg = 0
for s, e in runs:
    for j in range(z['X'].shape[1]):
        x = z['X'][s:e, j]; y = z['Y'][s:e, j]
        ok = ~np.isnan(x)
        if not ok.any():
            continue
        # split into player-valid contiguous segments
        idx = np.where(ok)[0]
        cuts = np.where(np.diff(idx) != 1)[0] + 1
        for seg in np.split(idx, cuts):
            if len(seg) < 7:
                nshort_seg += 1; continue
            nseg += 1
            for po in (1, 2):
                vx = savgol_filter(x[seg], 7, po, deriv=1, delta=0.04, mode='interp')
                vy = savgol_filter(y[seg], 7, po, deriv=1, delta=0.04, mode='interp')
                V[po].append(np.c_[vx, vy])
            ed = np.zeros(len(seg), bool); ed[:3] = True; ed[-3:] = True; edge.append(ed)
V = {k: np.vstack(v) for k, v in V.items()}; edge = np.concatenate(edge)
S = {k: np.hypot(v[:, 0], v[:, 1]) for k, v in V.items()}
diff = np.abs(S[2] - S[1])
print('runs>=7:', len(runs), 'player segments:', nseg, 'short segs dropped:', nshort_seg, 'samples:', len(diff))
print('speed |p2-p1|: median %.4g p95 %.4g p99 %.4g max %.4g' % (np.median(diff), np.percentile(diff, 95), np.percentile(diff, 99), diff.max()))
print('interior samples max diff %.3g; edge share %.4f; edge diff median %.4g p95 %.4g max %.4g' % (
    diff[~edge].max(), edge.mean(), np.median(diff[edge]), np.percentile(diff[edge], 95), diff[edge].max()))
for po in (1, 2):
    v = V[po]; s = S[po]
    over = s > 12
    vs = v * np.minimum(1, 12 / np.maximum(s, 1e-12))[:, None]
    vc = np.clip(v, -12, 12)
    differ = np.any(np.abs(vs - vc) > 1e-9, axis=1)
    print(f'polyorder {po}: >12 m/s {over.mean()*100:.4f}% ({over.sum()}), >12 on edges {over[edge].sum()}, '
          f'speed-vs-component clip differ {differ.mean()*100:.4f}% ({differ.sum()}), '
          f'component clip leaves speed>12: {(np.hypot(vc[:,0],vc[:,1])>12+1e-9).sum()}, '
          f'speed p99 {np.percentile(s,99):.2f} p99.9 {np.percentile(s,99.9):.2f} max {s.max():.2f}')
# ball speed for reference
