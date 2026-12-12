"""Pinned force C K = V^-1 G^T dpsi for the cp5-central six-point face mass flux with the panel-boundary
treatment of McCorquodale, Ullrich, Johansen & Colella (2015, CAMCoS 10:121, Sec. 3 step 2 and p. 13):
  (i)  'ls' ghosts: each panel-edge ghost cell is filled by a least-squares cubic Taylor polynomial
       (p+q<=3, 10 coefficients) in rotated longitude/latitude about the ghost centre, fitted to the
       12-13-cell stencil of the paper (the neighbour-panel cell containing the ghost centre, its eight
       vertex neighbours and the four cells two away along both axes; cells located on the sphere, so the
       stencil crosses a further panel boundary near a cube corner); the testbed keeps vectors in R^3, so
       the paper's basis transformation is the identity here, and point values stand in for cell averages
       (the testbed's convention, Section 'Conventions').
  (ii) 'sym' faces: at a panel-boundary face the face value is the average of the two panels' own
       reconstructions (each with its own ghosts), as in the paper's eq. (66)-(69) treatment.
Compared with the one-sided linear/cubic edge ghosts of seam_pin6.py. Error = |V^-1 G^T dpsi - grad psi|
per unit max|grad psi| = Omega a; psi = Omega s^2, unit sphere, polar and 30-degree tilted axes."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seam_pin import build
from seam_pin6 import W6, TWO, analyse as analyse6

OFFS = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)] + [(-2, 0), (2, 0), (0, -2), (0, 2)]

def analyse(g, ghost='ls', stencil='6', sym=False, axis=np.array([0, 0, 1.0]), _collect=None):
    N = g['N']; cen = g['cen']; area = g['area']; pid = g['pid']; ij = g['ij']; P = g['P']; h = g['h']
    z = cen @ axis; psi = 1 - z ** 2
    gexact = -2 * z[:, None] * (axis[None, :] - z[:, None] * cen)
    W = W6 if stencil == '6' else TWO
    def cid(p, i, j): return (p * N + i) * N + j
    def pt(p, al, be):
        n, e1, e2 = P[p]; v = n + np.tan(al) * e1 + np.tan(be) * e2; return v / np.linalg.norm(v)
    def locate(X):
        """panel q and fractional equiangular index of the point X (cell containing X: floor)"""
        for q, (n, e1, e2) in enumerate(P):
            d = X @ n
            if d <= 0: continue
            al = np.arctan(X @ e1 / d); be = np.arctan(X @ e2 / d)
            if abs(al) <= np.pi / 4 + 1e-12 and abs(be) <= np.pi / 4 + 1e-12:
                return q, (al + np.pi / 4) / h, (be + np.pi / 4) / h
        raise RuntimeError
    cache = {} if _collect is None else _collect
    def ghost_weights(p, i, j):
        key = (p, i, j)
        if key in cache: return cache[key]
        X = pt(p, -np.pi / 4 + (i + 0.5) * h, -np.pi / 4 + (j + 0.5) * h)
        q, fi, fj = locate(X)
        if ghost == 'cubic':   # seam_pin6's one-dimensional cubic interpolation along the neighbour's edge
            fi -= 0.5; fj -= 0.5
            if abs(fi - round(fi)) > abs(fj - round(fj)): x = fi; row = int(round(fj)); along = 'i'
            else: x = fj; row = int(round(fi)); along = 'j'
            row = min(max(row, 0), N - 1)
            def cell(k):
                k = min(max(k, 0), N - 1)
                return cid(q, k, row) if along == 'i' else cid(q, row, k)
            k0 = int(np.floor(x)); ks = [k0 - 1, k0, k0 + 1, k0 + 2]; xs = np.array(ks, float); out = {}
            for l in range(4):
                w = np.prod([(x - xs[m]) / (xs[l] - xs[m]) for m in range(4) if m != l])
                out[cell(ks[l])] = out.get(cell(ks[l]), 0) + w
            cache[key] = out; return out
        ci = min(max(int(np.floor(fi)), 0), N - 1); cj = min(max(int(np.floor(fj)), 0), N - 1)
        cells = []
        for di, dj in OFFS:
            Y = pt(q, -np.pi / 4 + (ci + di + 0.5) * h, -np.pi / 4 + (cj + dj + 0.5) * h)
            r, gi, gj = locate(Y)
            c = cid(r, min(max(int(np.floor(gi)), 0), N - 1), min(max(int(np.floor(gj)), 0), N - 1))
            if c not in cells: cells.append(c)
        # rotated lon/lat about the ghost centre X: tangent basis t1 (lon), t2 (lat)
        t1 = np.cross([0, 0, 1.0], X) if abs(X[2]) < 0.9 else np.cross([1.0, 0, 0], X)
        t1 /= np.linalg.norm(t1); t2 = np.cross(X, t1)
        lam = np.array([np.arctan2(cen[c] @ t1, cen[c] @ X) for c in cells])
        phi = np.array([np.arcsin(np.clip(cen[c] @ t2, -1, 1)) for c in cells])
        th = np.sqrt(lam ** 2 + phi ** 2).mean()
        mons = [(a, b) for a in range(4) for b in range(4) if a + b <= 3]
        A = np.array([[(l / th) ** a * (f / th) ** b for a, b in mons] for l, f in zip(lam, phi)])
        w = np.linalg.pinv(A)[0]          # coefficient a00 = value at the ghost centre
        out = {c: wc for c, wc in zip(cells, w)}
        cache[key] = out; return out
    def weights(p, i, j):
        if 0 <= i < N and 0 <= j < N: return {cid(p, i, j): 1.0}
        return ghost_weights(p, i, j)
    def side(c, mid):
        """stencil weights of the face with midpoint mid seen from cell c's panel"""
        p = pid[c]; i, j = ij[c]
        nn, e1, e2 = P[p]; d = mid @ nn; al = np.arctan(mid @ e1 / d); be = np.arctan(mid @ e2 / d)
        ci = -np.pi / 4 + (i + 0.5) * h; cj = -np.pi / 4 + (j + 0.5) * h
        if abs(al - ci) > abs(be - cj): di, dj = (1 if al > ci else -1), 0
        else: di, dj = 0, (1 if be > cj else -1)
        if di < 0 or dj < 0: i, j, di, dj = i + di, j + dj, -di, -dj
        out = {}
        for k, w in W.items():
            for cc, wc in weights(p, i + k * di, j + k * dj).items():
                out[cc] = out.get(cc, 0.0) + w * wc
        return out
    force = np.zeros_like(cen)
    for cL, cR, l, mid, n in g['faces']:
        ws = side(cL, mid)
        if sym and pid[cR] != pid[cL]:
            w2 = side(cR, mid)
            ws = {c: 0.5 * ws.get(c, 0.0) + 0.5 * w2.get(c, 0.0) for c in set(ws) | set(w2)}
        jump = psi[cR] - psi[cL]
        for c, wc in ws.items():
            force[c] += wc * jump * l * n / area[c]
    ref = np.linalg.norm(gexact, axis=1).max()
    err = np.linalg.norm(force - gexact, axis=1) / ref
    d = g['dist']
    return [err[d == 0].max(), np.sqrt((err[d == 0] ** 2).mean()), err[d == 1].max(), err[d == 2].max(), err[d >= 3].max()]


def ghost_weight_table(g, ghost='ls', layers=3):
    """weights of the ghost cells of panel 0's +i edge (rows N..N+layers-1, all j), for checks"""
    N = g['N']; tab = {}
    probe = analyse(g, ghost, '6', False, np.array([0, 0, 1.0]), _collect=tab)
    return {k: v for k, v in tab.items() if k[0] == 0 and N <= k[1] < N + layers and 0 <= k[2] < N}

if __name__ == '__main__':
    axes = {'polar': np.array([0, 0, 1.0]), 'tilt30': np.array([0, -np.sin(np.pi / 6), np.cos(np.pi / 6)])}
    print(f"{'axis':>6} {'N':>3} {'sten':>4} {'ghost':>6} {'sym':>3} {'row0max':>8} {'row0rms':>8} {'row1':>8} {'row2':>8} {'int':>8}")
    for N in [8, 16, 32, 64]:
        g = build(N)
        for name, ax in axes.items():
            r = analyse6(g, 'cubic', '6', ax)
            print(f"{name:>6} {N:3d} {'6':>4} {'cubic':>6} {'6pt':>3} " + " ".join(f"{x:8.4f}" for x in r), flush=True)
            for gh, sym in (('cubic', False), ('cubic', True), ('ls', False), ('ls', True)):
                r = analyse(g, gh, '6', sym, ax)
                print(f"{name:>6} {N:3d} {'6':>4} {gh:>6} {'yes' if sym else 'no':>3} " + " ".join(f"{x:8.4f}" for x in r), flush=True)
    # ghost-value accuracy of the two fills on panel 0's +i edge, first three ghost layers: max |sum_s w_s f(x_s) - f(X)|
    print("ghost-value check (max over the first three ghost layers of one edge): f1 = x*y*z, f2 = exp(x+2y)")
    print(f"{'N':>3} {'ghost':>6} {'f1':>9} {'f2':>9}")
    for N in [8, 16, 32, 64]:
        g = build(N); P = g['P']; h = g['h']; cen = g['cen']
        def pt(p, al, be):
            n, e1, e2 = P[p]; v = n + np.tan(al) * e1 + np.tan(be) * e2; return v / np.linalg.norm(v)
        for gh in ('cubic', 'ls'):
            e1 = e2 = 0.0
            for (p, i, j), w in ghost_weight_table(g, gh, 3).items():
                X = pt(p, -np.pi / 4 + (i + 0.5) * h, -np.pi / 4 + (j + 0.5) * h)
                v1 = sum(wc * cen[c][0] * cen[c][1] * cen[c][2] for c, wc in w.items()); e1 = max(e1, abs(v1 - X[0] * X[1] * X[2]))
                v2 = sum(wc * np.exp(cen[c][0] + 2 * cen[c][1]) for c, wc in w.items()); e2 = max(e2, abs(v2 - np.exp(X[0] + 2 * X[1])))
            print(f"{N:3d} {gh:>6} {e1:9.2e} {e2:9.2e}", flush=True)
    import platform
    print(f"reproduce: cd scripts/geometry && python seam_pin_ls.py  (numpy {np.__version__}, python {platform.python_version()}, about 3 min); the numbers are those of the last commit that modifies this file: git log -1 --format=%H -- results/geometry/seam_pin_ls.txt")
    print("psi = Omega s^2 on the unit sphere, Omega = a = 1; error = |V^-1 G^T dpsi - grad psi| / max_c |grad psi_c| (= Omega a); sten 6 = cp5-central six-point flux; ghost cubic = one-dimensional cubic interpolation along the neighbour panel's edge (seam_pin6.py; the '6pt' row is seam_pin6.py's own analyse, the 'no' row this script's re-implementation), ghost ls = least-squares cubic Taylor fit (p+q<=3) in rotated longitude/latitude about the ghost centre on the 13-cell stencil of McCorquodale, Ullrich, Johansen & Colella (2015), point values at cell centres, vectors in R^3 (their basis transformation is the identity here); sym yes = at panel-boundary faces the face value is the average of the two panels' own reconstructions (their eqs 66-69); rows: row0 max/rms, row1 max, row2 max, int = max over rows >= 3; polar axis and the 30-degree tilted axis (0, -1/2, sqrt3/2)")
