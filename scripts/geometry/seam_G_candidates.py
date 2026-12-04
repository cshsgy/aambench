"""Can a compact re-weighting of the mass-flux map G remove the seam-row defect?  (open item 1 of chapter 06)

Pinned force on a linear function psi = a.x:  (G^T dpsi)_c = sum_f w_fc l_f n_f (psi_R - psi_L)_f
                                             = [ sum_f w_fc l_f n_f (x) (x_R - x_L) ] a =: V_c M_c a.
e = 0 on linear functions iff M_c = P_c (the tangential projector) for every cell.  With the two-point flux,
w = 1/2 on L and R, M_c = P_c - (1/V_c) sum_f l_f n_f (x) delta_f with delta_f = link midpoint - face midpoint:
O(h^2) in the interior (second order), but O(h) tangential at a seam face because the mirror neighbour's centre is
offset along the seam (chapter 03), hence the O(1) row-0 defect.

Candidate: keep the pair jump (it is forced by the planetary AAM budget) and change only the velocity-interpolation
weights w_fc of the faces touching row 0 (seam, back and side faces), on compact stencils (the two adjacent cells and
their face neighbours).  Unknowns w_fc; constraints
  (i)   sum_c w_fc = 1                                             (consistency of the face velocity)
  (ii)  sum_c w_fc (x_c - x_f) tangential = 0                      (optional: flux linear-exact at the face midpoint)
  (iii) tangential block of sum_f w_fc l_f n_f (x) (x_R - x_L) = V_c I  for every cell in any modified stencil
solved as the minimum-norm change from the two-point weights (sparse lsqr).  Reports the constraint residual
(feasibility) and the resulting |E| and |e| by row for N = 8..64 on the polar and the 30 deg tilted axis.
Usage: python seam_G_candidates.py [N ...]   (env: CANDS, SOLVER=lsqr|direct, BOUND, REG/MU, SPEC=1, SVD=1 opt-in)
"""
import sys, os, time, numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seam_pin import build

def tangent_basis(x):
    a = np.array([1.0, 0, 0]) if abs(x[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = a - (a @ x) * x; t1 /= np.linalg.norm(t1); t2 = np.cross(x, t1)
    return np.vstack([t1, t2])            # 2 x 3

def setup(g):
    cen = g['cen']; V = g['area']; dist = g['dist']; nc = len(V)
    F = g['faces']; nf = len(F)
    fL = np.array([f[0] for f in F]); fR = np.array([f[1] for f in F]); l = np.array([f[2] for f in F])
    mid = np.array([f[3] for f in F]); n = np.array([f[4] for f in F])
    d = cen[fR] - cen[fL]                                   # pair link, L -> R
    dip = l[:, None, None] * n[:, :, None] * d[:, None, :]  # l n (x) d, per face (nf,3,3)
    nb = [[] for _ in range(nc)]; cf = [[] for _ in range(nc)]
    for k in range(nf):
        nb[fL[k]].append(fR[k]); nb[fR[k]].append(fL[k]); cf[fL[k]].append(k); cf[fR[k]].append(k)
    return dict(cen=cen, V=V, dist=dist, nc=nc, nf=nf, fL=fL, fR=fR, l=l, mid=mid, n=n, d=d, dip=dip, nb=nb, cf=cf, h=g['h'])

def solve_weights(S, face_mod, stencil_extra=1, flux_exact=True, radial=False, quad_rows=-1):
    """Return dict face -> {cell: weight} for the modified faces (others stay two-point)."""
    cen, V, nc = S['cen'], S['V'], S['nc']; fL, fR, dip, mid, nb = S['fL'], S['fR'], S['dip'], S['mid'], S['nb']
    # stencils
    st = {}; ring = {}
    for k in face_mod:
        cells = {fL[k], fR[k]}; rk = {fL[k]: 0, fR[k]: 0}
        for r_ in range(stencil_extra):
            for c in list(cells):
                for c2 in nb[c]:
                    if c2 not in rk: rk[c2] = r_ + 1
                cells.update(nb[c])
        st[k] = sorted(cells); ring[k] = rk
    var = {}; w0 = []; rho = []
    regs = [float(x) for x in os.environ.get('REG', '').split(',') if x]      # locality penalty per ring (0,1,2,3)
    for k in face_mod:
        for c in st[k]:
            var[(k, c)] = len(var); w0.append(0.5 if c in (fL[k], fR[k]) else 0.0)
            rho.append(regs[min(ring[k][c], len(regs) - 1)] if regs else 0.0)
    w0 = np.array(w0); nv = len(w0); rho = np.array(rho)
    rows, cols, vals, rhs = [], [], [], []; flux_rows = []
    def add_row(entries, b):
        r = len(rhs)
        for j, v in entries: rows.append(r); cols.append(j); vals.append(v)
        rhs.append(b)
    # (i) and (ii)
    for k in face_mod:
        add_row([(var[(k, c)], 1.0) for c in st[k]], 1.0)
        if flux_exact:
            T = tangent_basis(mid[k])
            for a in range(2):
                flux_rows.append(len(rhs))
                add_row([(var[(k, c)], T[a] @ (cen[c] - mid[k])) for c in st[k]], 0.0)
    # (iii): cells touched by any modified face
    touched = sorted({c for k in face_mod for c in st[k]})
    mod_set = set(face_mod)
    for c in touched:
        T = tangent_basis(cen[c]); P = np.eye(3) - np.outer(cen[c], cen[c])
        # fixed part from unmodified faces of c (two-point)
        fixed = np.zeros((3, 3))
        for k in S['cf'][c]:
            if k not in mod_set: fixed += 0.5 * dip[k]
        target = V[c] * P - fixed
        comps = [(T[a], T[b]) for a in range(2) for b in range(2)]
        if radial: comps += [(T[a], cen[c]) for a in range(2)] + [(cen[c], T[a]) for a in range(2)]
        for u, v in comps:
            entries = [(var[(k, c)], u @ dip[k] @ v) for k in face_mod if (k, c) in var]
            add_row(entries, u @ target @ v)
        if quad_rows >= 99 or S['dist'][c] <= quad_rows:
            # exactness on the quadratic forms x^T Q x: sum_f w_fc l_f n_f (x_R^T Q x_R - x_L^T Q x_L) = V_c P_c (2 Q x_c)
            xL, xR = cen[fL], cen[fR]
            for (i, j) in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)):
                Q = np.zeros((3,3)); Q[i,j] += 0.5; Q[j,i] += 0.5
                qf = np.einsum('fi,ij,fj->f', xR, Q, xR) - np.einsum('fi,ij,fj->f', xL, Q, xL)
                fixedq = np.zeros(3)
                for k in S['cf'][c]:
                    if k not in mod_set: fixedq += 0.5 * S['l'][k] * S['n'][k] * qf[k]
                tq = V[c] * (P @ (2 * Q @ cen[c])) - fixedq
                for a in range(2):
                    entries = [(var[(k, c)], T[a] @ (S['l'][k] * S['n'][k]) * qf[k]) for k in face_mod if (k, c) in var]
                    add_row(entries, T[a] @ tq)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(len(rhs), nv)); b = np.array(rhs)
    r = b - A @ w0
    # row-normalise the constraints (they mix O(1) weight sums with O(h^2) tensor rows), then the minimum-norm
    # correction dw = A^T lam with (A A^T) lam = r by a sparse direct solve; a tiny ridge handles the redundant rows
    rn = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel())
    rn = np.maximum(rn, 1e-3 * rn.max())        # never amplify a near-empty row (degenerate quadratic/tensor rows)
    sc = 1.0 / rn
    if flux_rows: sc[np.array(flux_rows)] *= float(os.environ.get('FLUXW', '1'))   # soft (ii): down-weight after normalisation
    Dm = sp.diags(sc); An = (Dm @ A).tocsr(); rnrm = r * sc
    bound = os.environ.get('BOUND')
    if regs:
        # locality-regularised least squares: min mu ||An dw - rn||^2 + ||rho dw||^2 (soft constraints, stated regulariser)
        mu = float(os.environ.get('MU', '1e3'))
        Astk = sp.vstack([np.sqrt(mu) * An, sp.diags(rho)]).tocsr(); bstk = np.concatenate([np.sqrt(mu) * rnrm, np.zeros(nv)])
        dw = lsqr(Astk, bstk, atol=1e-12, btol=1e-12, iter_lim=20000)[0]
        print(f"#   regularised solve: REG={regs}, MU={mu}", flush=True)
    elif bound:
        # (b) bounded least squares: |w| <= bound; a residual far above the unbounded one means the constraints
        # cannot be met with bounded weights on this stencil
        from scipy.optimize import lsq_linear
        B = float(bound)
        lt = os.environ.get('LSMR_TOL', 'auto'); lt = lt if lt == 'auto' else float(lt)
        res_ = lsq_linear(An, rnrm, bounds=(-B - w0, B - w0), method='trf', tol=float(os.environ.get('LSQ_TOL', '1e-10')),
                          lsmr_tol=lt, lsmr_maxiter=int(os.environ.get('LSMR_MAXITER', '0')) or None,
                          max_iter=int(os.environ.get('LSQ_MAXITER', '2000')), verbose=0)
        print(f"#   lsq_linear: status {res_.status}, nit {res_.nit}, cost {res_.cost:.3e}, optimality {res_.optimality:.2e}", flush=True)
        dw = res_.x
    elif os.environ.get('SOLVER', 'direct') == 'lsqr':
        dw = lsqr(An, rnrm, atol=1e-15, btol=1e-15, iter_lim=50000)[0]
    else:
        from scipy.sparse.linalg import spsolve
        AAT = (An @ An.T).tocsc(); m = AAT.shape[0]
        lam = spsolve(AAT + 1e-12 * sp.identity(m, format='csc'), rnrm)
        dw = An.T @ lam
    w = w0 + dw
    res = np.linalg.norm(A @ w - b) / max(np.linalg.norm(b), 1e-300)
    rabs = A @ w - b
    print(f"#   constraint residual (unnormalised rows): max |A w - b| = {np.abs(rabs).max():.2e}, rms = {np.sqrt(np.mean(rabs**2)):.2e}; normalised rel = {res:.2e}", flush=True)
    out = {k: {c: w[var[(k, c)]] for c in st[k]} for k in face_mod}
    wmin = w.min()
    dep = max(np.linalg.norm(sum(wc * cen[c] for c, wc in out[k].items()) - mid[k]) for k in face_mod) / S['h']
    print(f"#   deposit-point offset max over modified faces: {dep:.3f} cells (two-point seam faces: see 2pt row)", flush=True)
    smin = float('nan')
    if nv <= 20000 and os.environ.get('SVD', '0') == '1':
        try:
            from scipy.sparse.linalg import svds
            smin = svds(An, k=1, which='SM', return_singular_vectors=False)[0]
        except Exception: pass
    return out, res, np.abs(w).max(), len(rhs), nv, wmin, smin

def ghost_weights(g, p, i, j, order='cubic'):
    """weights of the panel-q row cells that interpolate the point of panel p at integer indices (i, j) outside p,
    along the neighbour's edge (seam_pin6's rule: linear or cubic in the index)."""
    N = g['N']; P = g['P']; h = g['h']
    def cid(q, a, b): return (q * N + a) * N + b
    nn, e1, e2 = P[p]; v = nn + np.tan(-np.pi/4 + (i + 0.5) * h) * e1 + np.tan(-np.pi/4 + (j + 0.5) * h) * e2
    X = v / np.linalg.norm(v)
    for q, (n_, e1_, e2_) in enumerate(P):
        d = X @ n_
        if d <= 0: continue
        al = np.arctan(X @ e1_ / d); be = np.arctan(X @ e2_ / d)
        if abs(al) <= np.pi/4 + 1e-12 and abs(be) <= np.pi/4 + 1e-12:
            fi = (al + np.pi/4) / h - 0.5; fj = (be + np.pi/4) / h - 0.5
            if abs(fi - round(fi)) > abs(fj - round(fj)): x = fi; row = int(round(fj)); along = 'i'
            else: x = fj; row = int(round(fi)); along = 'j'
            row = min(max(row, 0), N - 1)
            def cell(k):
                k = min(max(k, 0), N - 1)
                return cid(q, k, row) if along == 'i' else cid(q, row, k)
            k0 = int(np.floor(x)); t = x - k0
            if order == 'linear': return {cell(k0): 1 - t, cell(k0 + 1): t}
            ks = [k0 - 1, k0, k0 + 1, k0 + 2]; xs = np.array(ks, float); out = {}
            for l_ in range(4):
                w = np.prod([(x - xs[m]) / (xs[l_] - xs[m]) for m in range(4) if m != l_])
                out[cell(ks[l_])] = out.get(cell(ks[l_]), 0) + w
            return out
    raise RuntimeError('ghost not located')

def gridline_weights(g, S, order='cubic'):
    """closed-form candidate (Zoey/Jiachen/Xi): at every seam face the face velocity is the average of the two
    one-sided two-point interpolations, each between the adjacent cell and the ghost on the continuation of its own
    grid line (interpolated from the neighbour panel's edge row); w_fc = 1/4 on L, 1/4 on R, 1/4 x ghost weights
    of L on panel R's cells, 1/4 x ghost weights of R on panel L's cells.  The pair link d stays the cell incidence."""
    pid = g['pid']; ij = g['ij']; N = g['N']; W = {}
    for k in range(S['nf']):
        L, R = S['fL'][k], S['fR'][k]
        if pid[L] == pid[R]: continue
        w = {L: 0.25, R: 0.25}
        for c in (L, R):
            p = pid[c]; i, j = ij[c]
            if i == N - 1: gi, gj = N, j
            elif i == 0: gi, gj = -1, j
            elif j == N - 1: gi, gj = i, N
            else: gi, gj = i, -1
            # corner cells: pick the index that points through THIS face (the face midpoint tells which)
            if (i in (0, N - 1)) and (j in (0, N - 1)):
                nn, e1, e2 = g['P'][p]; m = S['mid'][k]; d = m @ nn
                al = np.arctan(m @ e1 / d); be = np.arctan(m @ e2 / d)
                if abs(abs(al) - np.pi/4) < 1e-9: gi, gj = (N if al > 0 else -1), j
                else: gi, gj = i, (N if be > 0 else -1)
            for cc, wc in ghost_weights(g, p, gi, gj, order).items():
                w[cc] = w.get(cc, 0) + 0.25 * wc
        W[k] = w
    return W

def spectral_proxy(S, W):
    """largest singular value of V^-1/2 (sum_f sigma_cf w_fc' l_f n_f) V^-1/2 : the time-step-limiting eigenvalue of the
    linear wave pair built on G with the adjoint gradient (ratio to the two-point value is what matters)."""
    from scipy.sparse.linalg import svds
    V = S['V']; nc = S['nc']; fL, fR, l, n = S['fL'], S['fR'], S['l'], S['n']
    rows, cols, vals = [], [], []
    for k in range(S['nf']):
        ws = W.get(k, {fL[k]: 0.5, fR[k]: 0.5})
        for c, wc in ws.items():
            for comp in range(3):
                v = wc * l[k] * n[k][comp]
                rows += [fL[k], fR[k]]; cols += [3 * c + comp] * 2; vals += [v, -v]
    B = sp.csr_matrix((vals, (rows, cols)), shape=(nc, 3 * nc))
    Dv = sp.diags(1 / np.sqrt(V)); Dc = sp.diags(1 / np.sqrt(np.repeat(V, 3)))
    M = (Dv @ B @ Dc).tocsr()
    return svds(M, k=1, return_singular_vectors=False)[0]

def evaluate(S, W, axis):
    cen, V, dist = S['cen'], S['V'], S['dist']; fL, fR, l, n, dip = S['fL'], S['fR'], S['l'], S['n'], S['dip']
    z = cen @ axis; psi = 1 - z**2
    gex = -2 * z[:, None] * (axis[None, :] - z[:, None] * cen)
    force = np.zeros_like(cen); M = np.zeros((len(V), 3, 3))
    jump = psi[fR] - psi[fL]
    for k in range(S['nf']):
        ws = W.get(k, {fL[k]: 0.5, fR[k]: 0.5})
        for c, wc in ws.items():
            force[c] += wc * l[k] * jump[k] * n[k]; M[c] += wc * dip[k]
    force /= V[:, None]; M /= V[:, None, None]
    E = M - (np.eye(3)[None] - cen[:, :, None] * cen[:, None, :])
    ref = np.linalg.norm(gex, axis=1).max()
    ft = force - np.einsum('ij,ij->i', force, cen)[:, None] * cen          # tangential part of the force
    err = np.linalg.norm(ft - gex, axis=1) / ref                            # tangential error (the solver projects the force)
    errr = np.abs(np.einsum('ij,ij->i', force, cen)) / ref                 # radial part, reported separately
    # tangential norm of E
    En = np.array([np.linalg.norm(tangent_basis(cen[c]) @ E[c] @ tangent_basis(cen[c]).T) for c in range(len(V))])
    rows = lambda v: [v[dist == k].max() for k in range(3)] + [v[dist >= 3].max()]
    L1 = np.sum(V * err) / V.sum(); L2 = np.sqrt(np.sum(V * err**2) / V.sum())
    per_row = [err[dist == k].max() if (dist == k).any() else float('nan') for k in range(6)]
    print('#   per-row tangential max, rows 0..5: ' + ' '.join(f'{x:.2e}' for x in per_row), flush=True)
    return rows(err), rows(En), rows(errr), (L1, L2)

if __name__ == '__main__':
    Ns = [int(x) for x in sys.argv[1:]] or [8, 16, 32, 64]
    axes = {'polar': np.array([0, 0, 1.0]), 'tilt30': np.array([0, -np.sin(np.pi/6), np.cos(np.pi/6)])}
    print(f"{'N':>3} {'cand':>14} {'feas':>8} {'wmax':>6} {'wmin':>6} {'sig_min':>8} {'eq':>6} {'unk':>6} | {'|e|t r0':>7} {'r1':>7} {'r2':>7} {'int':>7} | {'L1':>8} {'L2':>8} | {'|E| r0':>7} {'int':>7} | {'rad r0':>7} {'rad int':>7}  axis")
    t0 = time.time()
    for N in Ns:
        g = build(N); S = setup(g)
        row0 = np.where(S['dist'] == 0)[0]; r0set = set(row0.tolist())
        seam = [k for k in range(S['nf']) if g['pid'][S['fL'][k]] != g['pid'][S['fR'][k]]]
        touch0 = [k for k in range(S['nf']) if S['fL'][k] in r0set or S['fR'][k] in r0set]
        cands = {'2pt': ({}, 0.0, 0.5, 0, 0, 0.5, float('nan'))}
        dep2 = max(np.linalg.norm(0.5 * (S['cen'][S['fL'][k]] + S['cen'][S['fR'][k]]) - S['mid'][k]) for k in seam) / S['h']
        print(f"#   N={N}: two-point link-midpoint offset at seam faces, max {dep2:.3f} cells", flush=True)
        sel0 = os.environ.get('CANDS'); sel0 = sel0.split(',') if sel0 else None
        if sel0 is None or 'gridline-cubic' in sel0: cands['gridline-cubic'] = (gridline_weights(g, S, 'cubic'), 0.0, float('nan'), 0, 0, float('nan'), float('nan'))
        if sel0 is None or 'gridline-lin' in sel0: cands['gridline-lin'] = (gridline_weights(g, S, 'linear'), 0.0, float('nan'), 0, 0, float('nan'), float('nan'))
        allc = (('seam-only', seam, 1, True, -1), ('row0-faces', touch0, 1, True, -1), ('row0-noflux', touch0, 1, False, -1),
                ('row0-wide', touch0, 2, True, -1), ('row0-wide-nf', touch0, 2, False, -1), ('row0-wide-q1', touch0, 2, False, 1),
                ('row0-w3-q1', touch0, 3, False, 1), ('row0-w3-q2', touch0, 3, False, 2), ('row0-w3-qall', touch0, 3, False, 99),
                ('row0-w2-qall', touch0, 2, False, 99), ('row0-w3-qall-fe', touch0, 3, True, 99), ('row0-w4-qall', touch0, 4, False, 99))
        sel = os.environ.get('CANDS'); sel = sel.split(',') if sel else None
        for name, fm, ex, fe, qr in allc:
            if sel and name not in sel: continue
            try:
                cands[name] = solve_weights(S, fm, stencil_extra=ex, flux_exact=fe, quad_rows=qr)
            except Exception as ex_:
                print(N, name, 'failed', ex_); continue
        s2pt = spectral_proxy(S, {}) if os.environ.get('SPEC', '0') == '1' else float('nan')
        for name, (W, res, wmax, neq, nv, wmin, smin) in cands.items():
            if name in ('gridline-cubic', 'gridline-lin'):
                allw = np.array([v for d_ in W.values() for v in d_.values()]); wmax = allw.max(); wmin = allw.min()
            if os.environ.get('SPEC', '0') == '1':
                sp_ = spectral_proxy(S, W); print(f"#   spectral proxy sigma_max = {sp_:.4f}, ratio to two-point {sp_ / s2pt:.3f}", flush=True)
            for an, ax in axes.items():
                er, En, rr, L = evaluate(S, W, ax)
                print(f"{N:3d} {name:>14} {res:8.1e} {wmax:6.2f} {wmin:6.2f} {smin:8.1e} {neq:6d} {nv:6d} | {er[0]:7.4f} {er[1]:7.4f} {er[2]:7.4f} {er[3]:7.4f} | {L[0]:8.1e} {L[1]:8.1e} | {En[0]:7.4f} {En[3]:7.4f} | {rr[0]:7.4f} {rr[3]:7.4f}  {an}", flush=True)
    print(f"# {time.time()-t0:.0f} s, numpy {np.__version__}")
