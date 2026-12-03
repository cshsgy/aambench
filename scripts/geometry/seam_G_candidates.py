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
Usage: python seam_G_candidates.py [N ...]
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
    return dict(cen=cen, V=V, dist=dist, nc=nc, nf=nf, fL=fL, fR=fR, l=l, mid=mid, n=n, d=d, dip=dip, nb=nb, cf=cf)

def solve_weights(S, face_mod, stencil_extra=1, flux_exact=True, radial=False, quad_rows=-1):
    """Return dict face -> {cell: weight} for the modified faces (others stay two-point)."""
    cen, V, nc = S['cen'], S['V'], S['nc']; fL, fR, dip, mid, nb = S['fL'], S['fR'], S['dip'], S['mid'], S['nb']
    # stencils
    st = {}
    for k in face_mod:
        cells = {fL[k], fR[k]}
        for _ in range(stencil_extra):
            for c in list(cells): cells.update(nb[c])
        st[k] = sorted(cells)
    var = {}; w0 = []
    for k in face_mod:
        for c in st[k]:
            var[(k, c)] = len(var); w0.append(0.5 if c in (fL[k], fR[k]) else 0.0)
    w0 = np.array(w0); nv = len(w0)
    rows, cols, vals, rhs = [], [], [], []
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
    rn = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel()); rn[rn == 0] = 1.0
    Dm = sp.diags(1.0 / rn); An = (Dm @ A).tocsr(); rnrm = r / rn
    if os.environ.get('SOLVER', 'direct') == 'lsqr':
        dw = lsqr(An, rnrm, atol=1e-15, btol=1e-15, iter_lim=50000)[0]
    else:
        from scipy.sparse.linalg import spsolve
        AAT = (An @ An.T).tocsc(); m = AAT.shape[0]
        lam = spsolve(AAT + 1e-12 * sp.identity(m, format='csc'), rnrm)
        dw = An.T @ lam
    w = w0 + dw
    res = np.linalg.norm(A @ w - b) / max(np.linalg.norm(b), 1e-300)
    out = {k: {c: w[var[(k, c)]] for c in st[k]} for k in face_mod}
    return out, res, np.abs(w).max(), len(rhs), nv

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
    return rows(err), rows(En), rows(errr)

if __name__ == '__main__':
    Ns = [int(x) for x in sys.argv[1:]] or [8, 16, 32, 64]
    axes = {'polar': np.array([0, 0, 1.0]), 'tilt30': np.array([0, -np.sin(np.pi/6), np.cos(np.pi/6)])}
    print(f"{'N':>3} {'cand':>12} {'feas':>8} {'|w|max':>7} {'eq':>6} {'unk':>6} | {'|e|t r0':>7} {'r1':>7} {'r2':>7} {'int':>7} | {'|E| r0':>7} {'r1':>7} {'r2':>7} {'int':>7} | {'rad r0':>7} {'rad int':>7}  axis")
    t0 = time.time()
    for N in Ns:
        g = build(N); S = setup(g)
        row0 = np.where(S['dist'] == 0)[0]; r0set = set(row0.tolist())
        seam = [k for k in range(S['nf']) if g['pid'][S['fL'][k]] != g['pid'][S['fR'][k]]]
        touch0 = [k for k in range(S['nf']) if S['fL'][k] in r0set or S['fR'][k] in r0set]
        cands = {'2pt': ({}, 0.0, 0.5, 0, 0)}
        allc = (('seam-only', seam, 1, True, -1), ('row0-faces', touch0, 1, True, -1), ('row0-noflux', touch0, 1, False, -1),
                ('row0-wide', touch0, 2, True, -1), ('row0-wide-nf', touch0, 2, False, -1), ('row0-wide-q1', touch0, 2, False, 1),
                ('row0-w3-q1', touch0, 3, False, 1), ('row0-w3-q2', touch0, 3, False, 2), ('row0-w3-qall', touch0, 3, False, 99),
                ('row0-w2-qall', touch0, 2, False, 99), ('row0-w3-qall-fe', touch0, 3, True, 99))
        sel = os.environ.get('CANDS'); sel = sel.split(',') if sel else None
        for name, fm, ex, fe, qr in allc:
            if sel and name not in sel: continue
            try:
                cands[name] = solve_weights(S, fm, stencil_extra=ex, flux_exact=fe, quad_rows=qr)
            except Exception as ex_:
                print(N, name, 'failed', ex_); continue
        for name, (W, res, wmax, neq, nv) in cands.items():
            for an, ax in axes.items():
                er, En, rr = evaluate(S, W, ax)
                print(f"{N:3d} {name:>12} {res:8.1e} {wmax:7.2f} {neq:6d} {nv:6d} | {er[0]:7.4f} {er[1]:7.4f} {er[2]:7.4f} {er[3]:7.4f} | {En[0]:7.4f} {En[1]:7.4f} {En[2]:7.4f} {En[3]:7.4f} | {rr[0]:7.4f} {rr[3]:7.4f}  {an}", flush=True)
    print(f"# {time.time()-t0:.0f} s, numpy {np.__version__}")
