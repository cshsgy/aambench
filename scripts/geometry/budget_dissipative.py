"""Lane T check in the numpy testbed: the R_c / D / T budget identities with a dissipative mass flux.

One stage of a shallow-water-like scheme on the six-panel gnomonic grid of seam_pin.build (unit sphere,
Omega = 1, rotation axis polar or tilted 30 deg about x).  State: cell depth h_c and tangent momentum
m_c = h_c v_c.  Face mass flux M_f = M_f^c + M_f^d with the two-point central part
  M_f^c = 0.5 (m_L + m_R) . n_f l_f
and a Rusanov-type dissipative part
  M_f^d = -0.5 lambda_f (h_R - h_L) l_f,   lambda_f = |0.5 (v_L + v_R) . n_f| + c0 .
Per cell, with sigma = +1 on the L side and -1 on the R side of a face,
  hdot_c            = -(1/V_c) sum_f sigma M_f                                  (mass)
  rate(M)_c         = -(1/V_c) sum_f sigma M_f (psi_f - psi_c)                  (planetary-AAM advection by M,
                                                                                 psi_f = 0.5 (psi_L + psi_R);
                                                                                 the sum over cells telescopes in psi)
  a_c . F_c^cor     = -2 a_c . (Omega x m_c) = -m_c . grad psi_c                (cell-form Coriolis torque; a_c = Omega x x_c = s_c K_c)
  mdot_c^cell       = P_c [ -(1/V_c) sum_f sigma M_f 0.5 (v_L + v_R) ]          (advective transport + metric projection)
  (h ell)dot_c      = -(1/V_c) sum_f sigma M_f 0.5 (ell_L + ell_R),  ell = a . v  (relative AAM in flux form)
Budget terms (chapter 04):  R_c = sum_c V_c (a_c . F_c^cor - rate(M^c)_c),  D = sum_c V_c rate(M^d)_c,
T = sum_c V_c a_c . mdot_c^cell (the flux-form transport contributes exactly zero).  The three modes assemble
their own cell tendencies and the script evaluates d/dt of L = sum_c V_c (a_c . m_c + h_c psi_c) directly:
  off        : advective transport, cell Coriolis                    -> should equal R_c - D + T
  transport  : flux-form relative AAM, cell Coriolis                 -> R_c - D
  full (C2)  : transport + local torque K_c rate(M^d)_c / s_c        -> R_c
The mismatch column is the largest |assembled - formula| over the three modes.  No pressure gradient and no
time stepping: this is a single-stage algebraic check, as in snapy's per-stage closure numbers.
Magnitudes are per unit Omega sum_c V_c h_c |v_c|.
"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seam_pin import build

def arrays(g):
    f = g['faces']
    fL = np.array([x[0] for x in f]); fR = np.array([x[1] for x in f])
    l = np.array([x[2] for x in f]); n = np.array([x[4] for x in f])
    return fL, fR, l, n

def scatter(nc, fL, fR, val):
    """sum_f sigma_cf val_f per cell (val shape (nf,) or (nf,3))."""
    out = np.zeros((nc,) + val.shape[1:])
    np.add.at(out, fL, val); np.add.at(out, fR, -val)
    return out

def stage(g, axis, h, v, c0):
    cen = g['cen']; V = g['area']; nc = len(V)
    fL, fR, l, n = arrays(g)
    z = cen @ axis; psi = 1 - z**2                       # Omega = 1, unit sphere
    gpsi = -2 * z[:, None] * (axis[None, :] - z[:, None] * cen)
    a = np.cross(axis, cen); s = np.linalg.norm(a, axis=1)
    m = h[:, None] * v
    ell = np.einsum('ij,ij->i', a, v)
    # face quantities
    vf = 0.5 * (v[fL] + v[fR]); mf = 0.5 * (m[fL] + m[fR])
    Mc = np.einsum('ij,ij->i', mf, n) * l
    lam = np.abs(np.einsum('ij,ij->i', vf, n)) + c0
    Md = -0.5 * lam * (h[fR] - h[fL]) * l
    M = Mc + Md
    psif = 0.5 * (psi[fL] + psi[fR]); ellf = 0.5 * (ell[fL] + ell[fR])
    def rate(Mx):
        out = np.zeros(nc)
        np.add.at(out, fL, -Mx * (psif - psi[fL])); np.add.at(out, fR, Mx * (psif - psi[fR]))
        return out / V
    hdot = -scatter(nc, fL, fR, M) / V
    rc, rd = rate(Mc), rate(Md)
    Fcor = -2 * np.cross(axis, m); Fcor -= np.einsum('ij,ij->i', Fcor, cen)[:, None] * cen
    tq_cor = np.einsum('ij,ij->i', a, Fcor)
    mdot_cell = -scatter(nc, fL, fR, M[:, None] * vf) / V[:, None]
    mdot_cell -= np.einsum('ij,ij->i', mdot_cell, cen)[:, None] * cen
    helldot = -scatter(nc, fL, fR, M * ellf) / V
    # budget terms
    Rc = np.sum(V * (tq_cor - rc)); D = np.sum(V * rd); T = np.sum(V * np.einsum('ij,ij->i', a, mdot_cell))
    # modes, assembled per cell and summed as dL/dt = sum V (a . mdot + psi hdot)
    K = a / s[:, None]
    def total(mdot): return np.sum(V * (np.einsum('ij,ij->i', a, mdot) + psi * hdot))
    off = mdot_cell + Fcor
    tr = mdot_cell + K * ((helldot - np.einsum('ij,ij->i', a, mdot_cell)) / s)[:, None] + Fcor
    full = tr + K * (rd / s)[:, None]
    res = dict(off=total(off), transport=total(tr), full=total(full))
    pred = dict(off=Rc - D + T, transport=Rc - D, full=Rc)
    mism = max(abs(res[k] - pred[k]) for k in res)
    cor_check = np.max(np.abs(tq_cor + np.einsum('ij,ij->i', m, gpsi)))      # a.Fcor = -m.grad psi pointwise
    scale = np.sum(V * h * np.linalg.norm(v, axis=1))
    return Rc, D, T, res, mism, cor_check, scale, s.min()

def states(g, axis, kind, rng):
    cen = g['cen']; z = cen @ axis; a = np.cross(axis, cen); s2 = 1 - z**2
    if kind == 'solid':
        h = np.ones(len(z)); v = 0.3 * a
    elif kind == 'jet':
        h = 1 - 0.1 * s2**2; v = 0.3 * s2[:, None] * a
    elif kind == 'jet+noise':
        h = 1 - 0.1 * s2**2 + 0.05 * rng.uniform(-1, 1, len(z)); v = 0.3 * s2[:, None] * a + 0.05 * rng.uniform(-1, 1, cen.shape)
    else:  # random
        h = 1 + 0.2 * rng.uniform(-1, 1, len(z)); v = 0.3 * rng.uniform(-1, 1, cen.shape)
    v -= np.einsum('ij,ij->i', v, cen)[:, None] * cen                        # tangent
    return h, v

if __name__ == '__main__':
    Ns = [int(x) for x in sys.argv[1:]] or [8, 16, 32, 64]
    axes = {'polar': np.array([0, 0, 1.0]), 'tilt30': np.array([0, -np.sin(np.pi/6), np.cos(np.pi/6)])}
    rng = np.random.default_rng(20261203)
    print(f"{'axis':>6} {'N':>3} {'state':>10} {'c0':>3} | {'R_c':>10} {'D':>10} {'T':>10} | {'off':>10} {'transport':>10} {'full':>10} | {'mismatch':>9} {'cor_id':>8}")
    t0 = time.time()
    for N in Ns:
        g = build(N)
        for an, axis in axes.items():
            for kind in ['solid', 'jet', 'jet+noise', 'random']:
                h, v = states(g, axis, kind, rng)
                for c0 in ([0.0, 1.0] if kind in ('jet+noise', 'random') else [1.0]):
                    Rc, D, T, res, mism, cid, sc, smin = stage(g, axis, h, v, c0)
                    print(f"{an:>6} {N:3d} {kind:>10} {c0:3.0f} | {Rc/sc:10.3e} {D/sc:10.3e} {T/sc:10.3e} | {res['off']/sc:10.3e} {res['transport']/sc:10.3e} {res['full']/sc:10.3e} | {mism/sc:9.1e} {cid:8.1e}")
    print(f"# {time.time()-t0:.0f} s, numpy {np.__version__}, python {sys.version.split()[0]}")
