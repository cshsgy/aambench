"""R_c = <m, e>_V of the smooth zonal jet about mirror-plane and generic axes (one Rusanov stage, c0 = 1).

Driver proposed by L. Li in the review of PR #5 (item 1); uses the committed functions of seam_pin.py and
budget_dissipative.py unchanged. Run from the repo root: python -I scripts/geometry/rc_generic_axis.py
Reports Rc/sc, D/sc, T/sc and the identity mismatch per unit Omega * sum V h |v| (the paper's unit).
"""
import os, sys, platform
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from seam_pin import build
from budget_dissipative import stage, states

u = lambda v: np.asarray(v, float) / np.linalg.norm(v)
Rx = lambda t: np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
Ry = lambda t: np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
axes = {'polar': u([0, 0, 1]),
        'tilt30': np.array([0, -np.sin(np.pi / 6), np.cos(np.pi / 6)]),
        'diag (1,1,2)': u([1, 1, 2]),
        'gen (1,2,3)': u([1, 2, 3]),
        'gen (.2,-.5,.84)': u([.2, -.5, .84]),
        'gen 30x+10y': Ry(np.radians(10)) @ Rx(np.radians(30)) @ np.array([0, 0, 1.])}
print("# axis  N  state  Rc  D  T  mism, per unit Omega sum V h |v|; jet h = 1 - 0.1 s^4, v = 0.3 s^2 (axis x x); Rusanov c0 = 1")
rng = np.random.default_rng(0)
for N in (8, 16, 32, 64):
    g = build(N)
    for name, ax in axes.items():
        for kind in ('solid', 'jet'):
            h, v = states(g, ax, kind, rng)
            Rc, D, T, res, mism, cid, sc, smin = stage(g, ax, h, v, 1.0)
            print(f"{name:>16} {N:3d} {kind:>5} Rc={Rc/sc:+.3e} D={D/sc:+.3e} T={T/sc:+.3e} mism={mism/sc:.1e}")
print(f"# numpy {np.__version__}, python {platform.python_version()}; axes: polar (0,0,1), tilt30 (0,-1/2,sqrt3/2), diag (1,1,2)/sqrt6 lie in cube mirror planes; gen (1,2,3)/sqrt14, (0.2,-0.5,0.84)/|.|, R_y(10deg) R_x(30deg) z = (0.1504,-0.5000,0.8529) lie in none")
print("# reproduce: python -I scripts/geometry/rc_generic_axis.py > results/geometry/rc_generic_axis.txt  (about 3 s on CPU); the numbers are those of the last commit that modifies this file: git log -1 --format=%H -- results/geometry/rc_generic_axis.txt")
