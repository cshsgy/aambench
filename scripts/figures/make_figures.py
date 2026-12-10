"""Figures for the paper, from the committed results files only (no recomputation).
  fig_seam_defect  : row-0 / row-1 / interior max of the pinned-force defect vs N, three stencils (seam_pin_6pt.txt)
  fig_w2_ladder    : Williamson-2 at 62 d, phi Linf error and per-step-max AAM drift vs C, four modes (results/snapy/w2/*.json)
  fig_budget       : |R_c|, |D|, |T| vs N on the noisy jet, polar axis, c0 = 1 (budget_dissipative.txt)
  fig_galewsky     : Galewsky jet at C64, zonal asymmetry and |dL/L| vs time, four modes (results/snapy/galewsky/*.json)
Usage: python scripts/figures/make_figures.py <out_dir_pdf> [<out_dir_png>]"""
import sys, os, json, glob, re, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'doc', 'figures')
PNG = sys.argv[2] if len(sys.argv) > 2 else None
C = ['#257de0', '#f47230', '#00b894', '#f2a600']      # categorical slots 1-4, fixed order
INK, INK2, GRID = '#1a1a1a', '#6b6b6b', '#e4e4e4'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'lines.linewidth': 1.6,
                     'lines.markersize': 5, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
                     'pdf.fonttype': 42})

def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.pdf'))
    if PNG: fig.savefig(os.path.join(PNG, name + '.png'), dpi=200)
    plt.close(fig)

# ---------------------------------------------------------------- fig 1: seam defect
rows = {}
for line in open(os.path.join(ROOT, 'results/geometry/seam_pin_6pt.txt')):
    m = re.match(r'\s*(\d+)\s+(\d)\s+(\w+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)', line)
    if m:
        N, st, gh = int(m[1]), m[2], m[3]
        rows.setdefault((st, gh), []).append((N, float(m[4]), float(m[6]), float(m[8])))
labels = {('2', 'linear'): 'two-point', ('6', 'linear'): 'six-point, linear ghosts', ('6', 'cubic'): 'six-point, cubic ghosts'}
fig, ax = plt.subplots(figsize=(3.6, 3.0), constrained_layout=True)
for i, key in enumerate([('2', 'linear'), ('6', 'linear'), ('6', 'cubic')]):
    a = np.array(rows[key]); N = a[:, 0]
    ax.plot(N, a[:, 1], '-o', color=C[i], label=labels[key])
    ax.plot(N, a[:, 2], '--', color=C[i], marker='o', markerfacecolor='white', markeredgecolor=C[i])
    ax.plot(N, a[:, 3], ':', color=C[i], marker='.', alpha=0.9)
N = np.array([8, 64]); ax.plot(N, 0.037 * (8 / N) ** 2, color=INK2, lw=0.8, ls='-')
ax.text(40, 0.0022, r'$N^{-2}$', color=INK2, fontsize=8)
ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xticks([8, 16, 32, 64]); ax.set_xticklabels(['8', '16', '32', '64'])
ax.set_xlabel('cells per panel edge $N$'); ax.set_ylabel(r'max $|\mathbf{e}|$ in the row  [$\Omega a$]')
ax.text(8.3, 0.29, 'row 0 (solid)', color=INK, fontsize=8, va='bottom')
ax.text(8.3, 0.072, 'row 1 (dashed)', color=INK, fontsize=8, va='bottom')
ax.text(22, 0.0009, 'interior (dotted)', color=INK, fontsize=8, va='top')
ax.legend(loc='lower left', fontsize=7.5, handlelength=2.2)
ax.set_ylim(1e-4, 0.5)
save(fig, 'fig_seam_defect')

# ---------------------------------------------------------------- fig 2: W2 ladder
runs = {}
for f in glob.glob(os.path.join(ROOT, 'results/snapy/w2/w2_*.json')):
    d = json.load(open(f)); runs.setdefault(d['mode'], {})[d['nx']] = d
modes = ['off', 'transport', 'full', 'full+closure']; names = {'off': 'off', 'transport': 'transport', 'full': 'full', 'full+closure': 'full + closure'}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True)
for i, m in enumerate(modes):
    if m not in runs: continue
    nx = np.array(sorted(runs[m])); e = np.array([runs[m][n]['phi_linf'] for n in nx]); dr = np.array([runs[m][n]['dL_over_L_max'] for n in nx])
    mk = dict(color=C[i], label=names[m])
    if m == 'full+closure':
        a1.plot(nx, e, ls='none', marker='o', markerfacecolor='white', markeredgecolor=C[i], label=names[m], zorder=5)
        a2.plot(nx, dr, ls='none', marker='o', markerfacecolor='white', markeredgecolor=C[i], label=names[m], zorder=5)
    else:
        a1.plot(nx, e, '-o', **mk); a2.plot(nx, dr, '-o', **mk)
ref = np.array([16, 96]); a1.plot(ref, 7.36e-3 * (16 / ref) ** 2, color=INK2, lw=0.8); a1.text(45, 1.5e-3, r'$C^{-2}$', color=INK2, fontsize=8)
for ax, yl, t in ((a1, r'$L^\infty$ error of $\phi$ at 62 d  [$\phi_0$]', '(a) height error'), (a2, r'max$_t\,|L(t)-L_0|/|L_0|$', '(b) AAM drift')):
    ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xticks([16, 32, 48, 64, 96]); ax.set_xticklabels(['C16', 'C32', 'C48', 'C64', 'C96'])
    ax.set_xlabel('resolution'); ax.set_ylabel(yl); ax.set_title(t, loc='left', fontsize=9, color=INK)
a1.legend(loc='lower left', fontsize=7.5)
a2.set_ylim(1e-14, 1e-1)
save(fig, 'fig_w2_ladder')

# ---------------------------------------------------------------- fig 3: budget terms
B = {}
for line in open(os.path.join(ROOT, 'results/geometry/budget_dissipative.txt')):
    m = re.match(r'\s*(polar|tilt30)\s+(\d+)\s+(\S+)\s+(\d)\s+\|\s+(\S+)\s+(\S+)\s+(\S+)\s+\|', line)
    if m: B[(m[1], int(m[2]), m[3], int(m[4]))] = (abs(float(m[5])), abs(float(m[6])), abs(float(m[7])))
fig, ax = plt.subplots(figsize=(3.6, 3.0), constrained_layout=True)
Ns = [8, 16, 32, 64]
for i, (nm, lab) in enumerate([(0, r'$|R_c|$'), (1, r'$|D|$'), (2, r'$|T|$')]):
    y = [B[('polar', n, 'jet+noise', 1)][nm] for n in Ns]; ax.plot(Ns, y, '-o', color=C[i], label=lab + ' polar')
    y = [B[('tilt30', n, 'jet+noise', 1)][nm] for n in Ns]; ax.plot(Ns, y, '--', color=C[i], marker='o', markerfacecolor='white', markeredgecolor=C[i], label=lab + ' tilted')
N = np.array([8, 64]); ax.plot(N, 3.4e-2 * (8 / N), color=INK2, lw=0.8); ax.text(44, 4.5e-3, r'$N^{-1}$', color=INK2, fontsize=8)
ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xticks(Ns); ax.set_xticklabels([str(n) for n in Ns])
ax.set_xlabel('cells per panel edge $N$'); ax.set_ylabel(r'budget term  [$\Omega\sum V h |\mathbf{v}|$]')
ax.legend(loc='lower left', fontsize=7, ncol=2, columnspacing=0.8)
save(fig, 'fig_budget')
print('wrote', OUT, 'and', PNG)

# ---------------------------------------------------------------- fig 4: AAM time series at one resolution
fig, (b1, b2) = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True)
nx0 = 32
for i, m in enumerate(modes):
    if m not in runs or nx0 not in runs[m]: continue
    se = runs[m][nx0]['series']; t = np.array([r['t_days'] for r in se]); y = np.array([r['dL_over_L'] for r in se])
    st = dict(ls='none', marker='o', markersize=3, markerfacecolor='white', markeredgecolor=C[i]) if m == 'full+closure' else dict(color=C[i])
    b1.plot(t, y, label=names[m], **st); b2.plot(t, np.abs(y), label=names[m], **st)
b1.axhline(0, color=INK2, lw=0.6); b1.set_ylabel(r'$(L(t)-L_0)/L_0$'); b1.set_title('(a) C32, linear scale', loc='left', fontsize=9, color=INK)
b2.set_yscale('log'); b2.set_ylim(1e-15, 1e-2); b2.set_ylabel(r'$|L(t)-L_0|/|L_0|$'); b2.set_title('(b) C32, log scale', loc='left', fontsize=9, color=INK)
for ax in (b1, b2): ax.set_xlabel('time [days]'); ax.set_xlim(0, 62)
b2.legend(loc='center right', fontsize=7.5)
save(fig, 'fig_aam_series')

# ---------------------------------------------------------------- fig 5: re-weighted seam fluxes, row-0 tangential defect vs N
rowsG = {}; reg = {}; sec = ''; cur = ''
for line in open(os.path.join(ROOT, 'results/geometry/seam_G_candidates.txt')):
    if line.startswith('# Section'): sec = line[10]
    if line.startswith('# --- seamG_reg_'): cur = line.strip()
    m = re.match(r'\s*(\d+)\s+(\S+)\s+\S+\s+\S+\s+\S+\s+\S+\s+\d+\s+\d+\s+\|\s+(\S+)', line)
    if m and line.rstrip().endswith('polar'):
        if sec == 'G':
            if m[2] == 'row0-wide-nf' and (('1-3-10-30_mu1e3.log' in cur) or ('mu1e5_N64' in cur)): reg[int(m[1])] = float(m[3])
        else:
            rowsG.setdefault(m[2], {})[int(m[1])] = float(m[3])
six = {}
for line in open(os.path.join(ROOT, 'results/geometry/seam_pin_6pt.txt')):
    m = re.match(r'\s*(\d+)\s+6\s+linear\s+([\d.]+)', line)
    if m: six[int(m[1])] = float(m[2])
fig, ax = plt.subplots(figsize=(3.6, 3.0), constrained_layout=True)
def ser(d, **kw):
    n = np.array(sorted(d)); y = np.array([max(d[k], 1e-12) for k in n]); ax.plot(n, y, **kw)
ser(rowsG['2pt'], color=C[0], marker='o', label='two-point')
ser(six, color=C[0], marker='o', ls='--', markerfacecolor='white', label='six-point, linear ghosts')
ser(rowsG['row0-wide-nf'], color=C[1], marker='o', label='linear-exact, two rings')
ser(rowsG['row0-w3-qall'], color=C[2], marker='o', label='quadratic-exact, three rings')
if 'row0-w3-qall-fe' in rowsG: ser(rowsG['row0-w3-qall-fe'], color=C[3], marker='o', label=r'bounded $|w|\leq1.5$, with (ii)')
if reg: ser(reg, color=C[1], marker='s', ls='--', markerfacecolor='white', label='regularised linear-exact')
ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xticks([8, 16, 32, 64]); ax.set_xticklabels(['8', '16', '32', '64'])
ax.set_ylim(3e-13, 1); ax.set_xlabel('cells per panel edge $N$'); ax.set_ylabel(r'row-0 max of the tangential defect  [$\Omega a$]')
ax.text(9, 2e-12, 'exact (solver precision)', color=INK2, fontsize=7.5, va='bottom')
ax.text(18, 3e-7, 'N >= 16: inconsistent system,\nsolver-limited values', color=INK2, fontsize=7.5)
ax.legend(loc='lower right', fontsize=7)
save(fig, 'fig_seam_G')

# ---------------------------------------------------------------- fig 6: Galewsky jet at C64, asymmetry and AAM drift vs time
gruns = {}
for fjs in glob.glob(os.path.join(ROOT, 'results/snapy/galewsky/galewsky_*.json')):
    d = json.load(open(fjs)); gruns.setdefault(d['mode'], {})[d['nx']] = d
fig, (g1, g2) = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True)
nxg = 64
for i, m in enumerate(modes):
    if m not in gruns or nxg not in gruns[m]: continue
    se = gruns[m][nxg]['series']; t = np.array([r['t_days'] for r in se]); asym = np.array([r['asym'] for r in se]); y = np.array([abs(r['dL_over_L']) for r in se])
    st = dict(ls='none', marker='o', markersize=3, markerfacecolor='white', markeredgecolor=C[i]) if m == 'full+closure' else dict(color=C[i])
    g1.plot(t, asym, label=names[m], **st); g2.plot(t, y, label=names[m], **st)
g1.set_yscale('log'); g1.set_ylabel(r'rms$(\phi-\bar\phi)/gh_0$'); g1.set_title('(a) C64, departure from zonal', loc='left', fontsize=9, color=INK)
g2.set_yscale('log'); g2.set_ylim(1e-15, 1e-2); g2.set_ylabel(r'$|L(t)-L_0|/|L_0|$'); g2.set_title('(b) C64, AAM drift', loc='left', fontsize=9, color=INK)
for ax in (g1, g2): ax.set_xlabel('time [days]'); ax.set_xlim(0, 20)
g2.legend(loc='center right', fontsize=7.5)
save(fig, 'fig_galewsky')
