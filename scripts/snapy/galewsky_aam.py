#!/usr/bin/env python3
"""Galewsky, Scott & Polvani (2004) barotropic jet on the cubed sphere: AAM drift of snapy's modes
when the flow is not zonal about a mirror-plane axis (Tianhao's item 6, 2026-12-10).

Deck: the Williamson-2 deck of w2_convergence.py (shallow water, weno5 without scale or shock,
shallow-roe yz, rk3 cfl 0.5, Omega 7.292e-5, one block per panel), initial state the balanced
zonal jet of Galewsky et al. (u_max 80 m/s between phi0 = pi/7 and pi/2 - phi0, g h0 = 9.80616e4)
with the standard height bump (g h_hat = 9.80616 * 120, alpha 1/3, beta 1/15, centred at
lambda = 0, phi2 = pi/4) unless --no-bump. Diagnostics per step: the absolute-AAM drift as in
w2_convergence.py; every --every steps the rms departure of phi from its zonal (1-degree-bin,
area-weighted) mean relative to g h0 ("asym"), which measures how far the flow is from zonal, and
the phi error against the initial state (meaningful only without the bump, where the jet is steady).

  python galewsky_aam.py --mode full --nx 32 --days 20 --out results/snapy/galewsky
  python galewsky_aam.py --summary results/snapy/galewsky
"""
import argparse, gc, glob, json, math, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w2_convergence as w2

G = 9.80616
GH0 = G * 1.0e4
UMAX = 80.0
PHI0 = math.pi / 7.0
PHI1 = math.pi / 2.0 - PHI0
EN = math.exp(-4.0 / (PHI1 - PHI0) ** 2)
GH_HAT = G * 120.0
ALPHA, BETA, PHI2 = 1.0 / 3.0, 1.0 / 15.0, math.pi / 4.0


def u_jet(phi):
    phi = np.asarray(phi, dtype=np.float64)
    u = np.zeros_like(phi)
    m = (phi > PHI0) & (phi < PHI1)
    u[m] = UMAX / EN * np.exp(1.0 / ((phi[m] - PHI0) * (phi[m] - PHI1)))
    return u


def gh_balanced(omega, a, n=200001):
    """g h(phi) on a fine latitude grid from gradient-wind balance, integrated from the south pole."""
    phi = np.linspace(-math.pi / 2, math.pi / 2, n)
    u = u_jet(phi)
    f = 2.0 * omega * np.sin(phi)
    integrand = a * u * (f + np.tan(phi) * u / a)
    integrand[~np.isfinite(integrand)] = 0.0
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(phi))])
    return phi, GH0 - cum


def state(blocks, omega, a, bump=True):
    from snapy import kIDN, kIV2, kIV3
    phi_grid, gh_grid = gh_balanced(omega, a)
    mesh_vars = []
    for block in blocks:
        coord = block.module("coord")
        w = dict(block.named_buffers())["hydro.D"].clone().zero_()
        lat = coord.buffer("latitude").to(w)
        lon = coord.buffer("longitude").to(w)
        k = coord.buffer("aam_k_c").to(w)  # contravariant z x r_hat, |k| = cos(lat)
        latn = lat.cpu().numpy()
        gh = torch.from_numpy(np.interp(latn, phi_grid, gh_grid)).to(w)
        if bump:
            lam = torch.remainder(lon + math.pi, 2.0 * math.pi) - math.pi
            gh = gh + GH_HAT * torch.cos(lat) * torch.exp(-(lam / ALPHA) ** 2) * torch.exp(-((PHI2 - lat) / BETA) ** 2)
        u = torch.from_numpy(u_jet(latn)).to(w)
        fac = u / torch.clamp(torch.cos(lat), min=1.0e-12)  # u(phi) along the zonal direction
        w[kIDN] = gh
        w[kIV2] = fac * k[1]
        w[kIV3] = fac * k[2]
        mesh_vars.append({"hydro_w": w})
    return mesh_vars


def asymmetry(blocks, mesh_vars, nbins=180):
    """rms over interior cells of phi - zonal mean of phi in 1-degree latitude bins (area weighted), / GH0."""
    from snapy import kIDN
    lats, phis, vols = [], [], []
    for ib, b in enumerate(blocks):
        sl = w2.interior(b)
        coord = b.module("coord")
        lats.append(coord.buffer("latitude").double()[sl].reshape(-1).cpu().numpy())
        phis.append(mesh_vars[ib]["hydro_u"][kIDN].double()[sl].reshape(-1).cpu().numpy())
        vols.append(coord.cell_volume().double()[sl].reshape(-1).cpu().numpy())
    lat, phi, vol = np.concatenate(lats), np.concatenate(phis), np.concatenate(vols)
    idx = np.clip(((lat + math.pi / 2) / math.pi * nbins).astype(int), 0, nbins - 1)
    num = np.bincount(idx, weights=vol * phi, minlength=nbins)
    den = np.bincount(idx, weights=vol, minlength=nbins)
    zonal = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    d = phi - zonal[idx]
    return math.sqrt(float((vol * d * d).sum() / vol.sum())) / GH0


def summary(d):
    runs = {}
    for p in sorted(glob.glob(os.path.join(d, "galewsky_*_C*.json"))):
        r = json.load(open(p)); runs[(r["mode"], r["nx"])] = r
    modes = [m for m in ("off", "transport", "full", "full+closure") if any(k[0] == m for k in runs)]
    nxs = sorted({k[1] for k in runs})
    r0 = next(iter(runs.values()))
    print("Galewsky jet, %g days, bump %s, snapy %s, torch %s, device %s" % (r0["days"], r0["bump"], r0["snapy"], r0["torch"], r0["device"]))
    print("%-12s %4s %4s %7s %10s %10s %12s %12s %9s %7s" % ("mode", "C", "io", "cycles", "asym_0", "asym_end", "dL/L_end", "dL/L_max", "dM/M", "wall_s"))
    for m in modes:
        for nx in nxs:
            r = runs.get((m, nx))
            if r:
                print("%-12s %4d %4s %7d %10.3e %10.3e %+12.3e %12.3e %9.1e %7.0f" % (m, nx, r["interp_order"], r["cycles"], r["series"][0]["asym"],
                      r["series"][-1]["asym"], r["dL_over_L_end"], r["dL_over_L_max"], r["dM_over_M"], r["wall_s"]))
    print("\nAAM drift of off over the mode, by end value / by per-step max")
    for m in modes:
        if m == "off":
            continue
        row = []
        for nx in nxs:
            a, b = runs.get(("off", nx)), runs.get((m, nx))
            if a and b:
                if "closure" in m:
                    row.append("C%d at round-off" % nx); continue
                row.append("C%d %.1fx / %.1fx" % (nx, abs(a["dL_over_L_end"]) / abs(b["dL_over_L_end"]), a["dL_over_L_max"] / b["dL_over_L_max"]))
        print("%-12s %s" % (m, "   ".join(row)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="full", choices=["off", "transport", "full"])
    ap.add_argument("--nx", type=int, default=32)
    ap.add_argument("--days", type=float, default=20.0)
    ap.add_argument("--interp-order", type=int, default=None, help="default: 4 for transport and full, unset (2) for off")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=".")
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--closure", action="store_true")
    ap.add_argument("--no-bump", action="store_true", help="unperturbed balanced jet (steady state: balance check)")
    ap.add_argument("--snapy-sha", default=os.environ.get("SNAPY_SHA", ""))
    ap.add_argument("--summary", default=None, help="summarise a results directory and exit")
    args = ap.parse_args(argv)
    if args.summary:
        summary(args.summary); return
    torch.set_default_dtype(torch.float64)
    io = args.interp_order if args.interp_order is not None else (None if args.mode == "off" else 4)
    cfg = w2.sw_config(args.mode, args.nx, interp_order=io)
    if args.closure:
        cfg["dynamics"]["conserve-axial-momentum-closure"] = True
    mesh, blocks = w2.build(cfg, args.device)
    from snapy import kIDN
    mesh_vars, _ = mesh.initialize(state(blocks, w2.SW_OMEGA, w2.A_EARTH, bump=not args.no_bump))
    intg = blocks[0].module("intg")
    phi0 = [mesh_vars[ib]["hydro_u"][kIDN].double()[w2.interior(b)].clone() for ib, b in enumerate(blocks)]
    l0, m0 = w2.aam(blocks, mesh_vars, w2.SW_OMEGA), w2.mass(blocks, mesh_vars)
    t, cycle, drift_max, series = 0.0, 0, 0.0, []
    t0 = time.time(); tend = args.days * w2.DAY

    def record(dt, d):
        linf, l2 = w2.phi_error(blocks, mesh_vars, phi0)
        linf, l2 = linf * w2.SW_PHI0 / GH0, l2 * w2.SW_PHI0 / GH0  # phi_error normalises by the W2 phi0; renormalise to g h0
        asym = asymmetry(blocks, mesh_vars)
        series.append({"cycle": cycle, "t_days": t / w2.DAY, "dt": dt, "dL_over_L": d, "asym": asym,
                       "phi_linf": linf, "phi_l2": l2, "dM_over_M": (w2.mass(blocks, mesh_vars) - m0) / m0})
        print("cycle %6d  t %7.3f d  dt %8.2f  dL/L %+.3e  |dL/L|max %.3e  asym %.3e  Linf %.3e  L2 %.3e  (%.0f s)"
              % (cycle, t / w2.DAY, dt, d, drift_max, asym, linf, l2, time.time() - t0), flush=True)
    record(0.0, 0.0)
    while t < tend - 1.0e-9:
        cycle += 1
        mesh.set_cycle(cycle)
        dt = mesh.max_time_step(mesh_vars)
        if t + dt > tend:
            dt = tend - t
        for stage in range(len(intg.stages)):
            mesh.forward(mesh_vars, dt, stage)
        if mesh.check_redo(mesh_vars) != 0:
            raise RuntimeError("step rejected at cycle %d" % cycle)
        t += dt
        l = w2.aam(blocks, mesh_vars, w2.SW_OMEGA)
        d = (l - l0) / l0
        if not math.isfinite(d):
            raise RuntimeError("non-finite AAM at cycle %d" % cycle)
        drift_max = max(drift_max, abs(d))
        if cycle % args.every == 0 or t >= tend - 1.0e-9:
            record(dt, d)
    import snapy
    out = {"mode": args.mode + ("+closure" if args.closure else ""), "nx": args.nx, "interp_order": io, "days": args.days,
           "bump": not args.no_bump, "device": args.device, "snapy": getattr(snapy, "__version__", "?"), "snapy_sha": args.snapy_sha,
           "torch": torch.__version__, "omp_threads": os.environ.get("OMP_NUM_THREADS", ""), "argv": sys.argv[1:],
           "cycles": cycle, "L0": l0, "dL_over_L_end": (w2.aam(blocks, mesh_vars, w2.SW_OMEGA) - l0) / l0, "dL_over_L_max": drift_max,
           "phi_linf": series[-1]["phi_linf"], "phi_l2": series[-1]["phi_l2"], "asym_end": series[-1]["asym"],
           "dM_over_M": (w2.mass(blocks, mesh_vars) - m0) / m0, "wall_s": time.time() - t0, "series": series}
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "galewsky_%s%s_C%d.json" % (out["mode"], "" if out["bump"] else "_nobump", args.nx))
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("SUMMARY %s C%d io%s %g d bump=%s: cycles %d, dL/L end %+.3e, max %.3e, asym %.3e -> %.3e, phi Linf %.3e, dM/M %.1e, %.0f s -> %s"
          % (out["mode"], args.nx, io, args.days, out["bump"], cycle, out["dL_over_L_end"], drift_max, series[0]["asym"], series[-1]["asym"],
             series[-1]["phi_linf"], out["dM_over_M"], out["wall_s"], path), flush=True)
    del mesh, blocks, mesh_vars
    gc.collect()


if __name__ == "__main__":
    main()
