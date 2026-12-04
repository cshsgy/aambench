"""Chapter 01: the continuous AAM identities, checked with sympy.
Spherical coordinates (lambda, phi, r), velocity (u, v, w), rotation Omega about z, s = r cos phi,
L = s (u + Omega s).  Material derivatives: Dr/Dt = w, Dphi/Dt = v/r, so Ds/Dt = w cos phi - v sin phi.
The zonal momentum equation with deep metric terms and the full Coriolis force is
  Du/Dt = (u v tan phi - u w)/r + 2 Omega v sin phi - 2 Omega w cos phi - (1/(rho s)) dp/dlambda .
Prints the residual DL/Dt + (1/rho) dp/dlambda for (1) full Coriolis + deep metric, (2) traditional Coriolis
(no 2 Omega w cos phi) + deep metric, (3) traditional Coriolis + shallow metric (r -> a, no uw/r, no w cos phi in Ds/Dt)."""
import sympy as sp
r, phi, u, v, w, Om, rho, p_lam = sp.symbols('r phi u v w Omega rho p_lambda', real=True)
a = sp.symbols('a', positive=True)
s = r*sp.cos(phi); Ds = w*sp.cos(phi) - sp.sin(phi)*v
Du = (u*v*sp.tan(phi) - u*w)/r + 2*Om*v*sp.sin(phi) - 2*Om*w*sp.cos(phi) - p_lam/(rho*s)
res = lambda s_, Du_, Ds_: sp.simplify(s_*Du_ + (u + 2*Om*s_)*Ds_ + p_lam/rho)
print('full Coriolis, deep metric:        DL/Dt + p_lambda/rho =', res(s, Du, Ds))
print('traditional Coriolis, deep metric: DL/Dt + p_lambda/rho =', res(s, Du + 2*Om*w*sp.cos(phi), Ds))
s_sh = a*sp.cos(phi); Ds_sh = -sp.sin(phi)*v
Du_sh = u*v*sp.tan(phi)/a + 2*Om*v*sp.sin(phi) - p_lam/(rho*s_sh)
print('traditional Coriolis, shallow:     DL/Dt + p_lambda/rho =', res(s_sh, Du_sh, Ds_sh))
print('sympy', sp.__version__)
