"""Checks of the heterogeneous data generator (independent of the PINN).

1. Quadrature: int dx/k against a closed form, k(x) = k0 exp(a x), for which
   int_0^L dx/k = (1 - exp(-a L)) / (a k0); the error must fall as 1/n^2.
2. Forward solution: the free surface of the generator against an independent RK4
   integration of dh/dx = -q / (k(x) h) on the same field (interface heads, h(L) = hL).
3. Field statistics: mean, variance and correlation at lag ell_c over many realisations
   (pooled over all realisations and all grid points).
4. Grid refinement of ONE realisation: the field is drawn on a very fine grid with the exact
   AR(1) recursion of the exponential covariance, then subsampled to coarser grids, so that
   every grid sees the same field; k_eq, q and h(x) must converge.
5. Interfaces: h continuous on both sides, and the flux -k h dh/dx equal to q on both sides.
Uses NumPy only.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]            # repository root
sys.path.insert(0, str(ROOT / "src" / "core"))        # shared modules (analytic, heterogeneous)
import numpy as np
from heterogeneous import HeterogeneousSite, make_field, cumtrapz

print("1. Quadrature convergence (closed form, k(x) = k0 exp(a x))")
k0, a, L = 1.0, 0.5, 3.0
exact = (1 - np.exp(-a * L)) / (a * k0)     # int_0^L dx/k
for ppm in [50, 100, 200, 400, 800]:
    x = np.linspace(0, L, int(L * ppm) + 1)
    k = k0 * np.exp(a * x)
    num = cumtrapz(1 / k, x)[-1]
    print(f"   {ppm:4d} pts/m   rel. error on int dx/k = {abs(num - exact) / exact:.2e}")

print("2. Forward solution vs independent RK4 (sigma_logk = 0.3, field seed 0)")
lengths, ks, h0, hL = [3.0, 4.0, 3.0], [2.0, 0.5, 1.0], 6.0, 1.0
S = HeterogeneousSite(lengths, ks, h0, hL, 0.3, 0.5, 0)
# RK4 on the generator's grid, zone by zone. Between grid points the field is defined
# by linear interpolation of 1/k (the convention of the trapezoidal rule).
h = h0
heads = [h0]
for xz, kz in zip(S.xs, S.ks_x):
    for j in range(len(xz) - 1):
        dx = xz[j + 1] - xz[j]
        kl, kr = kz[j], kz[j + 1]
        km = 2.0 / (1.0 / kl + 1.0 / kr)          # 1/k linear: midpoint value
        f = lambda hh, kk: -S.q / (kk * hh)
        k1 = f(h, kl); k2 = f(h + 0.5 * dx * k1, km)
        k3 = f(h + 0.5 * dx * k2, km); k4 = f(h + dx * k3, kr)
        h = h + dx / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    heads.append(h)
edges = np.concatenate([[0], np.cumsum(lengths)])
gen = [S.h([e])[0] for e in edges]
for e, hr, hg in zip(edges, heads, gen):
    print(f"   x = {e:4.1f} m   RK4 h = {hr:.6f}   generator h = {hg:.6f}   diff = {abs(hr - hg):.1e}")
print(f"   h(L) target = {hL}, RK4 gives {heads[-1]:.6f}")

print("3. Field statistics (2000 realisations, one 3 m zone, ell_c = 0.5 m)")
rng = np.random.default_rng(1)
G = []
for _ in range(2000):
    x, k, _, _ = make_field([3.0], [1.0], 1.0, 0.5, rng)
    G.append(np.log(k))
G = np.array(G)
lag = int(round(0.5 * 200))
c = np.mean(G[:, :-lag] * G[:, lag:])
print("   (pooled over all realisations and all points; correlation = mean of g(x) g(x + ell_c))")
print(f"   mean of g = {G.mean():+.3f} (expected 0), variance = {G.var():.3f} (expected 1), "
      f"corr at lag ell_c = {c:.3f} (expected exp(-1) = {np.exp(-1):.3f})")

print("4. Grid refinement of one realisation (AR(1) sampling, then subsampling)")
from heterogeneous import resistance, surface, k_equivalent
def ar1_field(lengths, ks, s_logk, ell, ppm, rng):
    xs, kx, x0 = [], [], 0.0
    for Li, ki in zip(lengths, ks):
        n = int(round(Li * ppm)) + 1
        x = np.linspace(x0, x0 + Li, n)
        rho = np.exp(-(x[1] - x[0]) / ell)
        g = np.empty(n); g[0] = rng.standard_normal()
        for j in range(1, n):
            g[j] = rho * g[j - 1] + np.sqrt(1 - rho**2) * rng.standard_normal()
        xs.append(x); kx.append(ki * np.exp(s_logk * g)); x0 += Li
    return xs, kx
fine = 3200
xs_f, ks_f = ar1_field(lengths, ks, 0.3, 0.5, fine, np.random.default_rng(7))
x_check = np.linspace(0.25, 9.75, 39)
rows = []
for ppm in [100, 200, 400, 800, 1600, 3200]:
    st = fine // ppm
    xs, kx = [x[::st] for x in xs_f], [k[::st] for k in ks_f]
    keq = k_equivalent(lengths, xs, kx)
    q, xg, hg = surface(xs, kx, h0, hL)
    order = np.argsort(xg, kind="stable")
    hc = np.interp(x_check, xg[order], hg[order])
    rows.append((ppm, keq, q, hc))
keq_r, q_r, h_r = rows[-1][1], rows[-1][2], rows[-1][3]
for ppm, keq, q, hc in rows:
    print(f"   {ppm:5d} pts/m   max rel. diff k_eq = {np.max(np.abs(keq / keq_r - 1)):.1e}   "
          f"rel. diff q = {abs(q / q_r - 1):.1e}   max |dh| = {np.max(np.abs(hc - h_r)):.1e} m")

print("5. Interfaces (sigma_logk = 0.3, field seed 0)")
x_all, h_all = S.xg, S.hg
i0 = 0
for z in range(len(S.xs) - 1):
    n = len(S.xs[z])
    xl, hl, kl = S.xs[z], S.hg[i0:i0 + n], S.ks_x[z]
    xr, hr, kr = S.xs[z + 1], S.hg[i0 + n:i0 + n + len(S.xs[z + 1])], S.ks_x[z + 1]
    # one-sided flux at the interface: 1/k linear => q = -(h^2)' / (2 (1/k)) averaged on the last cell
    ql = -(hl[-1]**2 - hl[-2]**2) / (2 * (xl[-1] - xl[-2])) / (0.5 * (1 / kl[-1] + 1 / kl[-2]))
    qr = -(hr[1]**2 - hr[0]**2) / (2 * (xr[1] - xr[0])) / (0.5 * (1 / kr[0] + 1 / kr[1]))
    print(f"   x = {xl[-1]:.1f} m   h left = {hl[-1]:.10f}   h right = {hr[0]:.10f}   "
          f"q left = {ql:.8f}   q right = {qr:.8f}   q = {S.q:.8f}")
    i0 += n
