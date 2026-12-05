"""Model error vs identifiability vs optimisation (heterogeneous data, n zones). NumPy only.

1. Nonlinear least squares on h itself (Gauss-Newton on r_i = 1/k_i, several starting points),
   with and without the downstream condition h(L) = hL: same objective on h as asked,
   and a check that the minimum found is the same from every start.
2. Interface-only identification: one piezometer exactly at each interface (plus the known
   reservoir levels and q): k_eq_i = 2 q L_i / (h_i^2 - h_{i+1}^2). No model error there.
3. Sensitivity matrix J_ji = d h(x_j) / d k_i at k_eq, Cramer-Rao standard deviations
   sigma * sqrt(diag((J^T J)^-1)) and the implied correlations between zones.

Example:
    python src/heterogeneous/model_error_analysis.py --sigma-logk 0.3
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]            # repository root
sys.path.insert(0, str(ROOT / "src" / "core"))        # shared modules (analytic, heterogeneous)
import argparse

import numpy as np
from heterogeneous import HeterogeneousSite
from ls_baseline_n import x_obs_layout, design

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--lengths", type=float, nargs="+", default=[3.0, 4.0, 3.0])
p.add_argument("--ks", type=float, nargs="+", default=[2.0, 0.5, 1.0])
p.add_argument("--h0", type=float, default=6.0)
p.add_argument("--hL", type=float, default=1.0)
p.add_argument("--obs-per-zone", type=int, nargs="+", default=[6])
p.add_argument("--n-obs", type=int, default=8)
p.add_argument("--sigma", type=float, default=0.02)
p.add_argument("--sigma-logk", type=float, default=0.3)
p.add_argument("--corr-len", type=float, default=0.5)
p.add_argument("--field-seed", type=int, default=0)
p.add_argument("--seeds", type=int, default=20)
a = p.parse_args()
if len(a.obs_per_zone) == 1:
    a.obs_per_zone = a.obs_per_zone * len(a.lengths)

L = np.array(a.lengths)
edges = np.concatenate([[0.0], np.cumsum(L)])
S = HeterogeneousSite(a.lengths, a.ks, a.h0, a.hL, a.sigma_logk, a.corr_len, a.field_seed)
q, keq = S.q, S.k_eq
x = x_obs_layout(a, edges)
A = design(x, edges)
Rt = np.sum(L / keq)
print(f"sigma_logk = {a.sigma_logk}   target k_eq = {np.round(keq, 4)}   q = {q:.4f}")


def h_model(r):
    return np.sqrt(np.maximum(a.h0**2 - 2 * q * A @ r, 1e-12))


def gauss_newton(hobs, r0, bc, iters=100):
    """min sum (hobs - h_model(r))^2, optionally s.t. sum L_i r_i = (h0^2 - hL^2)/(2q)."""
    r = r0.copy()
    c = (a.h0**2 - a.hL**2) / (2 * q)
    n = len(r)
    for _ in range(iters):
        hm = h_model(r)
        res = hobs - hm
        Jr = -(q * A) / hm[:, None]                    # d h / d r
        if bc:
            K = np.zeros((n + 1, n + 1)); K[:n, :n] = Jr.T @ Jr; K[:n, n] = L; K[n, :n] = L
            rhs = np.concatenate([Jr.T @ res, [c - L @ r]])
            dr = np.linalg.solve(K, rhs)[:n]
        else:
            dr = np.linalg.lstsq(Jr, res, rcond=None)[0]
        r = np.maximum(r + dr, 1e-6)
        if np.max(np.abs(dr)) < 1e-14:
            break
    return r, np.sum((hobs - h_model(r))**2)


print("1. Nonlinear least squares on h (Gauss-Newton, 5 starting points per seed)")
h_true = S.h(x)
starts = [np.full(len(L), 1.0), 1 / keq, np.full(len(L), 0.2), np.full(len(L), 5.0),
          np.array([3.0, 0.3, 2.0][:len(L)] + [1.0] * max(0, len(L) - 3))]
for bc in (False, True):
    K, spread, n_ok, n_all = [], 0.0, 0, 0
    for seed in range(a.seeds):
        hobs = h_true + np.random.default_rng(seed).normal(0, a.sigma, len(x))
        sols = [gauss_newton(hobs, s, bc) for s in starts]
        ks_s = np.array([1 / r for r, _ in sols])
        f = np.array([fv for _, fv in sols])
        best = np.argmin(f)
        ok = f <= f[best] * (1 + 1e-8) + 1e-14            # starts that reach the best objective
        n_ok += ok.sum(); n_all += len(f)
        spread = max(spread, np.max(np.abs(ks_s[ok] - ks_s[best]) / ks_s[best]))
        K.append(ks_s[best])
    K = np.array(K)
    R = (L / K).sum(1)
    print(f"   {'with h(L)=hL' if bc else 'free        '}: bias % = {np.round(100 * (K.mean(0) / keq - 1), 2)}"
          f"   rel. std % = {np.round(100 * K.std(0, ddof=1) / keq, 2)}"
          f"   total resistance {100 * (R.mean() / Rt - 1):+.2f}%"
          f"\n      {n_ok}/{n_all} starts reach the best objective; max rel. diff between them = {spread:.1e}")

print("2. Interface-only identification (one piezometer at each interface, same noise level)")
xi = edges[1:-1]
hi_true = S.h(xi)
K = []
for seed in range(a.seeds):
    hi = hi_true + np.random.default_rng(seed).normal(0, a.sigma, len(xi))
    hh = np.concatenate([[a.h0], hi, [a.hL]])
    K.append(2 * q * L / (hh[:-1]**2 - hh[1:]**2))
K = np.array(K)
print(f"   noise-free: k = {np.round(2 * q * L / (np.concatenate([[a.h0], hi_true])**2 - np.concatenate([hi_true, [a.hL]])**2), 4)}")
print(f"   with noise: bias % = {np.round(100 * (K.mean(0) / keq - 1), 2)}   rel. std % = "
      f"{np.round(100 * K.std(0, ddof=1) / keq, 2)}")

print("3. Sensitivity matrix at k_eq and Cramer-Rao bound (piezometers above)")
r = 1 / keq
hm = h_model(r)
J = (q * A / hm[:, None]) * (r**2)[None, :]          # dh/dk_i = dh/dr_i * dr_i/dk_i, dr/dk = -r^2
Finv = np.linalg.inv(J.T @ J) * a.sigma**2
sd = np.sqrt(np.diag(Finv))
C = Finv / np.outer(sd, sd)
print(f"   column norms |dh/dk_i| = {np.round(np.linalg.norm(J, axis=0), 3)}")
print(f"   Cramer-Rao rel. std %  = {np.round(100 * sd / keq, 2)}")
print("   implied correlations: " + "  ".join(f"rho_{i+1}{j+1} = {C[i, j]:+.2f}"
                                             for i in range(len(L)) for j in range(i + 1, len(L))))
