"""Least-squares baseline for n zones, on the same data as pinn_inverse_torch_n.py.

Model (piecewise-constant k, Dupuit, horizontal bed):
    h0^2 - h(x)^2 = 2 q sum_i r_i * |[0, x] inter zone i|,   r_i = 1 / k_i,
which is LINEAR in the unknowns r_i. The discharge q is assumed measured, as in the PINN.
Two variants:
  - free : weighted least squares on h0^2 - h_obs^2 (weights 1/(2 h_obs)^2, since
           var(h^2) ~ (2 h sigma)^2);
  - bc   : same, with the downstream condition h(L) = hL imposed exactly, i.e.
           sum_i L_i r_i = (h0^2 - hL^2) / (2 q)  (total resistance fixed).
The data (piezometer layout, noise seeds, heterogeneous field) are identical to the PINN's,
seed for seed. NumPy only.

Example:
    python src/heterogeneous/ls_baseline_n.py --lengths 3 4 3 --ks 2 0.5 1 --obs-per-zone 6 --sigma-logk 0.3
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]            # repository root
sys.path.insert(0, str(ROOT / "src" / "core"))        # shared modules (analytic, heterogeneous)
import argparse
import json

import numpy as np
from heterogeneous import HeterogeneousSite


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lengths", type=float, nargs="+", default=[4.0, 6.0])
    p.add_argument("--ks", type=float, nargs="+", default=[2.0, 0.5])
    p.add_argument("--h0", type=float, default=6.0)
    p.add_argument("--hL", type=float, default=1.0)
    p.add_argument("--n-obs", type=int, default=8)
    p.add_argument("--obs-per-zone", type=int, nargs="+", default=None)
    p.add_argument("--sigma", type=float, default=0.02)
    p.add_argument("--sigma-logk", type=float, default=0.0)
    p.add_argument("--corr-len", type=float, default=0.5)
    p.add_argument("--field-seed", type=int, default=0)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--out", type=str, default=None)
    a = p.parse_args()
    if a.obs_per_zone is not None and len(a.obs_per_zone) == 1:
        a.obs_per_zone = a.obs_per_zone * len(a.lengths)
    return a


def x_obs_layout(a, edges_m):
    """Same piezometer positions as make_data() in pinn_inverse_torch_n.py."""
    n = len(a.lengths)
    if a.obs_per_zone is not None:
        return np.concatenate([np.linspace(edges_m[i], edges_m[i + 1], a.obs_per_zone[i] + 2)[1:-1]
                               for i in range(n)])
    return np.linspace(0.5, edges_m[-1] - 0.5, a.n_obs)


def design(x, edges_m):
    """A[j, i] = length of [0, x_j] inside zone i."""
    lo, hi = edges_m[:-1][None, :], edges_m[1:][None, :]
    return np.clip(x[:, None], lo, hi) - lo


def fit(x, h, a, q, edges_m, constrained):
    L = np.diff(edges_m)
    A = 2.0 * q * design(x, edges_m)
    y = a.h0**2 - h**2
    w = 1.0 / (2.0 * np.maximum(h, 1e-6))             # 1 / std of h^2 (up to sigma)
    Aw, yw = A * w[:, None], y * w
    if not constrained:
        r, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    else:                                             # equality-constrained LS (KKT system)
        n = len(L)
        K = np.zeros((n + 1, n + 1))
        K[:n, :n] = Aw.T @ Aw
        K[:n, n] = L; K[n, :n] = L
        rhs = np.concatenate([Aw.T @ yw, [(a.h0**2 - a.hL**2) / (2.0 * q)]])
        r = np.linalg.solve(K, rhs)[:n]
    return 1.0 / r


if __name__ == "__main__":
    a = parse_args()
    edges_m = np.concatenate([[0.0], np.cumsum(a.lengths)])
    site = HeterogeneousSite(a.lengths, a.ks, a.h0, a.hL, a.sigma_logk, a.corr_len, a.field_seed)
    target = site.k_eq
    x = x_obs_layout(a, edges_m)
    h_true = site.h(x)
    res = {"free": [], "bc": []}
    for seed in range(a.seeds):
        rng = np.random.default_rng(seed)              # same noise as the PINN for this seed
        h = h_true + rng.normal(0, a.sigma, len(x))
        res["free"].append(fit(x, h, a, site.q, edges_m, False))
        res["bc"].append(fit(x, h, a, site.q, edges_m, True))
    print(f"sigma_logk = {a.sigma_logk}, q = {site.q:.4f}, target k_eq = {np.round(target, 4)}")
    Rt = np.sum(np.array(a.lengths) / target)
    out = {"k_target": target.tolist(), "q": site.q, "settings": vars(a)}
    for name, K in res.items():
        K = np.array(K)
        m, s = K.mean(0), K.std(0, ddof=1)
        R = (np.array(a.lengths) / K).sum(1)
        bias = 100 * (m / target - 1)
        print(f"  LS {name:4s}: bias % = {np.round(bias, 2)}   rel. std % = "
              f"{np.round(100 * s / target, 2)}   total resistance error = "
              f"{100 * (R.mean() / Rt - 1):+.2f}%")
        out[name] = {"k_mean": m.tolist(), "k_std": s.tolist(), "runs": K.tolist()}
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
        print("results written to", a.out)
