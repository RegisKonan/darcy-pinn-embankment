"""Robustness over several realisations of the heterogeneous field (fast baselines only).

For each field seed, the same 20 noise seeds are used for every method:
  - LS free  : least squares on h0^2 - h^2 (weighted), piezometers inside the zones;
  - LS + BC  : same with h(L) = hL imposed (total resistance fixed);
  - interface: one piezometer exactly at each interface, k_eq_i = 2 q L_i / (h_i^2 - h_{i+1}^2).
Prints the mean bias (%) per zone with respect to k_eq for each field, then the mean and
spread of these biases across fields. NumPy only.

Example:
    python src/heterogeneous/multi_field_ls.py --sigma-logk 0.3 --field-seeds 0 1 2 3 4
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]            # repository root
sys.path.insert(0, str(ROOT / "src" / "core"))        # shared modules (analytic, heterogeneous)
import argparse
import json

import numpy as np
from heterogeneous import HeterogeneousSite
from ls_baseline_n import x_obs_layout, fit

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
p.add_argument("--field-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
p.add_argument("--seeds", type=int, default=20)
p.add_argument("--out", type=str, default=None)
a = p.parse_args()
if len(a.obs_per_zone) == 1:
    a.obs_per_zone = a.obs_per_zone * len(a.lengths)

L = np.array(a.lengths)
edges = np.concatenate([[0.0], np.cumsum(L)])
x = x_obs_layout(a, edges)
xi = edges[1:-1]
methods = ["LS free", "LS + BC", "interface"]
B = {m: [] for m in methods}                      # bias (%) per field, shape (fields, zones)
out = {"settings": vars(a), "fields": []}
print(f"sigma_logk = {a.sigma_logk}, corr_len = {a.corr_len} m, {a.seeds} noise seeds per field")
for fs in a.field_seeds:
    S = HeterogeneousSite(a.lengths, a.ks, a.h0, a.hL, a.sigma_logk, a.corr_len, fs)
    keq, q = S.k_eq, S.q
    ht, hit = S.h(x), S.h(xi)
    K = {m: [] for m in methods}
    for seed in range(a.seeds):
        h = ht + np.random.default_rng(seed).normal(0, a.sigma, len(x))
        K["LS free"].append(fit(x, h, a, q, edges, False))
        K["LS + BC"].append(fit(x, h, a, q, edges, True))
        hi = hit + np.random.default_rng(seed).normal(0, a.sigma, len(xi))
        hh = np.concatenate([[a.h0], hi, [a.hL]])
        K["interface"].append(2 * q * L / (hh[:-1]**2 - hh[1:]**2))
    rec = {"field_seed": fs, "k_eq": keq.tolist()}
    line = f"field {fs}: k_eq = {np.round(keq, 3)}"
    for m in methods:
        b = 100 * (np.mean(K[m], 0) / keq - 1)
        B[m].append(b)
        rec[m] = b.tolist()
        line += f" | {m}: {np.round(b, 1)}"
    print(line)
    out["fields"].append(rec)
print("bias (%) across fields: mean [min, max] per zone")
for m in methods:
    b = np.array(B[m])
    print(f"   {m:9s}: " + "   ".join(f"z{i+1} {b[:, i].mean():+6.1f} [{b[:, i].min():+6.1f}, {b[:, i].max():+6.1f}]"
                                    for i in range(len(L))))
if a.out:
    json.dump(out, open(a.out, "w"), indent=1)
    print("results written to", a.out)
