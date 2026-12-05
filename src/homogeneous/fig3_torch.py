"""Figure 3 from the PyTorch PINN.

Left : free surface reconstructed by the PyTorch PINN (seed 0) from noisy piezometers.
Right: k1, k2 estimated over 20 runs (from results/results_pinn_torch.json, written by
       pinn_inverse_torch.py) compared with the least-squares fit of h^2.

Run pinn_inverse_torch.py first, then:  python src/homogeneous/fig3_torch.py
Writes figures/fig3_pinn.pdf (overwrites the NumPy version used before).
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]            # repository root
sys.path.insert(0, str(ROOT / "src" / "core"))        # shared modules (analytic, heterogeneous)
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analytic import surface_layered
from pinn_inverse_torch import train, make_data, h0, hL, lengths, ks_true, Ltot, xi1, q_true

# ---- PyTorch ensemble results
res = json.load(open(ROOT / "results" / "results_pinn_torch.json"))
k_p = np.array([[r["k1"], r["k2"]] for r in res["runs"]])

# ---- least-squares baseline on h^2 (same data and seeds)
base = []
for seed in range(20):
    d = make_data(np.random.default_rng(seed))
    x, h = d["x_obs"], d["h_obs"]
    m = x < lengths[0]
    s1 = np.sum((h0**2 - h[m]**2) * x[m]) / np.sum(x[m]**2)
    s2 = np.sum((h[~m]**2 - hL**2) * (Ltot - x[~m])) / np.sum((Ltot - x[~m])**2)
    base.append((2 * q_true / s1, 2 * q_true / s2))
base = np.array(base)

# ---- one PyTorch reconstruction (seed 0)
k, _, model, data = train(0)
print("seed 0:", k)

plt.rcParams.update({"font.size": 9, "figure.dpi": 200})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw={"width_ratios": [1.4, 1]})
x = np.linspace(0, Ltot, 400)
a1.plot(x, surface_layered(x, h0, hL, lengths, ks_true), color="#999999", lw=3, alpha=0.6,
        label="exact")
for z, (lo, hi) in enumerate([(0, xi1), (xi1, 1)]):
    xx = np.linspace(lo, hi, 200)
    with torch.no_grad():
        H = model.H(z, torch.tensor(xx.tolist()).reshape(-1, 1)).reshape(-1).tolist()
    a1.plot(xx * Ltot, np.array(H) * h0, color="#1f4e79", lw=1.4,
            label="PINN (PyTorch)" if z == 0 else None)
a1.plot(data["x_obs"], data["h_obs"], "o", ms=3.5, color="#c0392b", label="piezometers")
a1.axvline(lengths[0], color="k", lw=0.6, ls=":")
a1.set_xlabel("$x$ (m)"); a1.set_ylabel("$h(x)$ (m)"); a1.set_ylim(0, 6.5)
a1.legend(frameon=False, fontsize=7, loc="lower left")

a2.scatter(k_p[:, 0], k_p[:, 1], s=12, color="#1f4e79", label="PINN (20 runs)")
a2.scatter(base[:, 0], base[:, 1], s=12, marker="x", color="#e67e22", label="LS on $h^2$")
a2.plot([2.0], [0.5], "*", ms=10, color="#c0392b", label="true")
a2.set_xlabel("$k_1$ (m/day)"); a2.set_ylabel("$k_2$ (m/day)")
a2.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "fig3_pinn.pdf")
print("written figures/fig3_pinn.pdf")
