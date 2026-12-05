"""Figure 3 (PINN reconstruction + estimates) and a least-squares baseline."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]            # repository root
sys.path.insert(0, str(ROOT / "src" / "core"))        # shared modules (analytic, heterogeneous)
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pinn_inverse import (train, net_eval, make_data, h0, hL, lengths, ks_true, Ltot,
                          xi1, q_true)
from analytic import surface_layered

# --- least-squares baseline on h^2 (exploits the closed form; same data, same seeds)
base = []
for seed in range(20):
    rng = np.random.default_rng(seed)
    d = make_data(rng)
    x, h = d["x_obs"], d["h_obs"]
    m = x < lengths[0]
    # zone 1: h^2 = h0^2 - (2q/k1) x ; zone 2: h^2 = hL^2 + (2q/k2)(L - x)
    s1 = np.sum((h0**2 - h[m]**2) * x[m]) / np.sum(x[m]**2)
    s2 = np.sum((h[~m]**2 - hL**2) * (Ltot - x[~m])) / np.sum((Ltot - x[~m])**2)
    base.append((2 * q_true / s1, 2 * q_true / s2))
base = np.array(base)
pinn = json.load(open(ROOT / "results" / "results_pinn.json"))
k_p = np.array([[r["k1"], r["k2"]] for r in pinn["runs"]])
summary = {"ls_k1_mean": base[:, 0].mean(), "ls_k1_std": base[:, 0].std(ddof=1),
           "ls_k2_mean": base[:, 1].mean(), "ls_k2_std": base[:, 1].std(ddof=1)}
print(json.dumps(summary, indent=1))
json.dump(summary, open(ROOT / "results" / "results_baseline.json", "w"), indent=1)

# --- figure 3
k, res, nets, data = train(0)
plt.rcParams.update({"font.size": 9, "figure.dpi": 200})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw={"width_ratios": [1.4, 1]})
x = np.linspace(0, Ltot, 400)
a1.plot(x, surface_layered(x, h0, hL, lengths, ks_true), color="#999999", lw=3, alpha=0.6,
        label="exact")
for z, (lo, hi) in enumerate([(0, xi1), (xi1, 1)]):
    xx = np.linspace(lo, hi, 200)
    H, *_ = net_eval(nets[z], xx)
    a1.plot(xx * Ltot, H * h0, color="#1f4e79", lw=1.4, label="PINN" if z == 0 else None)
a1.plot(data["x_obs"], data["h_obs"], "o", ms=3.5, color="#c0392b", label="piezometers")
a1.axvline(lengths[0], color="k", lw=0.6, ls=":")
a1.set_xlabel("$x$ (m)"); a1.set_ylabel("$h(x)$ (m)"); a1.set_ylim(0, 6.5)
a1.legend(frameon=False, fontsize=7, loc="lower left")
a2.scatter(k_p[:, 0], k_p[:, 1], s=12, color="#1f4e79", label="PINN (20 runs)")
a2.scatter(base[:, 0], base[:, 1], s=12, marker="x", color="#e67e22", label="LS on $h^2$")
a2.plot([2.0], [0.5], "*", ms=10, color="#c0392b", label="true")
a2.set_xlabel("$k_1$ (m/day)"); a2.set_ylabel("$k_2$ (m/day)")
a2.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "fig3_pinn_numpy.pdf")  # NumPy check; the paper uses fig3_pinn.pdf (PyTorch)
print("seed0 k:", k)
