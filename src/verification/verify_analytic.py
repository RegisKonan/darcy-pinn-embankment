"""Verification of the corrected solutions and figures 1-2."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]            # repository root
sys.path.insert(0, str(ROOT / "src" / "core"))        # shared modules (analytic, heterogeneous)
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from analytic import (q_layered, interface_heads, surface_layered, q_sum_formula,
                      q_inclined, q_inclined_shooting, shoot_inclined, q_essay_inclined)

out = {}

# ---------------- layered case: h0=6, hL=1, L1=4 (k1=2), L2=6 (k2=0.5)
h0, hn = 6.0, 1.0
lengths, ks = [4.0, 6.0], [2.0, 0.5]
heads, q = interface_heads(h0, hn, lengths, ks)
out["layered"] = {"q_exact": q, "interface_head": heads[1],
                  "q_essay_sum": q_sum_formula(h0, hn, lengths, ks)}

# independent numerical check: integrate q = -k(x) h h' with a shooting method
def k_of_x(x):
    return ks[0] if x < lengths[0] else ks[1]

def shoot(qv):
    sol = solve_ivp(lambda x, h: [-qv / (k_of_x(x) * h[0])], (0, sum(lengths)), [h0],
                    rtol=1e-12, atol=1e-12, max_step=1e-3)
    return sol.y[0, -1] - hn
from scipy.optimize import brentq
q_num = brentq(shoot, 0.5, 2.0, xtol=1e-13)
out["layered"]["q_shooting"] = q_num
out["layered"]["rel_err"] = abs(q_num - q) / q

# three-zone example, showing the sum formula scales with the number of zones
lengths3, ks3 = [3.0, 3.0, 4.0], [2.0, 0.5, 1.0]
q3 = q_layered(h0, hn, lengths3, ks3)
out["three_zone"] = {"q_exact": q3, "q_essay_sum": q_sum_formula(h0, hn, lengths3, ks3)}

# ---------------- inclined base: k=1, h0=6, hL=1, L=10
k, L = 1.0, 10.0
thetas_deg = np.array([0, 2, 5, 10, 15, 20, 25, 30])
rows = []
for td in thetas_deg:
    th = np.deg2rad(td)
    qa = q_inclined(h0, hn, L, k, th)
    qs = q_inclined_shooting(h0, hn, L, k, th) if td > 0 else qa
    ess_lo = q_essay_inclined(h0, hn, L, k, th, hn)
    ess_hi = q_essay_inclined(h0, hn, L, k, th, h0)
    rows.append({"theta_deg": int(td), "q_implicit": qa, "q_shooting": qs,
                 "rel_err": abs(qa - qs) / qa, "q_essay_min": ess_lo, "q_essay_max": ess_hi})
out["inclined"] = rows
print(json.dumps(out, indent=1))
json.dump(out, open(ROOT / "results" / "results_analytic.json", "w"), indent=1)

# ---------------- figure 1: layered surface
plt.rcParams.update({"font.size": 9, "figure.dpi": 200})
x = np.linspace(0, 10, 600)
fig, ax = plt.subplots(figsize=(4.6, 2.8))
ax.axvspan(0, 4, color="#d9e8f5", lw=0)
ax.axvspan(4, 10, color="#f5e6d3", lw=0)
ax.plot(x, surface_layered(x, h0, hn, lengths, ks), color="#1f4e79", lw=1.8,
        label="corrected solution")
ax.plot([0, 4, 10], heads, "o", color="#1f4e79", ms=3.5)
ax.text(2, 0.4, "zone 1\n$k_1=2$ m/day", ha="center", fontsize=8)
ax.text(7, 0.4, "zone 2\n$k_2=0.5$ m/day", ha="center", fontsize=8)
ax.set_xlabel("$x$ (m)"); ax.set_ylabel("$h(x)$ (m)")
ax.set_xlim(0, 10); ax.set_ylim(0, 6.5)
ax.legend(frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig(ROOT / "figures" / "fig1_layered.pdf")

# ---------------- figure 2: inclined base discharge and profiles
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.7))
td = np.linspace(0, 30, 61)
qa = [q_inclined(h0, hn, L, k, np.deg2rad(t)) for t in td]
elo = [q_essay_inclined(h0, hn, L, k, np.deg2rad(t), hn) for t in td]
ehi = [q_essay_inclined(h0, hn, L, k, np.deg2rad(t), h0) for t in td]
a1.fill_between(td, elo, ehi, color="#f2c6b4", lw=0, label="essay formula, $h_s\\in[h_L,h_0]$")
a1.plot(td, qa, color="#1f4e79", lw=1.8, label="corrected (implicit)")
a1.plot(thetas_deg[1:], [r["q_shooting"] for r in rows[1:]], "o", ms=3,
        mfc="white", color="#1f4e79", label="ODE shooting")
a1.set_xlabel("bed inclination $\\theta$ (deg)"); a1.set_ylabel("$q$ (m$^2$/day)")
a1.legend(frameon=False, fontsize=7)
for t, col in zip([0, 10, 20, 30], ["#000000", "#1f4e79", "#2e86c1", "#85c1e9"]):
    th = np.deg2rad(t)
    qv = q_inclined(h0, hn, L, k, th)
    if t == 0:
        xx = np.linspace(0, L, 300); hh = np.sqrt(h0**2 - 2 * qv * xx / k)
    else:
        sol = shoot_inclined(qv, h0, L, k, th)
        xx = np.linspace(0, L, 300); hh = sol.sol(xx)[0]
    a2.plot(xx, hh, color=col, lw=1.4, label=f"$\\theta={t}^\\circ$")
a2.set_xlabel("$x$ along the bed (m)"); a2.set_ylabel("$h(x)$ (m)")
a2.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "fig2_inclined.pdf")
print("figures written")
