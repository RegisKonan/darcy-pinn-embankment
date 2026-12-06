"""Training diagnostics of a PINN run (convergence, loss terms, over-fitting).

Reads a JSON written by src/core/pinn_inverse_torch_n.py (with --log-every > 0 and
--n-val > 0, the defaults) and draws:
  (a) the loss and its four terms (data, Dupuit residual, boundary, interface) during
      training, for one seed, with the switch from Adam to L-BFGS marked;
  (b) the fit errors over all seeds: RMSE on the training piezometers, on the unseen
      validation piezometers and to the true (noise-free) surface, against the noise sigma.

Reading (b): without over-fitting, rmse_train is a little below sigma, rmse_val a little
above sigma, and rmse_true well below sigma. A training error far below sigma together with
a validation error far above it means the networks fit the noise.

Example:
    python src/diagnostics/plot_training.py results/results_n3_6-6-6_diag.json --seed 0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("json", type=str, help="results file of pinn_inverse_torch_n.py")
p.add_argument("--seed", type=int, default=0, help="seed whose loss history is drawn")
p.add_argument("--out", type=str, default=None, help="figure file (default: figures/<json name>_training.pdf)")
a = p.parse_args()

d = json.load(open(a.json))
runs = d["runs"]
sigma = d["settings"]["sigma"]
run = next((r for r in runs if r["seed"] == a.seed), None)
if run is None or "history" not in run:
    sys.exit("no loss history in this file: rerun pinn_inverse_torch_n.py with --log-every > 0")

hist = run["history"]
n_adam = sum(1 for h in hist if h["phase"] == "adam")
x = np.arange(len(hist))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))

for key, lab in [("total", "total"), ("data", "data"), ("res", "Dupuit residual"),
                 ("bc", "boundary"), ("int", "interfaces")]:
    y = np.maximum([h[key] for h in hist], 1e-16)
    ax1.semilogy(x, y, lw=2 if key == "total" else 1, label=lab)
n_zones_with_data = len(d["lengths"])
floor = 100 * (sigma / d["settings"]["h0"]) ** 2 * n_zones_with_data
ax1.axhline(floor, color="grey", ls=":", lw=1, label="noise level of the data term")
ax1.axvline(n_adam - 0.5, color="k", ls="--", lw=0.8)
ax1.text(n_adam, ax1.get_ylim()[1], " L-BFGS", va="top", fontsize=8)
ax1.text(0, ax1.get_ylim()[1], " Adam", va="top", fontsize=8)
every = d["settings"].get("log_every", 1)
ax1.set_xlabel(f"record (every {every} Adam steps / L-BFGS evaluations)")
ax1.set_ylabel("weighted loss term")
ax1.set_title(f"(a) Training history, seed {a.seed}")
ax1.legend(fontsize=7, ncol=2)

names, vals = ["train", "validation", "true surface"], []
for key in ("rmse_train", "rmse_val", "rmse_true"):
    vals.append(1000 * np.array([r[key] for r in runs if key in r]))
kept = [(n, v) for n, v in zip(names, vals) if len(v)]
ax2.boxplot([v for _, v in kept])                      # tick labels set below (works on all versions)
ax2.set_xticks(range(1, len(kept) + 1))
ax2.set_xticklabels([n for n, _ in kept])
ax2.axhline(1000 * sigma, color="C3", ls="--", lw=1, label=f"noise σ = {1000 * sigma:.0f} mm")
ax2.set_ylabel("RMSE on h [mm]")
ax2.set_title(f"(b) Fit errors over {len(runs)} seeds")
ax2.legend(fontsize=8)

fig.tight_layout()
out = Path(a.out) if a.out else ROOT / "figures" / (Path(a.json).stem + "_training.pdf")
fig.savefig(out)
print("figure written to", out)
for n, v in zip(names, vals):
    if len(v):
        print(f"  rmse {n:12s}: median {np.median(v):6.2f} mm  [{v.min():.2f}, {v.max():.2f}]")
print(f"  noise sigma       : {1000 * sigma:.2f} mm")
lb = [r["lbfgs"]["iterations"] for r in runs if "lbfgs" in r]
if lb:
    mx = d["settings"]["lbfgs"]
    print(f"  L-BFGS iterations : median {int(np.median(lb))}, max {max(lb)} (limit {mx}); "
          f"{sum(i >= mx for i in lb)} run(s) stopped at the limit")
