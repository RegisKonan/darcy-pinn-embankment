"""PyTorch version of the domain-decomposed PINN (inverse problem, two-zone embankment).

Same problem, data and loss as pinn_inverse.py (independent NumPy check):
  - one small tanh network per zone for the free surface H(xi) = h/h0, xi = x/L
  - learnable log-conductivities log k1, log k2
  - loss = data misfit + Dupuit residual k_i H H' + q_hat + reservoir levels
           + continuity of H at the interface
Derivatives H' are obtained with torch.autograd.

Main implementation used for the results in the paper (20 runs):
k1 = 1.984 +/- 0.097 m/day, k2 = 0.5005 +/- 0.0039 m/day (true 2.0 and 0.5).

Usage:  python src/homogeneous/pinn_inverse_torch.py
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]            # repository root
sys.path.insert(0, str(ROOT / "src" / "core"))        # shared modules (analytic, heterogeneous)
import json
import numpy as np
import torch
import torch.nn as nn

from analytic import surface_layered, interface_heads

torch.set_default_dtype(torch.float64)

# ----------------------------------------------------------------- problem setup
h0, hL = 6.0, 1.0
lengths, ks_true = [4.0, 6.0], [2.0, 0.5]
Ltot = sum(lengths)
_, q_true = interface_heads(h0, hL, lengths, ks_true)
xi1 = lengths[0] / Ltot
q_hat = q_true * Ltot / h0**2          # nondimensional discharge (k_ref = 1 m/day)

NH = 16                                 # hidden units per subnetwork
NCOL = 60                               # collocation points per zone
W_DATA, W_RES, W_BC, W_INT = 100.0, 1.0, 100.0, 100.0


def make_data(rng, n_obs=8, sigma=0.02):
    """Same synthetic piezometer data as the NumPy version (same seeds)."""
    x_obs = np.linspace(0.5, Ltot - 0.5, n_obs)
    h_obs = surface_layered(x_obs, h0, hL, lengths, ks_true) + rng.normal(0, sigma, n_obs)
    xi, H = x_obs / Ltot, h_obs / h0
    m = xi < xi1
    t = lambda a: torch.tensor(np.asarray(a, dtype=float).tolist()).reshape(-1, 1)
    return {"xi": [t(xi[m]), t(xi[~m])], "H": [t(H[m]), t(H[~m])],
            "xc": [t(np.linspace(0, xi1, NCOL)), t(np.linspace(xi1, 1, NCOL))],
            "x_obs": x_obs, "h_obs": h_obs}


class ZonePINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.nets = nn.ModuleList([
            nn.Sequential(nn.Linear(1, NH), nn.Tanh(), nn.Linear(NH, 1)) for _ in range(2)])
        self.logk = nn.Parameter(torch.zeros(2))     # k1 = k2 = 1 m/day at start

    def H(self, z, x):
        return self.nets[z](x)

    def H_and_dH(self, z, x):
        x = x.clone().requires_grad_(True)
        H = self.nets[z](x)
        dH = torch.autograd.grad(H, x, torch.ones_like(H), create_graph=True)[0]
        return H, dH


def loss_fn(model, data):
    k = torch.exp(model.logk)
    loss = 0.0
    for z in range(2):
        if len(data["xi"][z]):
            loss = loss + W_DATA * torch.mean((model.H(z, data["xi"][z]) - data["H"][z]) ** 2)
        H, dH = model.H_and_dH(z, data["xc"][z])
        r = k[z] * H * dH + q_hat
        loss = loss + W_RES * torch.mean(r ** 2)
    one = torch.ones(1, 1)
    loss = loss + W_BC * (model.H(0, 0 * one) - 1.0).pow(2).sum()
    loss = loss + W_BC * (model.H(1, one) - hL / h0).pow(2).sum()
    loss = loss + W_INT * (model.H(0, xi1 * one) - model.H(1, xi1 * one)).pow(2).sum()
    return loss


def train(seed, adam_steps=5000, lbfgs_iter=5000):
    rng = np.random.default_rng(seed)
    data = make_data(rng)
    torch.manual_seed(seed)
    model = ZonePINN()

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(adam_steps):
        opt.zero_grad()
        loss = loss_fn(model, data)
        loss.backward()
        opt.step()

    opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=lbfgs_iter,
                            tolerance_grad=1e-12, tolerance_change=1e-15,
                            history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        l = loss_fn(model, data)
        l.backward()
        return l
    opt.step(closure)

    final = loss_fn(model, data).item()
    k = np.array(torch.exp(model.logk).detach().tolist())
    return k, final, model, data


if __name__ == "__main__":
    runs = []
    for seed in range(20):
        k, final, _, _ = train(seed)
        runs.append({"seed": seed, "k1": float(k[0]), "k2": float(k[1]), "loss": final})
        print(f"seed {seed:2d}  k1 = {k[0]:.4f}  k2 = {k[1]:.4f}  loss = {final:.2e}")
    k1 = np.array([r["k1"] for r in runs]); k2 = np.array([r["k2"] for r in runs])
    summary = {"q_true": q_true, "k_true": ks_true,
               "k1_mean": k1.mean(), "k1_std": k1.std(ddof=1),
               "k2_mean": k2.mean(), "k2_std": k2.std(ddof=1), "runs": runs}
    json.dump(summary, open(ROOT / "results" / "results_pinn_torch.json", "w"), indent=1)
    print(f"k1 = {k1.mean():.3f} +/- {k1.std(ddof=1):.3f}   (true 2.0)")
    print(f"k2 = {k2.mean():.4f} +/- {k2.std(ddof=1):.4f}  (true 0.5)")
