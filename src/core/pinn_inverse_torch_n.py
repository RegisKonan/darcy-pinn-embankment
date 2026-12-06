"""Domain-decomposed PINN for the inverse problem with n zones in series.

Generalisation of pinn_inverse_torch.py to any number of zones n >= 1:
  - one small tanh network per zone for the free surface H(xi) = h/h0, xi = x/L
  - n learnable log-conductivities log k_1, ..., log k_n
  - loss = data misfit + Dupuit residual k_i H H' + q_hat in every zone
           + upstream / downstream reservoir levels
           + continuity of H at the n-1 interfaces
Derivatives H' are obtained with torch.autograd.

With the default arguments (n = 2, lengths 4 6, k = 2 0.5, 8 piezometers placed
as in pinn_inverse_torch.py) the data are identical to the two-zone script for
the same seeds, which gives a direct check of the generalisation.

Examples
  python src/core/pinn_inverse_torch_n.py                                   # two zones, as in the paper
  python src/core/pinn_inverse_torch_n.py --lengths 10 --ks 1.0             # one zone (homogeneous)
  python src/core/pinn_inverse_torch_n.py --lengths 3 4 3 --ks 2 0.5 1 --obs-per-zone 3
  python src/core/pinn_inverse_torch_n.py --lengths 3 4 3 --ks 2 0.5 1 --obs-per-zone 10 4 4   # per zone
  python src/core/pinn_inverse_torch_n.py --seeds 5 --adam 2000 --lbfgs 2000   # quick test
  python src/core/pinn_inverse_torch_n.py --lengths 3 4 3 --ks 2 0.5 1 --obs-per-zone 6 --sigma-logk 0.3   # heterogeneous data
  nohup caffeinate -i python -u src/core/pinn_inverse_torch_n.py --lengths 3 4 3 --ks 2 0.5 1 --seeds 100 --obs-per-zone 6 --out results/results_n3_6-6-6_s100.json > log_n3_6-6-6_s100.txt 2>&1 &
  tail -f log_n3_6-6-6_s100.txt
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]            # repository root
sys.path.insert(0, str(ROOT / "src" / "core"))        # shared modules (analytic, heterogeneous)
import argparse
import json

import numpy as np
import torch
import torch.nn as nn

from analytic import surface_layered, interface_heads
from heterogeneous import HeterogeneousSite

torch.set_default_dtype(torch.float64)


# ----------------------------------------------------------------- arguments
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lengths", type=float, nargs="+", default=[4.0, 6.0],
                   help="zone lengths L_1 ... L_n [m]; n = number of values")
    p.add_argument("--ks", type=float, nargs="+", default=[2.0, 0.5],
                   help="true conductivities k_1 ... k_n [m/day] used to make the data")
    p.add_argument("--h0", type=float, default=6.0, help="upstream level [m]")
    p.add_argument("--hL", type=float, default=1.0, help="downstream level [m]")
    p.add_argument("--n-obs", type=int, default=8,
                   help="total piezometers, evenly spaced on [0.5, L-0.5] (paper layout)")
    p.add_argument("--obs-per-zone", type=int, nargs="+", default=None,
                   help="piezometers inside each zone instead of the paper layout: "
                        "one value = same number in every zone (e.g. 6), "
                        "n values = number per zone (e.g. 10 4 4)")
    p.add_argument("--sigma", type=float, default=0.02, help="noise std on h [m]")
    p.add_argument("--sigma-logk", type=float, default=0.0,
                   help="std of log k inside each zone; 0 = homogeneous zones (data from the "
                        "same model as the PINN), > 0 = heterogeneous data (no inverse crime)")
    p.add_argument("--corr-len", type=float, default=0.5,
                   help="correlation length of log k inside a zone [m] (heterogeneous data)")
    p.add_argument("--field-seed", type=int, default=0,
                   help="seed of the permeability field (fixed for all noise seeds)")
    p.add_argument("--w-res", type=float, default=1.0,
                   help="weight of the Dupuit residual in the loss (data, BC and interface "
                        "terms keep weight 100)")
    p.add_argument("--hidden", type=int, default=16, help="hidden units per layer")
    p.add_argument("--layers", type=int, default=1, help="hidden layers per subnetwork")
    p.add_argument("--ncol", type=int, default=60, help="collocation points per zone")
    p.add_argument("--seeds", type=int, default=20, help="number of runs (seeds 0..S-1)")
    p.add_argument("--adam", type=int, default=5000, help="Adam steps")
    p.add_argument("--lbfgs", type=int, default=5000, help="L-BFGS max iterations")
    p.add_argument("--log-every", type=int, default=50,
                   help="record the loss and its terms every N Adam steps / L-BFGS evaluations "
                        "(stored in the JSON as 'history'); 0 = off")
    p.add_argument("--n-val", type=int, default=5,
                   help="validation piezometers per zone, NOT used for training (independent "
                        "noise); 0 = off. Training data are unchanged by this option")
    p.add_argument("--out", type=str, default=str(ROOT / "results" / "results_pinn_torch_n.json"))
    a = p.parse_args()
    if len(a.lengths) != len(a.ks):
        p.error("--lengths and --ks must have the same number of values (n zones)")
    if a.obs_per_zone is not None:
        if len(a.obs_per_zone) == 1:
            a.obs_per_zone = a.obs_per_zone * len(a.lengths)
        elif len(a.obs_per_zone) != len(a.lengths):
            p.error("--obs-per-zone takes one value or one value per zone (n values)")
        if any(c < 0 for c in a.obs_per_zone):
            p.error("--obs-per-zone values must be >= 0")
    return a


W_DATA, W_BC, W_INT = 100.0, 100.0, 100.0          # residual weight: --w-res (default 1)


# ----------------------------------------------------------------- problem setup
class Problem:
    def __init__(self, a):
        self.n = len(a.lengths)
        self.lengths, self.ks_true = list(a.lengths), list(a.ks)
        self.h0, self.hL = a.h0, a.hL
        self.Ltot = sum(self.lengths)
        if a.sigma_logk > 0:
            # heterogeneous truth: k(x) varies inside each zone; target = harmonic mean k_eq
            self.site = HeterogeneousSite(self.lengths, self.ks_true, self.h0, self.hL,
                                          a.sigma_logk, a.corr_len, a.field_seed)
            self.k_target = [float(v) for v in self.site.k_eq]
            self.q_true = float(self.site.q)
        else:
            self.site = None
            self.k_target = list(self.ks_true)
            _, q_true = interface_heads(self.h0, self.hL, self.lengths, self.ks_true)
            self.q_true = float(q_true)
        self.q_hat = self.q_true * self.Ltot / self.h0**2   # nondimensional (k_ref = 1 m/day)
        # zone edges in xi = x / L: 0 = xi_0 < xi_1 < ... < xi_n = 1
        self.edges = np.concatenate([[0.0], np.cumsum(self.lengths)]) / self.Ltot
        self.a = a


def zone_of(xi, edges):
    """Index of the zone containing each xi (a point on an interface goes to the right zone,
    as in pinn_inverse_torch.py)."""
    z = np.searchsorted(edges, xi, side="right") - 1
    return np.clip(z, 0, len(edges) - 2)


def t(arr):
    return torch.tensor(np.asarray(arr, dtype=float).tolist()).reshape(-1, 1)


def make_data(P, rng):
    a = P.a
    if a.obs_per_zone is not None:
        x_obs = np.concatenate([
            np.linspace(P.edges[i] * P.Ltot, P.edges[i + 1] * P.Ltot, a.obs_per_zone[i] + 2)[1:-1]
            for i in range(P.n)])
    else:
        x_obs = np.linspace(0.5, P.Ltot - 0.5, a.n_obs)
    h_true = (P.site.h(x_obs) if P.site is not None
              else surface_layered(x_obs, P.h0, P.hL, P.lengths, P.ks_true))
    h_obs = h_true + rng.normal(0, a.sigma, len(x_obs))
    xi, H = x_obs / P.Ltot, h_obs / P.h0
    z = zone_of(xi, P.edges)
    data = {"xi": [], "H": [], "xc": [], "x_obs": x_obs, "h_obs": h_obs,
            "n_obs_zone": [int(np.sum(z == i)) for i in range(P.n)]}
    for i in range(P.n):
        m = z == i
        data["xi"].append(t(xi[m]))
        data["H"].append(t(H[m]))
        data["xc"].append(t(np.linspace(P.edges[i], P.edges[i + 1], a.ncol)))
    return data


def true_surface(P, x):
    return (P.site.h(x) if P.site is not None
            else surface_layered(x, P.h0, P.hL, P.lengths, P.ks_true))


def make_validation(P, seed):
    """Validation piezometers between the training ones, with their own noise stream
    (seed + 10000), so the training data are identical with or without validation."""
    a = P.a
    if a.n_val <= 0:
        return None
    frac = (np.arange(a.n_val) + 0.5) / a.n_val
    x_val = np.concatenate([P.edges[i] * P.Ltot + frac * P.lengths[i] for i in range(P.n)])
    rng = np.random.default_rng(10_000 + seed)
    h_val = true_surface(P, x_val) + rng.normal(0, a.sigma, len(x_val))
    x_fine = np.concatenate([np.linspace(P.edges[i] * P.Ltot, P.edges[i + 1] * P.Ltot, 201)[1:-1]
                             for i in range(P.n)])
    return {"x_val": x_val, "h_val": h_val, "x_fine": x_fine, "h_fine": true_surface(P, x_fine)}


def predict_h(model, P, x):
    """PINN free surface h(x) [m] at positions x [m] (each point evaluated in its own zone)."""
    xi = np.asarray(x, float) / P.Ltot
    z = zone_of(xi, P.edges)
    h = np.empty(len(xi))
    with torch.no_grad():
        for i in range(P.n):
            m = z == i
            if m.any():
                h[m] = np.array(model.H(i, t(xi[m])).reshape(-1).tolist()) * P.h0
    return h


# ----------------------------------------------------------------- model
def subnet(hidden, layers):
    mods, width = [], 1
    for _ in range(layers):
        mods += [nn.Linear(width, hidden), nn.Tanh()]
        width = hidden
    mods.append(nn.Linear(width, 1))
    return nn.Sequential(*mods)


class ZonePINN(nn.Module):
    def __init__(self, n, hidden, layers):
        super().__init__()
        self.nets = nn.ModuleList([subnet(hidden, layers) for _ in range(n)])
        self.logk = nn.Parameter(torch.zeros(n))     # all k_i = 1 m/day at start

    def H(self, z, x):
        return self.nets[z](x)

    def H_and_dH(self, z, x):
        x = x.clone().requires_grad_(True)
        H = self.nets[z](x)
        dH = torch.autograd.grad(H, x, torch.ones_like(H), create_graph=True)[0]
        return H, dH


def loss_fn(model, data, P, terms=None):
    """Total loss. If a dict is passed as `terms`, it receives the four weighted terms
    (data, res, bc, int); the total is accumulated in the same order either way."""
    k = torch.exp(model.logk)
    loss = 0.0
    one = torch.ones(1, 1)
    parts = {"data": 0.0, "res": 0.0, "bc": 0.0, "int": 0.0}
    for z in range(P.n):
        if len(data["xi"][z]):                                   # data misfit
            v = W_DATA * torch.mean((model.H(z, data["xi"][z]) - data["H"][z]) ** 2)
            loss = loss + v; parts["data"] += float(v)
        H, dH = model.H_and_dH(z, data["xc"][z])                 # Dupuit residual
        v = P.a.w_res * torch.mean((k[z] * H * dH + P.q_hat) ** 2)
        loss = loss + v; parts["res"] += float(v)
    v = W_BC * (model.H(0, 0 * one) - 1.0).pow(2).sum()                      # H(0) = 1
    loss = loss + v; parts["bc"] += float(v)
    v = W_BC * (model.H(P.n - 1, one) - P.hL / P.h0).pow(2).sum()            # H(1) = hL/h0
    loss = loss + v; parts["bc"] += float(v)
    for i in range(1, P.n):                                      # continuity at xi_i
        xi_i = float(P.edges[i]) * one
        v = W_INT * (model.H(i - 1, xi_i) - model.H(i, xi_i)).pow(2).sum()
        loss = loss + v; parts["int"] += float(v)
    if terms is not None:
        terms.update(parts)
    return loss


# ----------------------------------------------------------------- training
def train(P, seed):
    a = P.a
    rng = np.random.default_rng(seed)
    data = make_data(P, rng)
    torch.manual_seed(seed)
    model = ZonePINN(P.n, a.hidden, a.layers)

    history = []                                   # (phase, step, total, data, res, bc, int)
    every = a.log_every

    def log(phase, step, loss, terms):
        history.append({"phase": phase, "step": step, "total": float(loss), **terms})

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(a.adam):
        opt.zero_grad()
        terms = {}
        loss = loss_fn(model, data, P, terms)
        if every and step % every == 0:
            log("adam", step, loss, terms)
        loss.backward()
        opt.step()

    opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=a.lbfgs,
                            tolerance_grad=1e-12, tolerance_change=1e-15,
                            history_size=50, line_search_fn="strong_wolfe")

    n_eval = [0]

    def closure():
        opt.zero_grad()
        terms = {}
        l = loss_fn(model, data, P, terms)
        if every and n_eval[0] % every == 0:
            log("lbfgs", n_eval[0], l, terms)
        n_eval[0] += 1
        l.backward()
        return l
    opt.step(closure)
    st = opt.state[opt._params[0]]
    lbfgs_info = {"iterations": int(st.get("n_iter", -1)), "evaluations": int(st.get("func_evals", n_eval[0]))}

    terms = {}
    final = loss_fn(model, data, P, terms).item()
    k = np.array(torch.exp(model.logk).detach().tolist())

    # diagnostics: fit on the training piezometers, on unseen piezometers, and to the truth
    diag = {"terms": terms, "lbfgs": lbfgs_info,
            "rmse_train": float(np.sqrt(np.mean((predict_h(model, P, data["x_obs"]) - data["h_obs"])**2)))}
    val = make_validation(P, seed)
    if val is not None:
        diag["rmse_val"] = float(np.sqrt(np.mean((predict_h(model, P, val["x_val"]) - val["h_val"])**2)))
        diag["rmse_true"] = float(np.sqrt(np.mean((predict_h(model, P, val["x_fine"]) - val["h_fine"])**2)))
    if every:
        diag["history"] = history
    return k, final, data, diag


if __name__ == "__main__":
    a = parse_args()
    P = Problem(a)
    print(f"n = {P.n} zone(s), lengths = {P.lengths} m, k_true = {P.ks_true} m/day, "
          f"q_true = {P.q_true:.4f} m^2/day")
    if a.w_res != 1.0:
        print(f"residual weight w_res = {a.w_res}")
    if P.site is not None:
        print(f"heterogeneous data: sigma_logk = {a.sigma_logk}, corr_len = {a.corr_len} m, "
              f"field seed = {a.field_seed}")
        print("target k_eq (harmonic mean per zone) = "
              + "  ".join(f"{v:.4f}" for v in P.k_target))

    runs = []
    for seed in range(a.seeds):
        k, final, data, diag = train(P, seed)
        if seed == 0:
            print("piezometers per zone:", data["n_obs_zone"])
            for i, c in enumerate(data["n_obs_zone"]):
                if c == 0:
                    print(f"  warning: no piezometer in zone {i + 1}; "
                          f"k_{i + 1} is constrained only through the discharge")
        runs.append({"seed": seed, "k": k.tolist(), "loss": final, **diag})
        msg = f"seed {seed:2d}  k = " + "  ".join(f"{v:.4f}" for v in k) + f"   loss = {final:.2e}"
        msg += f"   rmse train {1000 * diag['rmse_train']:.1f} mm"
        if "rmse_val" in diag:
            msg += f" / val {1000 * diag['rmse_val']:.1f} / true {1000 * diag['rmse_true']:.1f} mm"
        print(msg)

    K = np.array([r["k"] for r in runs])                     # shape (seeds, n)
    mean = K.mean(axis=0)
    std = K.std(axis=0, ddof=1) if len(runs) > 1 else np.zeros(P.n)
    summary = {"n_zones": P.n, "lengths": P.lengths, "k_true": P.ks_true,
               "k_target": P.k_target, "q_true": P.q_true, "settings": vars(a),
               "k_mean": mean.tolist(), "k_std": std.tolist(), "runs": runs}
    with open(a.out, "w") as f:
        json.dump(summary, f, indent=1)
    for i in range(P.n):
        rel = 100 * (mean[i] - P.k_target[i]) / P.k_target[i]
        print(f"k_{i + 1} = {mean[i]:.4f} +/- {std[i]:.4f}  (target {P.k_target[i]:.4f}, "
              f"error {rel:+.2f}%)")
    R = (np.array(P.lengths) / K).sum(axis=1)                 # total resistance per run
    R_t = float(np.sum(np.array(P.lengths) / np.array(P.k_target)))
    print(f"total resistance sum L_i/k_i = {R.mean():.4f} +/- {R.std(ddof=1) if len(R) > 1 else 0:.4f}"
          f"  (target {R_t:.4f}, error {100 * (R.mean() / R_t - 1):+.2f}%)")
    tr = np.array([r["rmse_train"] for r in runs])
    line = (f"fit (median over seeds): rmse train = {1000 * np.median(tr):.1f} mm")
    if "rmse_val" in runs[0]:
        va = np.array([r["rmse_val"] for r in runs]); tu = np.array([r["rmse_true"] for r in runs])
        line += (f", rmse validation = {1000 * np.median(va):.1f} mm, rmse to the true surface = "
                 f"{1000 * np.median(tu):.1f} mm  (noise sigma = {1000 * a.sigma:.1f} mm)")
    print(line)
    tm = {key: float(np.median([r["terms"][key] for r in runs])) for key in ("data", "res", "bc", "int")}
    print("final loss terms (median): " + "  ".join(f"{key} {v:.2e}" for key, v in tm.items()))
    print(f"results written to {a.out}")
