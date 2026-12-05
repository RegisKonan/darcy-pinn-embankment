"""Domain-decomposed physics-informed neural network (PINN) for the inverse
problem in a two-zone embankment.

Unknowns: free surface H(xi) on each zone (one small tanh network per zone)
          and the conductivities k1, k2 (learned through their logarithms).
Data:     noisy piezometer readings of h, the two reservoir levels, and the
          measured seepage discharge q.
Physics:  Dupuit residual r = k_i H H' + q_hat = 0 on each zone,
          continuity of H at the zone interface.

Written in plain NumPy with hand-derived gradients (no autodiff library was
available in the environment); the gradient is checked against finite
differences before training.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]            # repository root
sys.path.insert(0, str(ROOT / "src" / "core"))        # shared modules (analytic, heterogeneous)
import json
import numpy as np
from scipy.optimize import minimize
from analytic import surface_layered, interface_heads

# ----------------------------------------------------------------- problem setup
h0, hL = 6.0, 1.0
lengths, ks_true = [4.0, 6.0], [2.0, 0.5]
Ltot = sum(lengths)
_, q_true = interface_heads(h0, hL, lengths, ks_true)
xi1 = lengths[0] / Ltot
q_hat = q_true * Ltot / h0**2          # nondimensional discharge (k_ref = 1 m/day)

NH = 16                                 # hidden units per subnetwork
NCOL = 60                               # collocation points per zone


def unpack(p):
    nets = []
    off = 0
    for _ in range(2):
        a = p[off:off + NH]; w = p[off + NH:off + 2 * NH]
        b = p[off + 2 * NH:off + 3 * NH]; c = p[off + 3 * NH]
        nets.append((a, w, b, c)); off += 3 * NH + 1
    logk = p[off:off + 2]
    return nets, logk


def net_eval(net, x):
    """Return H, H' and their Jacobians w.r.t. (a, w, b, c)."""
    a, w, b, c = net
    z = np.outer(x, w) + b
    t = np.tanh(z); s = 1 - t**2
    H = t @ a + c
    Hp = s @ (a * w)
    # Jacobians, shape (n_x, 3*NH+1)
    dH = np.hstack([t, s * a * x[:, None], s * a, np.ones((len(x), 1))])
    dHp = np.hstack([s * w,
                     a * (s + w * (-2 * t * s) * x[:, None]),
                     a * w * (-2 * t * s),
                     np.zeros((len(x), 1))])
    return H, Hp, dH, dHp


def loss_and_grad(p, data, weights):
    nets, logk = unpack(p)
    k = np.exp(logk)
    npar = 3 * NH + 1
    g = np.zeros_like(p)
    L = 0.0
    wd, wr, wb, wi = weights
    for z in range(2):
        net = nets[z]; sl = slice(z * npar, (z + 1) * npar)
        # data misfit
        xo, ho = data["xi"][z], data["H"][z]
        if len(xo):
            H, _, dH, _ = net_eval(net, xo)
            e = H - ho
            L += wd * np.mean(e**2)
            g[sl] += wd * 2 * (e @ dH) / len(xo)
        # physics residual
        xc = data["xc"][z]
        H, Hp, dH, dHp = net_eval(net, xc)
        r = k[z] * H * Hp + q_hat
        L += wr * np.mean(r**2)
        dr = k[z] * (Hp[:, None] * dH + H[:, None] * dHp)
        g[sl] += wr * 2 * (r @ dr) / len(xc)
        g[2 * npar + z] += wr * 2 * np.mean(r * k[z] * H * Hp)
    # boundary conditions (reservoir levels)
    for z, xb, hb in [(0, 0.0, 1.0), (1, 1.0, hL / h0)]:
        H, _, dH, _ = net_eval(nets[z], np.array([xb]))
        e = H[0] - hb
        L += wb * e**2
        g[z * npar:(z + 1) * npar] += wb * 2 * e * dH[0]
    # interface continuity of H
    Ha, _, dHa, _ = net_eval(nets[0], np.array([xi1]))
    Hb, _, dHb, _ = net_eval(nets[1], np.array([xi1]))
    e = Ha[0] - Hb[0]
    L += wi * e**2
    g[0:npar] += wi * 2 * e * dHa[0]
    g[npar:2 * npar] -= wi * 2 * e * dHb[0]
    return L, g


def make_data(rng, n_obs=8, sigma=0.02):
    x_obs = np.linspace(0.5, Ltot - 0.5, n_obs)
    h_obs = surface_layered(x_obs, h0, hL, lengths, ks_true) + rng.normal(0, sigma, n_obs)
    xi = x_obs / Ltot; H = h_obs / h0
    m = xi < xi1
    return {"xi": [xi[m], xi[~m]], "H": [H[m], H[~m]],
            "xc": [np.linspace(0, xi1, NCOL), np.linspace(xi1, 1, NCOL)],
            "x_obs": x_obs, "h_obs": h_obs}


def init_params(rng):
    p = []
    for _ in range(2):
        p += list(rng.normal(0, 0.5, NH)) + list(rng.normal(0, 2.0, NH)) + \
             list(rng.normal(0, 1.0, NH)) + [0.5]
    p += [0.0, 0.0]                      # log k1 = log k2 = 0 (k = 1 m/day)
    return np.array(p)


def grad_check():
    rng = np.random.default_rng(0)
    data = make_data(rng); p = init_params(rng)
    w = (1.0, 1.0, 10.0, 10.0)
    _, g = loss_and_grad(p, data, w)
    eps = 1e-6; idx = rng.choice(len(p), 25, replace=False)
    fd = np.array([(loss_and_grad(p + eps * np.eye(len(p))[i], data, w)[0] -
                    loss_and_grad(p - eps * np.eye(len(p))[i], data, w)[0]) / (2 * eps)
                   for i in idx])
    return float(np.max(np.abs(fd - g[idx]) / (np.abs(fd) + 1e-8)))


def train(seed, sigma=0.02, n_obs=8):
    rng = np.random.default_rng(seed)
    data = make_data(rng, n_obs, sigma)
    p = init_params(rng)
    w = (100.0, 1.0, 100.0, 100.0)
    res = minimize(loss_and_grad, p, args=(data, w), jac=True, method="L-BFGS-B",
                   options={"maxiter": 20000, "maxfun": 40000, "ftol": 1e-15, "gtol": 1e-10})
    nets, logk = unpack(res.x)
    return np.exp(logk), res, nets, data


if __name__ == "__main__":
    err = grad_check()
    print("max relative gradient error vs finite differences:", err)
    results = []
    for seed in range(20):
        k, res, nets, data = train(seed)
        results.append({"seed": seed, "k1": k[0], "k2": k[1], "loss": res.fun, "nit": res.nit})
        print(seed, k, res.fun, res.nit)
    k1 = np.array([r["k1"] for r in results]); k2 = np.array([r["k2"] for r in results])
    summary = {"grad_check_max_rel_err": err, "q_true": q_true, "k_true": ks_true,
               "k1_mean": k1.mean(), "k1_std": k1.std(ddof=1),
               "k2_mean": k2.mean(), "k2_std": k2.std(ddof=1),
               "k1_rel_err_mean": abs(k1.mean() - 2.0) / 2.0,
               "k2_rel_err_mean": abs(k2.mean() - 0.5) / 0.5,
               "runs": results}
    json.dump(summary, open(ROOT / "results" / "results_pinn.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=1))
