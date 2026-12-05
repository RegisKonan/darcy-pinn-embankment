"""Synthetic data with permeability varying inside each zone (no inverse crime).

The data are generated with a permeability field k(x) that varies continuously
inside each zone, while the PINN assumes one constant k per zone. The inversion
model is therefore wrong on purpose, as with real data.

Field: in zone i, log k(x) = log k_i + s * g_i(x), where g_i is a stationary
Gaussian random field (zero mean, unit variance, exponential covariance
exp(-|x - x'| / ell)), sampled independently in each zone (different materials).
k_i is then the geometric mean of the zone.

Forward model (exact under Dupuit, horizontal bed): q = -k(x) h dh/dx gives
    h(x)^2 = h0^2 - 2 q int_0^x dx'/k(x'),    q = (h0^2 - hL^2) / (2 int_0^L dx/k).

Target of the inversion: the equivalent permeability of each zone,
    k_eq_i = L_i / int_{zone i} dx/k   (harmonic mean),
which gives exactly the same discharge and the same heads at the interfaces.
The model error is therefore inside the zones: there, h^2 is no longer linear in x.

Usage (figure of one realisation):
    python src/core/heterogeneous.py --lengths 3 4 3 --ks 2 0.5 1 --sigma-logk 0.5 --corr-len 0.5
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]            # repository root
sys.path.insert(0, str(ROOT / "src" / "core"))        # shared modules (analytic, heterogeneous)
import argparse

import numpy as np


def make_field(lengths, ks, sigma_logk, corr_len, rng, pts_per_m=200):
    """Grid x on [0, L] and k(x). Independent Gaussian field of log k in each zone."""
    xs, ks_x = [], []
    x0 = 0.0
    for Li, ki in zip(lengths, ks):
        n = max(int(round(Li * pts_per_m)), 2) + 1
        x = np.linspace(x0, x0 + Li, n)
        if sigma_logk > 0:
            d = np.abs(x[:, None] - x[None, :])
            C = np.exp(-d / corr_len) + 1e-10 * np.eye(n)
            g = np.linalg.cholesky(C) @ rng.standard_normal(n)
        else:
            g = np.zeros(n)
        xs.append(x)
        ks_x.append(ki * np.exp(sigma_logk * g))
        x0 += Li
    # zones share their end points: keep both values (k jumps at the interface)
    return np.concatenate(xs), np.concatenate(ks_x), xs, ks_x


def cumtrapz(y, x):
    """Cumulative trapezoidal integral of y(x), starting at 0."""
    return np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))])


def resistance(xs, ks_x):
    """int dx/k on each zone (trapezoidal rule on the zone's own grid)."""
    return np.array([cumtrapz(1.0 / k, x)[-1] for x, k in zip(xs, ks_x)])


def k_equivalent(lengths, xs, ks_x):
    """Harmonic mean of k(x) on each zone: L_i / int_zone dx/k."""
    return np.asarray(lengths, float) / resistance(xs, ks_x)


def surface(xs, ks_x, h0, hL):
    """Exact Dupuit discharge and free surface on the grid for a field k(x).
    Returns q, x (concatenated grid) and h(x)."""
    R = resistance(xs, ks_x)
    q = (h0**2 - hL**2) / (2.0 * R.sum())
    x_all, h_all, offset = [], [], 0.0
    for x, k, Ri in zip(xs, ks_x, R):
        I = offset + cumtrapz(1.0 / k, x)   # int_0^x dx/k
        x_all.append(x)
        h_all.append(np.sqrt(np.maximum(h0**2 - 2.0 * q * I, 0.0)))
        offset += Ri
    return q, np.concatenate(x_all), np.concatenate(h_all)


def heads_at(x_obs, x, h):
    """Free-surface height at the piezometer positions (linear interpolation on a fine grid)."""
    order = np.argsort(x, kind="stable")
    return np.interp(x_obs, x[order], h[order])


class HeterogeneousSite:
    """One realisation of the heterogeneous embankment, used to make the PINN data."""

    def __init__(self, lengths, ks, h0, hL, sigma_logk, corr_len, field_seed):
        rng = np.random.default_rng(field_seed)
        self.x, self.k, self.xs, self.ks_x = make_field(lengths, ks, sigma_logk, corr_len, rng)
        self.k_eq = k_equivalent(lengths, self.xs, self.ks_x)
        self.q, self.xg, self.hg = surface(self.xs, self.ks_x, h0, hL)

    def h(self, x_obs):
        return heads_at(np.asarray(x_obs, float), self.xg, self.hg)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analytic import surface_layered

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lengths", type=float, nargs="+", default=[3.0, 4.0, 3.0])
    p.add_argument("--ks", type=float, nargs="+", default=[2.0, 0.5, 1.0])
    p.add_argument("--h0", type=float, default=6.0)
    p.add_argument("--hL", type=float, default=1.0)
    p.add_argument("--sigma-logk", type=float, default=0.5)
    p.add_argument("--corr-len", type=float, default=0.5)
    p.add_argument("--field-seed", type=int, default=0)
    p.add_argument("--out", type=str, default=str(ROOT / "figures" / "fig_heterogeneous.pdf"))
    a = p.parse_args()

    S = HeterogeneousSite(a.lengths, a.ks, a.h0, a.hL, a.sigma_logk, a.corr_len, a.field_seed)
    h_eq = surface_layered(S.xg, a.h0, a.hL, a.lengths, S.k_eq)
    print("k_i (geometric mean)   :", np.round(a.ks, 4))
    print("k_eq (harmonic mean)   :", np.round(S.k_eq, 4))
    print(f"q = {S.q:.5f} m^2/day")
    print(f"max |h - h_eq| = {np.max(np.abs(S.hg - h_eq)):.4f} m  "
          "(model error of the piecewise-constant model inside the zones)")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 5), sharex=True)
    ax1.semilogy(S.x, S.k, lw=0.8, label="k(x)")
    edges = np.concatenate([[0], np.cumsum(a.lengths)])
    for i in range(len(a.lengths)):
        ax1.hlines(S.k_eq[i], edges[i], edges[i + 1], colors="C1", lw=2,
                   label="k_eq (harmonic mean)" if i == 0 else None)
    ax1.set_ylabel("k [m/day]"); ax1.legend(fontsize=8)
    ax2.plot(S.xg, S.hg, label="heterogeneous k(x)")
    ax2.plot(S.xg, h_eq, "--", label="zones with k_eq")
    ax2.set_xlabel("x [m]"); ax2.set_ylabel("h [m]"); ax2.legend(fontsize=8)
    for e in edges[1:-1]:
        for ax in (ax1, ax2):
            ax.axvline(e, color="grey", lw=0.5)
    fig.tight_layout(); fig.savefig(a.out)
    print("figure written to", a.out)
