"""Corrected Dupuit solutions for free-surface Darcy flow through embankments.

Notation (per unit width):
  k      hydraulic conductivity k = K g / nu  [m/day]  (K intrinsic permeability)
  q      discharge per unit width            [m^2/day]
  h(x)   saturated thickness / free-surface height [m]

Horizontal base, Dupuit:      q = -k h dh/dx
Inclined base (angle theta), Dupuit-Forchheimer for a sloping bed
(x along the bed, h normal to it):
                              q = k h (sin(theta) - cos(theta) dh/dx)
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


# ---------------------------------------------------------------- layered, horizontal
def q_layered(h0, hn, lengths, ks):
    """Exact Dupuit discharge through zones in series (harmonic combination)."""
    lengths = np.asarray(lengths, float)
    ks = np.asarray(ks, float)
    return (h0**2 - hn**2) / (2.0 * np.sum(lengths / ks))


def interface_heads(h0, hn, lengths, ks):
    """Free-surface heights at every zone boundary (h0, h1, ..., hn)."""
    q = q_layered(h0, hn, lengths, ks)
    heads = [h0]
    h2 = h0**2
    for L, k in zip(lengths, ks):
        h2 = h2 - 2.0 * q * L / k
        heads.append(np.sqrt(h2))
    return np.array(heads), q


def surface_layered(x, h0, hn, lengths, ks):
    """h(x) for the layered embankment (h^2 piecewise linear)."""
    heads, q = interface_heads(h0, hn, lengths, ks)
    edges = np.concatenate([[0.0], np.cumsum(lengths)])
    h = np.empty_like(np.asarray(x, float))
    for i, (L, k) in enumerate(zip(lengths, ks)):
        m = (x >= edges[i]) & (x <= edges[i + 1])
        h[m] = np.sqrt(heads[i] ** 2 - 2.0 * q * (x[m] - edges[i]) / k)
    return h


def q_sum_formula(h0, hn, lengths, ks):
    """Formula of the 2022 essay, Q = sum_i k_i (h_{i-1}^2 - h_i^2) / (2 L_i),
    evaluated with the physically correct interface heads."""
    heads, _ = interface_heads(h0, hn, lengths, ks)
    return sum(k * (heads[i] ** 2 - heads[i + 1] ** 2) / (2 * L)
               for i, (L, k) in enumerate(zip(lengths, ks)))


# ---------------------------------------------------------------- inclined base
def _F(hn_norm, h0, hL, L, theta):
    s, c = np.sin(theta), np.cos(theta)
    return (c / s) * ((hL - h0) + hn_norm * np.log((hn_norm - hL) / (hn_norm - h0))) - L


def q_inclined(h0, hL, L, k, theta):
    """Discharge over an impermeable bed inclined at theta (downslope flow),
    from the implicit relation
        L = (cos/sin) [ (hL - h0) + h_n ln((h_n - hL)/(h_n - h0)) ],  h_n = q/(k sin).
    Valid for h0 > hL (branch h_n > h0)."""
    if theta == 0.0:
        return k * (h0**2 - hL**2) / (2 * L)
    lo = h0 * (1 + 1e-12) + 1e-12
    hi = h0 * 10
    while _F(hi, h0, hL, L, theta) > 0:
        hi *= 10
    hn_norm = brentq(_F, lo, hi, args=(h0, hL, L, theta), xtol=1e-14, rtol=1e-14, maxiter=500)
    return k * np.sin(theta) * hn_norm


def shoot_inclined(q, h0, L, k, theta, n=400):
    """Integrate dh/dx = (sin h - q/k) / (cos h) from h(0) = h0."""
    s, c = np.sin(theta), np.cos(theta)
    rhs = lambda x, h: [(s * h[0] - q / k) / (c * h[0])]
    stop = lambda x, h: h[0] - 1e-3
    stop.terminal = True
    sol = solve_ivp(rhs, (0, L), [h0], rtol=1e-12, atol=1e-12, events=stop,
                    dense_output=True)
    return sol


def q_inclined_shooting(h0, hL, L, k, theta):
    """Independent check: find q such that the ODE solution hits hL at x = L."""
    def miss(q):
        sol = shoot_inclined(q, h0, L, k, theta)
        if sol.status == 1:          # surface hit ~0 before L: q too large
            return -1.0 - (L - sol.t[-1])
        return sol.y[0, -1] - hL
    q_lo, q_hi = 1e-9, k * (h0**2) / L * 10 + k * np.sin(theta) * h0 * 10
    return brentq(miss, q_lo, q_hi, xtol=1e-13, rtol=1e-13, maxiter=500)


def q_essay_inclined(h0, hL, L, k, theta, hs):
    """Essay formula (4.2.9) with the squares restored: depends on h_s(x)."""
    return k * (h0**2 - hL**2) / (2 * L) + k * hs * np.sin(theta)
