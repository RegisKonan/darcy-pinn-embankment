"""Schematic of the two configurations (Figure 1 of the paper).

(a) zoned embankment on a horizontal impermeable bed
(b) homogeneous embankment on an impermeable bed inclined at theta
Writes figures/fig0_schematic.pdf
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]            # repository root
sys.path.insert(0, str(ROOT / "src" / "core"))        # shared modules (analytic, heterogeneous)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from analytic import surface_layered, q_inclined, shoot_inclined

WATER = "#cfe3f3"; WATER_EDGE = "#1f4e79"
Z1 = "#efe3c8"; Z2 = "#dcc79e"; BED = "#7f7f7f"

plt.rcParams.update({"font.size": 9, "figure.dpi": 200})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.25, 1]})

# ------------------------------------------------------------------ (a) zoned, horizontal
h0, hn, L1, L = 6.0, 1.0, 4.0, 10.0
x = np.linspace(0, L, 400)
h = surface_layered(x, h0, hn, [L1, L - L1], [2.0, 0.5])
H = 7.2                                                   # embankment height
a.add_patch(Rectangle((0, 0), L1, H, fc=Z1, ec="k", lw=0.8))
a.add_patch(Rectangle((L1, 0), L - L1, H, fc=Z2, ec="k", lw=0.8))
a.fill_between(x, 0, h, color=WATER, alpha=0.85, lw=0)
a.plot(x, h, color=WATER_EDGE, lw=1.6)
a.add_patch(Rectangle((-2.2, 0), 2.2, h0, fc=WATER, ec="none"))          # upstream reservoir
a.add_patch(Rectangle((L, 0), 2.2, hn, fc=WATER, ec="none"))            # downstream reservoir
a.plot([-2.2, 0], [h0, h0], color=WATER_EDGE, lw=1.2)
a.plot([L, L + 2.2], [hn, hn], color=WATER_EDGE, lw=1.2)
a.add_patch(Rectangle((-2.2, -0.45), L + 4.4, 0.45, fc=BED, ec="none", hatch="////"))
# piezometers
xp = np.linspace(0.5, 9.5, 8)
hp = surface_layered(xp, h0, hn, [L1, L - L1], [2.0, 0.5])
for xi, hi in zip(xp, hp):
    a.plot([xi, xi], [0, hi + 0.9], color="#555555", lw=0.6)
    a.plot(xi, hi, "o", color="#c0392b", ms=3)
# flow arrows
for yy in (1.0, 2.2):
    a.annotate("", xy=(8.6, yy * 0.6 + 0.2), xytext=(1.2, yy + 0.2),
               arrowprops=dict(arrowstyle="->", color=WATER_EDGE, lw=0.9))
# labels
a.text(-1.1, h0 + 0.25, "$h_0$", ha="center")
a.text(L + 1.1, hn + 0.25, "$h_n$", ha="center")
a.text(L1 / 2, H + 0.35, "zone 1 ($k_1$)", ha="center", fontsize=8)
a.text(L1 + (L - L1) / 2, H + 0.35, "zone 2 ($k_2$)", ha="center", fontsize=8)
a.annotate("free surface\n$h(x)$", xy=(8.6, float(surface_layered(np.array([8.6]), h0, hn, [L1, L - L1], [2.0, 0.5])[0])), xytext=(10.25, 4.3), color=WATER_EDGE, fontsize=8, arrowprops=dict(arrowstyle="->", color=WATER_EDGE, lw=0.7))
a.text(3.0, 0.45, "$q$", color=WATER_EDGE, fontsize=10)

a.annotate("", xy=(0, -1.0), xytext=(L1, -1.0), arrowprops=dict(arrowstyle="<->", lw=0.7))
a.annotate("", xy=(L1, -1.0), xytext=(L, -1.0), arrowprops=dict(arrowstyle="<->", lw=0.7))
a.text(L1 / 2, -1.55, "$L_1$", ha="center"); a.text((L1 + L) / 2, -1.55, "$L_2-L_1$", ha="center")
a.text(1.0, 4.3, "saturated\nzone", fontsize=7, color=WATER_EDGE, ha="center",
       bbox=dict(fc=WATER, ec="none", pad=0.6))
a.text(7.4, 6.35, "unsaturated zone", fontsize=7, color="#5a4a2a", ha="center",
       bbox=dict(fc=Z2, ec="none", pad=0.6))
a.annotate("", xy=(L + 3.3, 6.4), xytext=(L + 3.3, 8.2),
           arrowprops=dict(arrowstyle="-|>", color="k", lw=0.9))
a.text(L + 3.55, 7.1, "$g$", fontsize=9)
a.text(-2.2, 8.4, "(a)", fontweight="bold")
a.set_xlim(-2.4, L + 4.1); a.set_ylim(-1.9, 8.6); a.set_aspect("equal"); a.axis("off")

# ------------------------------------------------------------------ (b) homogeneous, inclined
th = np.deg2rad(15); k = 1.0
q = q_inclined(h0, hn, L, k, th)
sol = shoot_inclined(q, h0, L, k, th)
xs = np.linspace(0, L, 300); hs = sol.sol(xs)[0]
c, sn = np.cos(th), np.sin(th)
nx, ny = sn, c                                   # unit normal to the bed (pointing up)
Xb, Yb = xs * c, -xs * sn                        # bed points (bed descends to the right)
Xs, Ys = Xb + hs * nx, Yb + hs * ny              # free surface
Hn = 7.2
Xt, Yt = Xb + Hn * nx, Yb + Hn * ny              # top of embankment
b.add_patch(Polygon(np.column_stack([np.r_[Xb, Xt[::-1]], np.r_[Yb, Yt[::-1]]]),
                    closed=True, fc=Z1, ec="k", lw=0.8))
b.add_patch(Polygon(np.column_stack([np.r_[Xb, Xs[::-1]], np.r_[Yb, Ys[::-1]]]),
                    closed=True, fc=WATER, ec="none", alpha=0.85))
b.plot(Xs, Ys, color=WATER_EDGE, lw=1.6)
ext = np.array([-1.2, L + 1.2])
b.plot(ext * c, -ext * sn, color=BED, lw=3)                       # impermeable bed
# horizontal reference and angle at the upstream foot
b.plot([0, 3.2], [0, 0], color="k", lw=0.6, ls="--")
arc = np.linspace(-th, 0, 30)
b.plot(2.6 * np.cos(arc), 2.6 * np.sin(arc), color="k", lw=0.7)
b.text(2.75, -0.42, r"$\theta$", fontsize=9)
# h0 and hL as normal dimension lines
for xi, lab, off in [(0.0, "$h_0$", -0.9), (L, "$h_L$", 0.25)]:
    hi = sol.sol(xi)[0] if xi > 0 else h0
    bx, by = xi * c, -xi * sn
    b.annotate("", xy=(bx + hi * nx, by + hi * ny), xytext=(bx, by),
               arrowprops=dict(arrowstyle="<->", lw=0.7))
    b.text(bx + 0.5 * hi * nx + off, by + 0.5 * hi * ny, lab, fontsize=8)

p1 = (2.0 * c + 1.0 * nx, -2.0 * sn + 1.0 * ny); p2 = (7.5 * c + 1.0 * nx, -7.5 * sn + 1.0 * ny)
b.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="->", color=WATER_EDGE, lw=0.9))
b.text(4.6 * c + 1.5 * nx, -4.6 * sn + 1.5 * ny, "$q$", color=WATER_EDGE, fontsize=10)

def at(sx, hy):
    return sx * c + hy * nx, -sx * sn + hy * ny
px, py = at(2.6, 2.3)
b.text(px, py, "saturated zone", fontsize=7, color=WATER_EDGE, rotation=-np.rad2deg(th),
       ha="center", va="center", bbox=dict(fc=WATER, ec="none", pad=0.6))
px, py = at(0.9, 6.55)
b.text(px, py, "$k$", fontsize=9, ha="center", va="center")
hx = float(sol.sol(8.0)[0]); px, py = at(8.0, hx + 0.8)
b.text(px, py, "$h(x)$", color=WATER_EDGE, fontsize=8, ha="center", va="center")
px, py = at(4.7, 6.45)
b.text(px, py, "unsaturated zone", fontsize=7, color="#5a4a2a", rotation=-np.rad2deg(th),
       ha="center", va="center", bbox=dict(fc=Z1, ec="none", pad=0.6))
gx = L * c + Hn * sn - 0.2
b.annotate("", xy=(gx, 4.9), xytext=(gx, 6.9), arrowprops=dict(arrowstyle="-|>", color="k", lw=0.9))
b.text(gx + 0.25, 5.8, "$g$", fontsize=9)
b.text(-1.4, 8.4, "(b)", fontweight="bold")
b.set_xlim(-1.6, L * c + Hn * sn + 0.9); b.set_ylim(-L * sn - 1.2, 8.6); b.set_aspect("equal"); b.axis("off")

fig.tight_layout()
fig.savefig(ROOT / "figures" / "fig0_schematic.pdf")
print("written figures/fig0_schematic.pdf")


## python src/homogeneous/fig0_schematic.py