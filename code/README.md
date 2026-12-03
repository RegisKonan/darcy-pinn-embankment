# Code

All scripts are run from this folder (`cd code`). They read and write results in `../results/` and figures in `../figures/`.

## Overview

| Script | Role | Writes |
|---|---|---|
| `analytic.py` | Library of analytic Dupuit solutions and Runge–Kutta shooting solvers | — |
| `verify_analytic.py` | Numerical verification of the analytic solutions | `results/results_analytic.json`, `figures/fig1_layered.pdf`, `figures/fig2_inclined.pdf` |
| `fig0_schematic.py` | Schematic of the zoned and inclined embankments | `figures/fig0_schematic.pdf` |
| `pinn_inverse_torch_n.py` | **Main code**: PINN for n zones (PyTorch) | `results/results_pinn_torch_n.json` (or `--out`) |
| `pinn_inverse_torch.py` | PINN for two zones (PyTorch) | `results/results_pinn_torch.json` |
| `pinn_inverse.py` | PINN for two zones in plain NumPy, with hand-derived gradients | `results/results_pinn.json` |
| `fig3_torch.py` | Figure 3 (PyTorch PINN) and least-squares baseline | `figures/fig3_pinn.pdf` |
| `fig3_and_baseline.py` | Same figure from the NumPy PINN | `results/results_baseline.json`, `figures/fig3_pinn_numpy.pdf` |

## Analytic solutions: `analytic.py`

Under the Dupuit assumption, the discharge per unit width is q = −k h dh/dx.

- `q_layered`, `interface_heads`, `surface_layered`: zones in series on a horizontal bed. The discharge is
  q = (h0² − hL²) / (2 Σ Lᵢ/kᵢ), and h² is piecewise linear in x.
- `q_inclined`, `shoot_inclined`, `q_inclined_shooting`: homogeneous embankment on a bed inclined at angle θ, where q = k h (sin θ − cos θ dh/dx).
- The shooting functions integrate the ODE with SciPy `solve_ivp` (RK45, tolerances 1e-12) and find q with `brentq`. They are used only to verify the analytic formulas.

## The PINN: `pinn_inverse_torch_n.py`

The unknowns are the free surface and the permeabilities.

- **Nondimensionalisation:** ξ = x/L, H = h/h0, q̂ = qL/h0² (reference k = 1 m/day). The Dupuit residual becomes kᵢ H H′ + q̂ = 0.
- **Networks:** one MLP per zone (default: 1 hidden layer, 16 tanh units) for H(ξ). Splitting the domain lets the slope jump at each interface.
- **Parameters:** log k₁, …, log kₙ are trainable, so the permeabilities stay positive.
- **Loss** (weights in brackets):
  - data misfit at the piezometers (100);
  - Dupuit residual at the collocation points of each zone (1);
  - reservoir levels H(0) = 1 and H(1) = hL/h0 (100);
  - continuity of H at the n − 1 interfaces (100).
- **Training:** Adam (5000 steps, learning rate 1e-3), then L-BFGS (5000 iterations, strong Wolfe line search). H′ is computed with `torch.autograd`.
- **Data:** analytic solution at the piezometer positions + Gaussian noise of standard deviation σ. The discharge q is assumed measured. Each seed gives a new noise realisation; the script reports the mean and standard deviation of k over the seeds.

With the default arguments (2 zones, 8 piezometers), the data and results are identical, seed for seed, to `pinn_inverse_torch.py`. This checks the generalisation to n zones.

### Options

| Option | Default | Meaning |
|---|---|---|
| `--lengths` | `4 6` | Length of each zone (m) |
| `--ks` | `2 0.5` | True permeability of each zone (m/day) |
| `--h0`, `--hL` | `6`, `1` | Upstream and downstream water levels (m) |
| `--n-obs` | `8` | Total number of piezometers (two-zone layout of the paper) |
| `--obs-per-zone` | — | Piezometers per zone: one value for all zones, or one value per zone (replaces `--n-obs`) |
| `--sigma` | `0.02` | Noise standard deviation on h (m) |
| `--hidden`, `--layers` | `16`, `1` | Width and depth of each subnetwork |
| `--ncol` | `60` | Collocation points per zone |
| `--seeds` | `20` | Number of runs (seeds 0 to S − 1) |
| `--adam`, `--lbfgs` | `5000`, `5000` | Adam steps and L-BFGS iterations |
| `--out` | `../results/results_pinn_torch_n.json` | Output file |

### Examples

```bash
python pinn_inverse_torch_n.py                                     # two zones, as in the paper
python pinn_inverse_torch_n.py --lengths 10 --ks 1.0               # one homogeneous zone
python pinn_inverse_torch_n.py --lengths 3 4 3 --ks 2 0.5 1 --obs-per-zone 6
python pinn_inverse_torch_n.py --lengths 3 4 3 --ks 2 0.5 1 --obs-per-zone 10 4 4 --seeds 100
python pinn_inverse_torch_n.py --seeds 5 --adam 2000 --lbfgs 2000  # quick test
```

Long runs can be started in the background (macOS):

```bash
nohup caffeinate -i python -u pinn_inverse_torch_n.py --lengths 3 4 3 --ks 2 0.5 1 \
  --obs-per-zone 6 --seeds 100 --out ../results/results_n3_6-6-6_s100.json > ../log.txt 2>&1 &
```

### Output

The JSON file contains the settings, the true values (`k_true`, `q_true`), the mean and standard deviation of the estimates (`k_mean`, `k_std`), and the result of every run (`runs`).

## Two-zone versions

- `pinn_inverse.py` is the first implementation, in NumPy with gradients derived by hand and checked against finite differences. It is kept as an independent check.
- `pinn_inverse_torch.py` is the same model in PyTorch. Its results are reproduced exactly by `pinn_inverse_torch_n.py`.

## Least-squares baseline

For zones in series, h² is linear in x inside each zone. The baseline fits h² zone by zone by linear least squares on the same noisy data, and deduces kᵢ from the slopes and the measured discharge. It uses the exact model, so it gives a reference for the precision the PINN can reach.

## Reproducing the figures

```bash
python verify_analytic.py     # figures 1 and 2
python fig0_schematic.py      # schematic
python pinn_inverse_torch.py  # two-zone PINN, 20 runs
python fig3_torch.py          # figure 3
```
