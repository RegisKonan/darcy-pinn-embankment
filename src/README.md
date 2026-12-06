# Source code

Run every script **from the repository root**, for example `python src/core/pinn_inverse_torch_n.py`.
Scripts find `results/` and `figures/` by themselves, so they also work from another folder.
Scripts outside `core/` add `src/core/` to the Python path, so the shared modules are always found.

```
src/
  core/            shared modules and the main PINN
  homogeneous/     zones with constant k (data from the same model as the inversion)
  heterogeneous/   k varying inside each zone: baselines and model-error analysis
  verification/    checks of the analytic solutions and of the data generator
  diagnostics/     training diagnostics of a PINN run (convergence, over-fitting)
```

## `core/`: shared modules and the main PINN

| Script | Role | Writes |
|---|---|---|
| `analytic.py` | Analytic Dupuit solutions (zones in series, inclined bed) and Runge–Kutta shooting solvers | — |
| `heterogeneous.py` | Generator of heterogeneous data: k(x) varies inside each zone; run alone, it draws one realisation | `figures/fig_heterogeneous.pdf` |
| `pinn_inverse_torch_n.py` | **Main code**: PINN for n zones (PyTorch), homogeneous or heterogeneous data | `results/results_pinn_torch_n.json` (or `--out`) |

## `homogeneous/`: first experiments (constant k per zone)

| Script | Role | Writes |
|---|---|---|
| `pinn_inverse.py` | PINN for two zones in plain NumPy, with hand-derived gradients checked by finite differences | `results/results_pinn.json` |
| `pinn_inverse_torch.py` | Same PINN in PyTorch; reproduced exactly by `core/pinn_inverse_torch_n.py` | `results/results_pinn_torch.json` |
| `fig0_schematic.py` | Schematic of the zoned and inclined embankments | `figures/fig0_schematic.pdf` |
| `fig3_torch.py` | Figure 3 (PyTorch PINN) and least-squares baseline | `figures/fig3_pinn.pdf` |
| `fig3_and_baseline.py` | Same figure from the NumPy PINN | `results/results_baseline.json`, `figures/fig3_pinn_numpy.pdf` |

## `heterogeneous/`: model error (NumPy only)

| Script | Role | Writes |
|---|---|---|
| `ls_baseline_n.py` | Least squares for n zones on the same data as the PINN (same piezometers, noise seeds and field), with or without h(L) = hL imposed | `results/results_ls_*.json` (with `--out`) |
| `model_error_analysis.py` | Separates optimisation, representation error and identifiability: nonlinear LS on h from several starts, interface-only identification, sensitivity matrix and Cramér–Rao bound | — (prints) |
| `multi_field_ls.py` | Same baselines over several realisations of the field | `results/results_multifield_ls_*.json` (with `--out`) |

## `verification/`: checks

| Script | Role | Writes |
|---|---|---|
| `verify_analytic.py` | Analytic solutions against shooting solutions | `results/results_analytic.json`, `figures/fig1_layered.pdf`, `figures/fig2_inclined.pdf` |
| `verify_heterogeneous.py` | Data generator: quadrature convergence, independent RK4 solution, field statistics, grid refinement of one realisation, interface continuity (NumPy only) | — (prints) |

## `diagnostics/`: training diagnostics

| Script | Role | Writes |
|---|---|---|
| `plot_training.py` | Loss and its four terms during training (one seed), and fit errors over all seeds: training piezometers, unseen validation piezometers, true surface, against the noise σ | `figures/<results name>_training.pdf` |

## The PINN (`core/pinn_inverse_torch_n.py`)

- **Nondimensionalisation:** ξ = x/L, H = h/h0, q̂ = qL/h0² (reference k = 1 m/day). The Dupuit residual is kᵢ H H′ + q̂ = 0.
- **Networks:** one MLP per zone (default 1 hidden layer, 16 tanh units) for H(ξ), so the slope can jump at each interface.
- **Parameters:** log k₁, …, log kₙ are trainable (k stays positive).
- **Loss:** data misfit at the piezometers (weight 100) + Dupuit residual at collocation points (weight `--w-res`, default 1) + reservoir levels H(0) = 1 and H(1) = hL/h0 (100) + continuity of H at the n − 1 interfaces (100).
- **Training:** Adam (5000 steps, learning rate 1e-3), then L-BFGS (5000 iterations, strong Wolfe line search); H′ by `torch.autograd`.
- **Data:** free surface at the piezometers + Gaussian noise (std `--sigma`); the discharge q is assumed measured. Each seed is a new noise realisation.
- **Output (JSON):** settings, `k_true`, `k_target` (k_eq for heterogeneous data), `q_true`, `k_mean`, `k_std` and every run. Each run also stores its final loss terms (`terms`), the L-BFGS iteration count (`lbfgs`), the loss history (`history`), and three fit errors on h: `rmse_train` (training piezometers), `rmse_val` (unseen validation piezometers) and `rmse_true` (to the true, noise-free surface). The log prints the total resistance Σ Lᵢ/kᵢ, the median fit errors against σ and the median loss terms.
- **Reading the fit errors:** without over-fitting, `rmse_train` is slightly below σ, `rmse_val` slightly above σ and `rmse_true` well below σ.

With the default arguments (2 zones, 8 piezometers), the results are identical, seed for seed, to `homogeneous/pinn_inverse_torch.py`.

### Options

| Option | Default | Meaning |
|---|---|---|
| `--lengths` | `4 6` | Length of each zone (m) |
| `--ks` | `2 0.5` | Permeability of each zone (m/day); geometric mean of the zone for heterogeneous data |
| `--h0`, `--hL` | `6`, `1` | Upstream and downstream water levels (m) |
| `--n-obs` | `8` | Total number of piezometers, evenly spaced on [0.5, L − 0.5] m |
| `--obs-per-zone` | — | Piezometers per zone: one value for all zones, or one value per zone (replaces `--n-obs`) |
| `--sigma` | `0.02` | Noise standard deviation on h (m) |
| `--sigma-logk` | `0` | Std of log k inside each zone; 0 = homogeneous zones, > 0 = heterogeneous data |
| `--corr-len` | `0.5` | Correlation length of log k inside a zone (m) |
| `--field-seed` | `0` | Seed of the permeability field (the same field for all noise seeds) |
| `--w-res` | `1` | Weight of the Dupuit residual (data, boundary and interface terms: 100) |
| `--hidden`, `--layers` | `16`, `1` | Width and depth of each subnetwork |
| `--ncol` | `60` | Collocation points per zone |
| `--seeds` | `20` | Number of runs (noise seeds 0 to S − 1) |
| `--adam`, `--lbfgs` | `5000`, `5000` | Adam steps and L-BFGS iterations |
| `--log-every` | `50` | Record the loss and its four terms every N Adam steps / L-BFGS evaluations (`history` in the JSON); 0 = off |
| `--n-val` | `5` | Validation piezometers per zone, not used for training (own noise stream, so training data are unchanged); 0 = off |
| `--out` | `results/results_pinn_torch_n.json` | Output file |

## Heterogeneous data (`core/heterogeneous.py`)

log k(x) = log kᵢ + s·g(x), with s = `--sigma-logk`. In each zone, g is a stationary Gaussian random field with zero mean, **unit variance** and exponential covariance

```latex
\operatorname{Cov}[g(x), g(x')] = \exp\left(-\frac{|x - x'|}{\ell_c}\right)
```

where ℓ_c = `--corr-len`. So s is the standard deviation of log k, and kᵢ is the geometric mean of the zone. Fields of different zones are independent (different materials). Sampling: uniform grid of 200 points per metre, g = C^{1/2} ξ with the Cholesky factor of the covariance matrix (jitter 1e-10) and ξ standard normal, using `numpy.random.default_rng(--field-seed)`. Between grid points, 1/k is linear.

The free surface is exact for this field: h² = h0² − 2q ∫ dx/k, with q = (h0² − hL²) / (2 ∫₀ᴸ dx/k). The PINN still assumes one constant k per zone, so its model is wrong inside the zones, as with real data. The target of each zone is the equivalent permeability k_eq = Lᵢ / ∫ dx/k (harmonic mean), which gives the same discharge and the same heads at the interfaces.

## Examples

```bash
# figure of one heterogeneous realisation
python src/core/heterogeneous.py --sigma-logk 0.3
# PINN on heterogeneous data, field 0, physics weight 100
python src/core/pinn_inverse_torch_n.py --lengths 3 4 3 --ks 2 0.5 1 --obs-per-zone 6 \
  --sigma-logk 0.3 --w-res 100 --out results/results_n3_het03_wres100.json
# long run in the background (macOS)
nohup caffeinate -i python -u src/core/pinn_inverse_torch_n.py --lengths 3 4 3 --ks 2 0.5 1 \
  --obs-per-zone 6 --seeds 100 --out results/results_n3_6-6-6_s100.json > log.txt 2>&1 &
# baselines and checks (NumPy only)
python src/heterogeneous/multi_field_ls.py --sigma-logk 0.3 --field-seeds 0 1 2 3 4
python src/heterogeneous/model_error_analysis.py --sigma-logk 0.3
python src/verification/verify_heterogeneous.py
# figures of the paper
python src/verification/verify_analytic.py     # figures 1 and 2
python src/homogeneous/fig0_schematic.py       # schematic
python src/homogeneous/pinn_inverse_torch.py   # two-zone PINN, 20 runs
python src/homogeneous/fig3_torch.py           # figure 3
```
