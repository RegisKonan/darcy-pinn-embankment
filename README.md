# Physics-informed neural networks for permeability identification in zoned embankments

**Status: work in progress** (Regis Djaha, 2026)

This repository studies an inverse problem: recovering the permeabilities of the zones of an embankment from noisy piezometer measurements of the free surface. It builds on my AIMS Rwanda essay, [Application of Darcy's law in a 2D porous embankment](https://github.com/RegisKonan/AIMS_master_embankment).

## Problem

Under the Dupuit–Forchheimer assumption, steady unconfined flow through an embankment of length L made of n zones in series obeys

    q = -k_i h dh/dx  in zone i,   h(0) = h0,   h(L) = hL,

with h continuous at the interfaces. Each zone acts as a resistance L_i / k_i in series, so

    q = (h0^2 - hL^2) / (2 * sum_i L_i / k_i).

The slope of the free surface jumps at each interface by the ratio of the permeabilities, which motivates a domain-decomposed PINN.

## Method

- One small MLP per zone (1 hidden layer, 16 tanh units) for the nondimensional free surface H(ξ) = h/h0.
- The permeabilities are trainable parameters, learned as log k to keep them positive.
- Loss: data misfit at the piezometers + Dupuit residual at collocation points + boundary conditions + continuity of h at the interfaces.
- Training: Adam (5000 steps), then L-BFGS.
- Synthetic data: analytic solution + Gaussian noise of standard deviation σ on h; each run uses a different noise seed.
- Baseline: linear least squares on h² (exact for this model).

## Code

| File | Content |
|---|---|
| `code/analytic.py` | Analytic solutions (zones in series, inclined bed) and Runge–Kutta shooting solvers |
| `code/verify_analytic.py` | Numerical verification of the analytic solutions (figures 1 and 2) |
| `code/pinn_inverse_torch_n.py` | **Main code**: PINN for n zones in PyTorch |
| `code/pinn_inverse_torch.py` | Two-zone version (reproduced exactly by the n-zone code) |
| `code/pinn_inverse.py` | First NumPy implementation with hand-derived gradients |
| `code/fig3_and_baseline.py`, `code/fig3_torch.py` | Least-squares baseline and figure 3 |
| `results/` | Results of the experiments below (mean, std and every run) |

## Usage

```bash
pip install -r requirements.txt
cd code
# two zones (default): L = 4 + 6 m, k = 2 and 0.5 m/day, 20 noise seeds
python pinn_inverse_torch_n.py
# three zones, 6 piezometers per zone, 100 seeds
python pinn_inverse_torch_n.py --lengths 3 4 3 --ks 2 0.5 1 --obs-per-zone 6 --seeds 100 --out ../results/results_n3_6-6-6_s100.json
```

Main options: `--lengths`, `--ks`, `--h0`, `--hL`, `--n-obs` or `--obs-per-zone`, `--sigma`, `--hidden`, `--layers`, `--seeds`.

## Results so far

Mean ± standard deviation of the identified permeabilities over the noise seeds (h0 = 6 m, hL = 1 m).

Zone lengths: 10 m for one zone, 4 + 6 m for two zones, 3 + 4 + 3 m for three zones. Permeabilities in m/day; the three-zone cases all use k = (2, 0.5, 1). "8" means 8 piezometers evenly spaced between x = 0.5 m and 9.5 m (3 in zone 1 and 5 in zone 2 for the two-zone case); "6-6-6" means 6 per zone, evenly spaced inside each zone.

| Case | Piezometers | σ (m) | Runs | k1 | k2 | k3 |
|---|---|---|---|---|---|---|
| 1 zone, k = 1 | 8 | 0.02 | 20 | 0.9996 ± 0.0007 | | |
| 2 zones, k = (2, 0.5) | 8 (3-5) | 0.02 | 20 | 1.984 ± 0.097 | 0.5005 ± 0.0039 | |
| 3 zones, k = (2, 0.5, 1) | 6-6-6 | 0.01 | 20 | 2.004 ± 0.037 | 0.4998 ± 0.0021 | 1.0005 ± 0.0045 |
| 3 zones | 6-6-6 | 0.02 | 100 | 2.007 ± 0.067 | 0.4998 ± 0.0040 | 0.9987 ± 0.0107 |
| 3 zones | 10-4-4 | 0.02 | 100 | 2.015 ± 0.060 | 0.4995 ± 0.0037 | 0.9982 ± 0.0128 |
| 3 zones | 6-6-6 | 0.05 | 20 | 2.026 ± 0.186 | 0.4975 ± 0.0110 | 0.9997 ± 0.0255 |

Observations:

- The estimates are unbiased, and their spread grows roughly linearly with the noise level σ.
- The **total resistance** Σ L_i / k_i is recovered very precisely (12.505 ± 0.012 for a true value of 12.5, three zones): it is fixed by the discharge.
- **How it is split between zones** is less certain: neighbouring zones are negatively correlated (about −0.7). The most permeable zone (lowest resistance) is the hardest to identify.
- Moving piezometers towards zone 1 (10-4-4 instead of 6-6-6) does not change the precision significantly (bootstrap confidence intervals of the std ratios include 1).

## Limitations

The data are generated with the same 1D Dupuit model used in the inversion ("inverse crime"), so these results are a verification of the method, not a validation.

## Next steps

- [ ] Data with permeability varying inside each zone, k(x), to test the PINN under model error (target: the equivalent harmonic-mean permeability).
- [ ] Reference data from a 2D free-surface solver.
- [ ] Uncertainty quantification: deep ensembles and MC dropout as baselines, then a Bayesian PINN with priors on log k.
- [ ] Inclined bed.

## Contact

Regis Djaha · regiskonan056@gmail.com · [GitHub](https://github.com/RegisKonan)
