# Summary of results (as of 6 December 2026)

Three-zone embankment unless stated otherwise: lengths 3 + 4 + 3 m, nominal k = (2, 0.5, 1) m/day,
h0 = 6 m, hL = 1 m, discharge q known. PINN: one MLP per zone (1 hidden layer, 16 tanh units),
log k learned, Adam (5000 steps) then L-BFGS (5000 iterations), 20 noise seeds per experiment.
Biases are given in % of the target; "rel. std" is the spread over noise seeds.

## 1. Homogeneous zones (data from the same model: verification only)

| Case | Piezometers | σ (m) | Runs | k1 | k2 | k3 |
|---|---|---|---|---|---|---|
| 1 zone, k = 1 | 8 | 0.02 | 20 | 0.9996 ± 0.0007 | | |
| 2 zones (4 + 6 m), k = (2, 0.5) | 8 (3-5) | 0.02 | 20 | 1.984 ± 0.097 | 0.5005 ± 0.0039 | |
| 3 zones | 6-6-6 | 0.01 | 20 | 2.004 ± 0.037 | 0.4998 ± 0.0021 | 1.0005 ± 0.0045 |
| 3 zones | 6-6-6 | 0.02 | 100 | 2.007 ± 0.067 | 0.4998 ± 0.0040 | 0.9987 ± 0.0107 |
| 3 zones | 10-4-4 | 0.02 | 100 | 2.015 ± 0.060 | 0.4995 ± 0.0037 | 0.9982 ± 0.0128 |
| 3 zones | 6-6-6 | 0.05 | 20 | 2.026 ± 0.186 | 0.4975 ± 0.0110 | 0.9997 ± 0.0255 |

- No bias; the spread grows roughly linearly with σ.
- Total resistance Σ L_i/k_i recovered almost exactly (12.505 ± 0.012 for 12.5); neighbouring zones negatively correlated.
- Zone 1 (most permeable, 12 % of the resistance) is the least precise.
- Moving piezometers to zone 1 (10-4-4) does not change the precision significantly (bootstrap).
- The least-squares baseline gives the same picture (no bias, similar spread).

### 1.1 Training diagnostics: convergence and over-fitting

Runs with the loss history, the final loss terms and 5 validation piezometers per zone that are never
used for training (`--log-every 50 --n-val 5`, now the defaults). Figures: `figures/results_n3_6-6-6_diag_training.pdf`
and `figures/results_n2_check_training.pdf` (`src/diagnostics/plot_training.py`).

- **Reproducibility.** The k of the diagnostic run are identical to the earlier 6-6-6 run (difference 0.0), and the
  two-zone check gives k1 = 1.984 ± 0.097, k2 = 0.5005 ± 0.0039, as in the paper.
- **Convergence.** Adam brings the loss from about 10² to 10⁻¹; L-BFGS then drops it quickly and the loss is flat
  after about 750 evaluations. L-BFGS often reaches its 5000-iteration limit (11 of 20 runs, three zones) only
  because its stopping tolerances (1e-12, 1e-15) are very strict; the loss no longer changes.
- **Over-fitting.** Expected values without over-fitting (σ = 20 mm): about 19 mm on the training piezometers,
  21 mm on the validation piezometers and 7 mm to the true surface.

| Case | w_res | RMSE train | RMSE validation | RMSE true surface | Rel. std k1 / k2 / k3 | Bias k1 / k2 / k3 |
|---|---|---|---|---|---|---|
| 2 zones, 8 piezometers | 1 | 7.6 mm | 25.0 mm | 13.5 mm | 4.9 / 0.77 % | -0.8 / +0.1 % |
| 3 zones, 6-6-6 | 1 | 15.1 mm | 21.3 mm | 10.1 mm | 3.7 / 0.84 / 1.0 % | +0.4 / -0.1 / +0.1 % |
| 3 zones, 6-6-6 | 10 | 17.7 mm | 20.1 mm | 7.2 mm | 3.2 / 0.72 / 0.85 % | +0.5 / 0.0 / -0.1 % |
| 3 zones, 6-6-6 | 100 | 18.4 mm | 20.1 mm | 6.1 mm | 3.0 / 0.69 / 0.84 % | +0.6 / 0.0 / -0.1 % |
| LS + BC (reference) | — | | | | 2.6 / 0.68 / 0.86 % | |

Medians over 20 seeds for the RMSE.

- With the default weight (w_res = 1) the networks fit part of the measurement noise by violating the Dupuit
  residual slightly: strongly with 8 piezometers (training error 7.6 mm against a noise of 20 mm), mildly with 18.
- A larger residual weight removes the over-fitting (w_res = 100: all three errors at their expected values) and
  brings the spread of k down to that of the least-squares baseline. **The physics term acts as a regulariser
  against measurement noise.**
- The estimates stay unbiased in every case: over-fitting costs precision, not accuracy.
- With 20 seeds each standard deviation is itself uncertain by about 16 %; the conclusion rests on all metrics
  moving together, not on one difference.

## 2. Heterogeneous zones (no inverse crime)

Data: log k(x) = log k_i + s g(x) inside each zone, g a zero-mean, unit-variance Gaussian field with
covariance exp(-|x - x'| / 0.5 m), independent between zones (`src/core/heterogeneous.py`). The PINN still
assumes one constant k per zone. Target: the equivalent permeability k_eq = L_i / ∫ dx/k (harmonic mean),
which reproduces the discharge and the interface heads exactly (1D series flow).

### 2.1 Verification of the generator (`src/verification/verify_heterogeneous.py`)

- Quadrature of ∫ dx/k: second-order convergence on a closed-form case (error 5e-7 at 200 points/m).
- Free surface vs an independent RK4 solution on the same field: differences 1e-13 to 1e-9 m; h(L) = hL without adjustment.
- Field statistics (2000 realisations, pooled): mean -0.005, variance 1.012, correlation at ℓ_c 0.375 (expected 0.368).
- Refinement of one realisation (AR(1) sampling then subsampling): at 200 points/m, error 0.07 % on k_eq and 1.4 mm on h.
- Convention: 1/k is linear between grid points (taking k linear instead changes h(L) by about 5 mm).

### 2.2 One field (field seed 0): effect of the heterogeneity and of the residual weight

| s = σ_logk | w_res | Bias k1 | Bias k2 | Bias k3 | Total resistance | Rel. std (k1/k2/k3) |
|---|---|---|---|---|---|---|
| 0 | 1 | +0.4 | -0.1 | +0.1 | +0.03 | 3.7 / 0.8 / 1.0 |
| 0.1 | 1 | -0.5 | +0.2 | -2.0 | +0.45 | 3.7 / 0.9 / 0.9 |
| 0.3 | 1 | -0.5 | -3.3 | -8.0 | +4.4 | 4.0 / 0.9 / 0.9 |
| 0.3 | 10 | -3.9 | +1.1 | -6.8 | +1.5 | |
| 0.3 | 100 | -13.4 | +4.3 | -6.6 | +0.6 | |

- The optimisation converges (final loss stable across seeds); the loss grows with s and with w_res.
- A larger residual weight restores the total resistance but moves the zone-wise bias instead of removing it.

### 2.3 Origin of the bias (`src/heterogeneous/model_error_analysis.py`, s = 0.3, field seed 0)

- **Optimisation ruled out**: nonlinear least squares on h (Gauss-Newton, 5 starting points) gives -16.5 / +6.3 / -6.9 %; every start that reaches the best objective gives the same solution (1e-15). The linear least squares on h² (convex) gives the same biases.
- **Representation error**: with one piezometer exactly at each interface, k_eq is recovered exactly without noise and without bias with noise (+0.2 / -0.1 / +0.4 %, rel. std 6.2 / 1.3 / 1.9 %). The bias comes from fitting interior data with a constant-k model.
- **Identifiability**: sensitivities |∂h/∂k_i| = 1.4 / 35.6 / 3.7 (6-6-6 layout); Cramér-Rao rel. std 3.0 / 0.7 / 1.5 % (matches the homogeneous spread); correlation ρ12 = -0.89. Zone 1 is the least identifiable and absorbs the errors.

### 2.4 Five fields (field seeds 0-4, s = 0.3, same 20 noise seeds for every method)

Bias (%) on k1 · k2 · k3:

| Field | PINN w_res = 1 | PINN w_res = 100 | LS + BC | LS free | Interfaces only |
|---|---|---|---|---|---|
| 0 | -0.5 · -3.3 · -8.0 | -13.4 · +4.3 · -6.6 | -16.8 · +5.8 · -5.7 | -11.1 · +1.5 · +17.2 | +0.2 · -0.1 · +0.4 |
| 1 | -4.9 · -2.2 · +1.0 | -16.2 · +1.1 · +8.6 | -17.7 · +1.6 · +10.7 | -18.0 · +1.9 · +8.8 | +0.1 · -0.1 · +0.5 |
| 2 | +12.6 · -8.5 · -1.5 | +58.1 · -3.5 · -7.3 | +65.5 · -3.8 · -8.0 | +64.7 · -3.6 · -8.8 | +0.2 · -0.1 · +0.4 |
| 3 | -3.0 · -2.7 · -1.9 | -24.3 · +4.6 · +0.3 | -27.0 · +5.4 · +0.6 | -21.6 · +0.8 · +27.4 | +0.3 · -0.1 · +0.4 |
| 4 | +13.3 · -2.9 · -3.1 | +14.0 · -1.4 · -2.9 | +11.1 · -0.7 · -3.3 | +17.9 · -3.7 · +15.6 | +0.1 · -0.1 · +0.4 |
| Mean absolute bias | 6.9 · 3.9 · 3.1 | 25.2 · 3.0 · 5.1 | 27.6 · 3.4 · 5.7 | | 0.2 · 0.1 · 0.4 |

Total resistance error, PINN w_res = 1: +4.4, +2.1, +5.0, +2.6, +1.2 % (always overestimated); w_res = 100: within 0.6 %.

- The physics-constrained PINN (w_res = 100) and LS + BC agree field by field (correlation of the biases 0.99-1.0): the bias is not specific to the neural network.
- The sign and size of the bias depend on the field: averaged over fields it is close to zero, but for one embankment it can be large (k1 from -27 % to +65 %). Spread across fields (LS + BC): 38 / 4 / 7 % at s = 0.3, 10 / 1.5 / 2.4 % at s = 0.1, against a noise-only spread of about 2 / 0.7 / 0.8 %.
- The soft-physics PINN (w_res = 1) is more accurate on k1 in all five fields, but always overestimates the total resistance and underestimates k2: a trade-off, not a better method.
- Interface-only identification stays unbiased in all fields.
- Overconfidence: in most cases the bias is 2 to 11 times the noise-only spread.

### 2.5 One hundred fields (least squares only, `results_multifield_ls_het*_100fields.json`)

Same protocol as 2.4 with field seeds 0-99 (20 noise seeds per field). Bias (%) of LS + BC across fields:

| s = σ_logk | Mean k1 / k2 / k3 | Std across fields k1 / k2 / k3 | 5th-95th percentile, k1 | Fields with \|bias\| > 5 % (k1 / k2 / k3) |
|---|---|---|---|---|
| 0.1 | -0.6 / +0.2 / +0.1 | 7.3 / 1.6 / 2.3 | -10.0 to +12.7 | 51 / 0 / 4 % |
| 0.3 | +1.5 / +0.7 / +1.4 | 26.7 / 4.8 / 7.1 | -27.7 to +52.1 | 87 / 32 / 47 % |

Interface-only identification stays within 0.5 % in all 100 fields at both levels.

- Averaged over fields the bias is close to zero, but for a given embankment it is usually not: at s = 0.3, k1 is
  off by more than 5 % in 87 % of the fields. The field-to-field spread is 3 to 10 times the noise-only spread.
- The five-field estimates of section 2.4 had the right order of magnitude (38 / 4 / 7 % at s = 0.3); 100 fields
  give 27 / 5 / 7 %.
- The PINN has not yet been run on these 100 fields.

## 3. Provisional conclusion

Under intra-zone heterogeneity, the total resistance remains well determined, but its distribution
across zones is biased, in a field-dependent way. The spread over repeated noisy data sets does not include
this model error, so it underestimates the actual error when the model is misspecified. The
physics-constrained PINN and a classical least-squares fit show the same biases, which suggests that
they are associated with model representation error rather than with the neural network. In the 1D Dupuit
model, piezometers exactly at the zone interfaces avoid this bias, because the interface heads depend only on
k_eq there; this is not established for real embankments or 2D flow, where it must be tested. An uncertainty model that only accounts for measurement
noise (including a Bayesian PINN without a discrepancy term) would remain overconfident.

The weight of the physics residual plays two opposite roles. Against measurement noise (homogeneous zones), a
strong weight is best: it removes over-fitting and gives the precision of the least-squares baseline. Against model
error (heterogeneous zones), no weight is right: a strong weight fixes the total resistance but moves the bias onto
the least identifiable zone, a weak weight protects that zone but biases the total resistance. In short, the physics
weight acts as a regulariser against noise but cannot compensate for model error.

## 4. Limitations and next steps

- 1D Dupuit model, synthetic data only; the interface result is exact in 1D and must be tested in 2D.
- Homogeneous zones (inverse crime): experiments are complete and stay in the paper as verification only; report w_res = 100 (no over-fitting, least-squares precision) and mention the over-fitting at w_res = 1.
- Heterogeneous zones (core of the paper): run both w_res = 1 and w_res = 100, since their trade-off is a main result; if computing time is limited, use w_res = 100 as the main setting (physically consistent, matches the least-squares baseline) and w_res = 1 as a sensitivity study on a few fields.
- Five fields for the PINN; more fields and other correlation lengths are needed (cheap for least squares).
- Next: deep ensembles as a first uncertainty baseline; then a Bayesian PINN with a model-discrepancy term;
  2D reference data.

## Reproduce

```bash
# from the repository root
python src/verification/verify_heterogeneous.py
python src/heterogeneous/model_error_analysis.py --sigma-logk 0.3
python src/heterogeneous/multi_field_ls.py --sigma-logk 0.3 --out results/results_multifield_ls_het03.json
# PINN, one field (PyTorch); repeat with --field-seed 1..4 and --w-res 100
python src/core/pinn_inverse_torch_n.py --lengths 3 4 3 --ks 2 0.5 1 --obs-per-zone 6 --sigma-logk 0.3 \
  --field-seed 0 --out results/results_n3_het03.json
```
