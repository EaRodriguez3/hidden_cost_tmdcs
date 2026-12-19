# Plan: synthetic variance test v2 (real-like signal + swappable noise, 20 images per point)

> **Superseded by `PLAN_synthetic_variances_v3.md`** (pure-diffusion signal + trap-limited scenario). This file
> documents v2 (imposed shape, EK 3 → 1) and the real-data measurements, which v3 still uses.

Goal: replace the notebook test (`tests/test_variance_methods_snr.ipynb`) with an interactive Python file whose
signal looks like real stroboSCAT data. The noise is the only thing that changes between tests. Every point (method,
delay, noise level) is the average of 20 independent noisy images.

New files:

| file | what |
|---|---|
| `utils/utils_synthetic_variances.py` | signal model, noise models, dataset generator, methods, BIC, averaging, real-data loader |
| `tests/synthetic_variances.py` | interactive file, `# %%` cells 1-7 (below) |

Outputs go to the same folder as before, `data/synthetic_test/` (ignored by git). Figures are named by their panel in
the chapter figure (`a_` to `e_`) or `extra_`; the CSVs keep the `v2_` prefix.

| panel | file | content |
|---|---|---|
| a | `a_synthetic_image` | synthetic images at 0.0 and 1.0 ns, Gaussian noise, SNR 5.5 |
| b | `b_variance_vs_time` | var1d vs delay, three methods + true, SNR 5.5 |
| c | `c_err_methods` | mean \|σ²_method − σ²_true\| / σ²_true (%) vs SNR, all delays, kept fits; insets: invalid (n) and dropped (%) at SNR 5.5 |
| d | `d_bic_snr` | ΔBIC vs SNR at 1.0 ns |
| e | `e_err_D` | mean \|σ²_method − σ²_true\| / σ²_true (%) vs D = 0.01, 0.1, 1, 10 cm²/s at SNR 5.5, all delays |
| extra | `extra_*` | signed relative error (bias), ΔBIC vs delay, ΔBIC vs D (1.0 ns), failed % |

---

## 0. The real data: `P:\Lab\Enrique\Lab\MultiChannelData\4Joseph\real_data_probe_norm\261130`

MoS2, sample 261120, one scan (`261120_MoS2_strobe_1796039316_`, zarr, self-referenced, probe-normalised), already
merged by the MultiChannel pipeline:

| file | content |
|---|---|
| `analysis_[0]_dataset.npy` | `{t: image}`, 19 delays 0.0-3.5 ns (exactly 0.0 and 1.0), 83 × 83 px, signal negative |
| `analysis_[0]_dataset_var.npy` | `{t: variance map}`, same keys |
| `analysis_[0]_.npy` | MultiChannel analysis (fourier, moments, cumulants, fits, params) |
| `TSM_cmp_261120_[0].npy` | MSD(t), peak / integrated contrast, D = 0.27 ± 0.05 cm²/s (fit 0-1.5 ns) |

Pixel 0.09/1.5 = 60 nm (metadata magnification 1.5). Spot centre ≈ (41.1, 40.7) px. These are read directly
(`np.load(..., allow_pickle=True).item()`); no merging is needed.

Measured on 2026-12-16. The amplitude and shape come from a fit of `A·exp(-(r/α)^β) + b` with var1d fixed to
0.03 µm² + MSD(t) from the file, because a free fit at SNR ≈ 2 trades width against shape and var1d runs away:

| t (ns) | A (×10⁻⁴) | var1d (µm²) | β | peak SNR = \|A\|/σ |
|---|---|---|---|---|
| 0.0 | −4.9 | 0.02-0.03 | 3.9 ± 0.4 | 5.5 |
| 0.2 | −3.7 | 0.034 | 3.1 ± 0.3 | 4.1 |
| 0.4 | −3.7 | 0.039 | 2.7 ± 0.2 | 4.2 |
| 0.6 | −2.5 | 0.056 | 2.4 ± 0.3 | 2.9 |
| 0.8 | −1.9 | 0.085 | 2.0 ± 0.2 | 2.2 |
| 1.0 | −1.6 | 0.088 | 2.2 ± 0.3 | 1.8 |
| 1.4 | −1.1 | 0.18 | 1.8 ± 0.3 | 1.3 |
| 1.8 | −1.0 | 0.15 | 1.9 ± 0.3 | 1.1 |

| quantity | real (261130) | current synthetic | consequence |
|---|---|---|---|
| noise σ | 8.9 × 10⁻⁵ at **every delay**; variance map flat (edge/centre 1.07) | grows ×3 with delay, ×2.5 to the edges | constant, uniform σ |
| noise correlation ρ(0,1), ρ(1,1) | 0.016, 0.022 (white) | ≈ 0.6 (corr_px 0.7) | white noise |
| noise distribution | Gaussian: excess kurtosis 0.0-0.3, pixels > 4σ: 0-0.1 % | Gaussian | Gaussian is the realistic baseline |
| peak contrast | 4.9 × 10⁻⁴ (0 ns) → 1.6 × 10⁻⁴ (1 ns) | 3 × 10⁻³ → 1.8 × 10⁻³ | 6× weaker, decays faster |
| peak SNR | **5.5 at 0 ns, 1.8 at 1 ns** | 2-100 at 0 ns | the real data sit at the bottom of the old sweep |
| var1d | 0.03 → 0.09 µm² at 1 ns (2D = 0.054 µm²/ns) | 0.09 → 0.29 µm² | 3× smaller spot (σ ≈ 3 px), slower growth |
| shape β | **3.9 → 2.2** (flat-topped, platykurtic, tending to Gaussian) | 1.2 → 1.6 (pointed, heavy tails) | opposite sign of the kurtosis |
| crop | 83 px | 100 px | use 83 px |

**The real regime is low SNR.** At 1 ns the real peak SNR is about 2. In the old sweep, that is where Fourier lost
its lead and half its variances were ≤ 0. The new test should show that range in detail.

---

## 1. Signal model (`utils_synthetic_variances.py`) — decided 2026-12-16

The real data set the scale (amplitude, size, pixel, crop, noise). The time evolution is chosen, not copied:

| | choice | why |
|---|---|---|
| amplitude | **constant peak A = −4.9 × 10⁻⁴** at every delay (real value at 0 ns) | the SNR is then set only by the noise and is the same at every delay |
| var1d(t) | var0 + 2Dt with **var0 = (10 px)² = 0.36 µm²** and **D = 1 cm²/s** (0.1 µm²/ns): 0.36 → 0.72 µm² at 1.8 ns | initial σ1D = 10 px (real: ~3 px); D fixed |
| shape | **pointed**: 1D excess kurtosis EK (the `ek1d` of the methods) linear in t from **3 at 0 ns to 1 at 1.8 ns**; β from EK(β) = 1.5 Γ(6/β)Γ(2/β)/Γ(4/β)² − 3, so β = 0.85 → 1.28 | as asked |
| delays | 0, 0.1, ..., 1.0, 1.2, 1.4, 1.6, 1.8 ns (the real grid up to 1.8 ns, 15 delays) | includes 0.0 and 1.0 |
| image | **161 × 161 px** (real: 83 px), 60 nm, centre offset (+0.1, −0.3) px, negative contrast | enlarged: at 83 px the frame cut 7–10 % of the variance at σ1D = 10–14 px; 161 px keeps > 99.8 % |

Note: with D = 1 the spot at 1.8 ns has σ1D = 0.85 µm (14 px) and heavy tails (EK = 1). The moment windows cut
part of the tails. That is part of what the test measures, and is the same for real data of this size.

`load_real()` reads `analysis_[0]_dataset.npy` / `_var.npy` (cell 2 only). `make_signal(t)` gives the noiseless image.

## 2. Noise models (`utils_synthetic_variances.py`)

`make_noise(kind, level, shape, rng)`, applied as **image = signal + noise**:

| kind | parameter `level` | model |
|---|---|---|
| `gaussian` | peak SNR = \|A\|/σ | Gaussian, uniform σ at every pixel and delay, with the **spatial autocorrelation of the real noise** (5 × 5 kernel measured on 261130, stored in the utils file; ρ ≤ 0.022, so nearly white) |

Sweep:
- `gaussian`: **SNR = 30, 20, 14, 10, 7.5, 5.5, 4, 3, 2**. 5.5 is the real value at 0 ns.
- Salt and pepper (1 % of the pixels at ±{2, 5, 10} σ) was tested and removed on 2026-12-18. It changed little and
  is not in the real data.

## 3. 20 images per point; averaging (`utils_synthetic_variances.py`)

`make_dataset(kind, level, n_images=20, seed)` → 20 datasets `{t: image}`. They share the signal and have independent
noise.

For each image, every method gives var1d(t). ΔBIC(t) is computed per image, as now. The reported value per
(kind, level, method, t):
- **variance** = mean of the 20 var1d. Also keep the median and the standard error (std/√20) as the error bar.
- **ΔBIC** = mean of the 20 ΔBIC. Invalid images (var1d ≤ 0, ΔBIC = inf) are left out of the mean.
- **failure fraction** = fraction of the 20 that are invalid (var1d ≤ 0) or have |relative error| > 20 %
  (`REL_TOL`), decided 2026-12-18. The first version used ΔBIC > 10, but ΔBIC grows roughly with SNR² for the same
  relative error, so it rejected a constant bias more often at *high* SNR: it measures whether the data can prove an
  estimate wrong, not how wrong it is.

Alternative reading of "average of the 20 tries": average the 20 images first, then run each method once. That is
only one image with √20 lower noise, so it does not test robustness. **Proposed: per-image estimates, then average.**

Code changes compared with the notebook:
- `make_synthetic` → `make_signal` + `make_noise` + `make_dataset`; drop the noise growth with delay and to the edges.
- `run_methods`, `azimuthal_variance`, `ImageLikelihood`, `bic_table`: move from the notebook into the utils file,
  unchanged.
- The per-image Monte Carlo errors become unnecessary, because the spread over 20 images is the error. The azimuthal
  method skips them. `get_fourier_cumulants` also uses its `n_mc` draws for the weights of the fit, so it keeps
  `n_mc = 50`.
- The noise map for the methods and the likelihood: estimate σ (and ρ via `noise_autocorr`) from the border of each
  image, as for real data. Do not pass the true σ, otherwise the methods get information the real pipeline does not
  have.
- Run time: 9 levels × 20 images = 180 datasets of 15 delays (+ 80 for the D sweep). Keep joblib.
- Save one long CSV, `v2_runs.csv` (kind, level, snr, image, t, method, var1d, dBIC, valid), and a summary CSV.
  Cells 3-6 only read these, so the plots can be remade without rerunning.

## 4. `tests/synthetic_variances.py`, cell by cell

Each plot is saved in `data/synthetic_test/` as pdf + png, as a standalone panel in the style of the
old chapter figure: same colours (Fourier green, azimuthal red, 2D blue, true dashed black), markers and
fonts.

1. **Imports, settings**: paths, `NOISE = {kind: levels}`, `N_IMAGES = 20`, `SNR_FIXED = 5.5`, `T_FIXED = 1.0`, styles.
   Run the sweep (or load `v2_runs.csv` if it exists, with a `RERUN` flag).
2. **Real vs synthetic**: a 2 × 2 grid, real (0.0 and 1.0 ns) | synthetic (same delays, Gaussian noise at the real
   σ, SNR 5.5). One grey scale for the four images, scale bar. On screen only. Saved as a panel: **only the synthetic pair**.
   Real dataset: 261130 (`analysis_[0]_dataset.npy`, keys 0.0 and 1.0).
3. **Methods vs delay**: var1d (mean ± s.e. over 20) vs t, three methods + true, at `SNR_FIXED`.
4. **Methods vs SNR**: relative error of var1d vs SNR, pooled over delays.
   Per image, the mean relative error over its valid delays; marker = mean over the 20 images, bar = s.e.
   Panel c (`c_err_methods`): the same with the absolute error |σ²_true − σ²_method| in µm², log axis, negative
   variances included. The relative error is kept as `extra_rel_error_vs_level_*`.
5. **ΔBIC**: (d) ΔBIC vs SNR at `T_FIXED`; (extra) ΔBIC vs delay at `SNR_FIXED`. Mean over the valid images, with the
   grey band for > 10.
6. **ΔBIC vs D** (panel e): a separate sweep, `D_VALUES = [0.01, 0.1, 1, 10]` cm²/s, Gaussian noise at SNR 5.5, 20
   images each (`v2_runs_D.csv`, `RERUN_D` flag). The frame grows with D (`frame_size`) so it keeps the same > 99.8 %
   of the variance: 161 px up to D = 1, 379 px at D = 10.
7. **Failed delays %** (extra): var1d ≤ 0 or |relative error| > 20 % vs SNR, per method.

## 5. What happens to the current files

- `utils/synthetic_data.py`: only the old notebook uses it. Keep it for the notebook, or delete both once v2 is in
  the chapter.
- `tests/figure_variance_methods.py` and its output folder `data/synthetic_test/figure/`: deleted (2026-12-18),
  replaced by the panels of cells 2-7.
- `tests/test_variance_methods_snr.ipynb` and its `data/synthetic_test/variance_methods_snr*` outputs: left as they
  are.

## 6. Decisions (2026-12-16)

1. Cell 5: ΔBIC vs delay at fixed SNR + ΔBIC vs SNR at fixed delay.
2. Salt and pepper: removed (2026-12-18); Gaussian noise only.
3. Fixed SNR for cells 3/5: 5.5 (real, 0 ns). Fixed delay for cells 5b: 1.0 ns.
4. Delay grid: the real delays up to 1.8 ns.
5. Per-image estimates, then the average over the 20 images.
6. Failure = var1d ≤ 0 or |relative error| > 20 % (2026-12-18), not ΔBIC > 10.
7. Chapter panels a-e as in the table at the top; everything else `extra_` (2026-12-18).
8. Every plot uses only the **kept** estimates (2026-12-18): valid (σ² > 0) and within 5 MADs (plain, unscaled MAD,
   about 3.4σ for Gaussian scatter) of the median of the 20 images at the same SNR (or D), delay and method
   (`add_columns`, `N_MAD`). Panel c shows two bar insets at SNR 5.5: number of invalid fits and % of the valid fits
   dropped, out of 300 per method. Failed % counts invalid and dropped fits as failures.
9. Everything is referred to the true variance (2026-12-18). ΔBIC = BIC(method's σ² fixed) − BIC(true σ² fixed),
   with β, A and b fitted in both, so ΔBIC = Δχ²; > 10 = very strong evidence against the method's value. It can be
   slightly negative when the noise favours a variance near the true one. The free fit (σ² fitted too), first the
   reference of ΔBIC and briefly a fourth method, was removed.
10. Panel c is the mean |relative error| in % (counts bias and scatter, every delay weighted equally); panel e is the
    same against D (2026-12-18). ΔBIC vs D moved to `extra_dbic_vs_D`. The ΔBIC plots have no shaded band at 10.
