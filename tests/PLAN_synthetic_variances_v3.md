# Plan: synthetic variance test v3 (pure diffusion + trap-limited transport)

Replaces the v2 signal (`PLAN_synthetic_variances.md`), where the shape was imposed: EK went linearly 3 → 1, which
needs a 4th cumulant that grows ~30 % and is not produced by diffusion. v3 keeps everything else from v2: noise
model, 20 images per point, outlier rule, truth-referenced ΔBIC, styles and panel layout.

## 1. What changes

| # | Change | Where |
|---|---|---|
| 1 | The three methods stay (Fourier k⁴, azimuthal, 2D moments). The Sheehan & Tisdale ratio fit is **not** added: it is cited, and the thesis text gives the comparison from the earlier test (Section 6). | text |
| 2 | Main scenario = **pure diffusion** (case B). Panels a–e and the extras are the same plots, made with this signal. | `utils_synthetic_variances.py`, all cells |
| 3 | Fourier bias and the **k⁶** option: `get_fourier_cumulants(..., fit_k6=False)`. The main sweep also stores a `Fourier k6` estimate (not in panels a–e) → one extra plot + one thesis paragraph. | `strobe_eval_v3.py`, new cell |
| 4 | **Trap-limited** scenario: Gaussian and diffusive until 1.0 ns, then slower growth and EK → negative. Methods on it + normalised spatial modes at no noise / SNR 30 / SNR 5.5, to show they need high SNR. | new cells |
| 5 | One plot: Fourier σ² vs true σ² (SNR 5.5, pure diffusion) → `f_sigma_fit_vs_true`. | new cell |

## 2. Signals

Both scenarios keep: constant peak A = −4.9 × 10⁻⁴ (fixed SNR per run), 161 px frame (larger for D > 1),
60 nm pixel, sub-pixel centre offset, the real noise model, 15 delays from 0 to 1.8 ns.

**Pure diffusion (`scenario='diffusion'`, main).** I(r, t) = I(r, 0) ⊛ G(2Dt), computed by FFT, each frame rescaled
to peak A.

- I(r, 0): the same pointed 0 ns spot as v2 (generalised Gaussian, β = 0.85, EK = 3, σ₀² = 0.36 µm²).
- Exact truth: σ²(t) = σ₀² + 2Dt (variances add). κ₄ is constant, so EK(t) = 3·[σ₀²/σ²(t)]². At D = 1 this is
  3 → 0.75 at 1.8 ns.
- Used for panels a–e, the D sweep (frame grows with D) and the Fourier D × SNR map.

**Trap-limited (`scenario='trap'`, D = 1 only).** Phenomenological, generalised Gaussian with imposed (σ², EK):

- t ≤ T_TRAP = 1.0 ns: Gaussian (EK = 0), σ² = σ₀² + 2Dt with σ₀² = 0.36 µm² (pure diffusion of a Gaussian).
- t > 1.0 ns: trapping slows the spread, σ² grows with D_trap = 0.25 D, and the profile flattens:
  EK = −0.6·(t − 1)/0.8 (→ −0.6 at 1.8 ns, β ≈ 3.6, close to the flatness of the real 0 ns spot).
- All three parameters (T_TRAP, D_trap/D, EK_end) are constants in the utils file and easy to change.

## 3. Runs (all saved in `data/synthetic_test/`, `v3_*.csv`)

| Run | Scenario | Grid | BIC | Notes |
|---|---|---|---|---|
| main | diffusion | SNR 30 … 2 × 20 images | yes | also `Fourier k6` |
| D sweep | diffusion | D = 0.01, 0.1, 1, 10 at SNR 5.5 × 20 | yes | panel e |
| Fourier map | diffusion | D × SNR × 20 | no | `extra_fourier_D_map` |
| trap | trap | SNR 30 … 2 × 20 images | no | trap extras |

Seeds: main 10000 + …, D 50000 + …, map 70000 + … (as v2), trap 200000 + 100·li + i.

## 4. Figures

| File | Content |
|---|---|
| a_synthetic_image | synthetic images 0 and 1 ns (pure diffusion, SNR 5.5) |
| b_variance_vs_time | three methods + true σ²(t), SNR 5.5 |
| c_err_methods | mean \|rel. error\| (%) vs SNR, invalid/dropped insets |
| d_bic_snr | ΔBIC vs true σ², 1.0 ns |
| e_err_D | mean \|rel. error\| (%) vs D |
| **f_sigma_fit_vs_true** | Fourier σ² (mean ± s.d.) vs true σ², SNR 5.5, y = x line |
| fig_variance_methods | composite a–e (unchanged layout) |
| extra_* (v2) | same plots, new signal |
| **extra_fourier_k6** | Fourier k⁴ vs k⁶: signed relative error (mean ± s.d. over images, all delays) vs SNR |
| **extra_trap_variance_vs_time** | trap scenario, three methods + true σ²(t), SNR 5.5 |
| **extra_trap_err_methods** | trap scenario, mean \|rel. error\| vs SNR |
| **extra_trap_spatial_modes** | ln N(k, t) vs t for 4 k values; no noise / SNR 30 / SNR 5.5 (mean ± s.d.) |

N(k, t) = [Ĩ(k,t)/Ĩ(0,t)] / [Ĩ(k,0)/Ĩ(0,0)] (Sheehan & Tisdale, Eq. 16), Ĩ from the same Hankel sum as the Fourier
method. Pure diffusion: ln N = −k²(σ²(t) − σ₀²)/2, straight lines in t; drawn dashed as the reference.

## 5. Implementation steps

1. `strobe_eval_v3.get_fourier_cumulants`: add `fit_k6=False` (adds a k⁶ column to the fit; default unchanged).
2. `utils_synthetic_variances.py`: scenarios (`truth`, `make_signal`, `make_dataset` take `scenario`), cached FFT
   diffusion frames, trap constants, `run_methods(..., k6=)`, `one_run(..., scenario, bic)`, `run_trap_sweep`,
   `spatial_modes`, `scenario` column in the runs.
3. `tests/synthetic_variances.py`: v3 CSVs, run flags, new cells 10–12 (k⁶, f, trap), the Fourier-fit cell kept.
4. Run everything, check every figure, report numbers.

## 6. Thesis text (written after the runs, with their numbers)

1. Comparison with Sheehan & Tisdale: same Hankel transform; their ratio fit assumes a Gaussian propagator and is
   exact for pure diffusion (earlier test: D = 1.00–1.02 vs 1.14–1.17 for our k⁴ fit) but 25 % low when the shape
   change is not a Gaussian blur; ours makes no transport assumption.
2. Fourier bias and k⁶: origin (truncated cumulant series, heavy tails), size, and the k⁶ trade-off.
3. Trap-limited transport: what EK and the spatial modes show, and that the modes need SNR that transient
   scattering microscopy rarely reaches.
