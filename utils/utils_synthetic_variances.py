'''
Synthetic test v3 of the three variance estimators (plan: tests/PLAN_synthetic_variances_v3.md).

image = signal + noise, constant peak A (the SNR is fixed for a run). Scale (A, pixel, crop, centre, noise) from the
real MoS2 data 261130.
  signal, scenario 'diffusion' (main): the pointed 0 ns spot (generalised Gaussian A exp(-(r/alpha)^beta), beta 0.85,
          EK 3, var0 0.36 um^2) convolved with a Gaussian of variance 2Dt (true diffusion): var1d = var0 + 2Dt exactly,
          kappa4 constant, EK = 3 (var0/var1d)^2.
  signal, scenario 'trap': saturable (shallow) traps, the model of Rodriguez et al. JPCL 2026 (17, 2479): free
          excitons n (D_FREE, lifetime TAU_MOBILE) start from the same pointed spot (EK 3) and are captured at rate
          LAMBDA_TRAP into traps of finite density C_TRAP (relative to the 0 ns peak of n); trapped excitons m move
          with D_TRAPPED and decay with TAU_TRAPPED:
              dn/dt = D_FREE lap n - n/TAU_MOBILE - LAMBDA_TRAP n (1 - m/C_TRAP)
              dm/dt = D_TRAPPED lap m - m/TAU_TRAPPED + LAMBDA_TRAP n (1 - m/C_TRAP)
          The traps fill at the centre first, so the trapped profile is flat-topped: EK 3 -> ~0 at 1 ns -> -0.5 at
          1.8 ns, sublinear variance. Signal n + m (FFT split-step, TRAP_DT), peak A at 0 ns; it decays, so the SNR
          (defined on the peak at TRAP_T_SNR = 0.5 ns) falls with delay; truth = moments of the noise-free frame.
  noise:  'gaussian'    uniform sigma, spatial autocorrelation of the real noise; level = peak SNR |A|/sigma

Every (kind, level) has N_IMAGES independent noise realisations. The methods and the BIC are run on every image
with the noise estimated from the image itself (border std, noise_autocorr), as for real data.
'''
import os
import warnings

import numpy as np
import pandas as pd
from scipy.special import gamma as G
from scipy.optimize import brentq, minimize_scalar, minimize

from utils.strobe_eval_v3 import (get_moments, get_fourier_cumulants, radial_profile, noise_autocorr,
                                  _border_mask)

# ---------------------------------------------------------------- real data (261130) and signal constants

REAL_DIR = r'P:\Lab\Enrique\Lab\MultiChannelData\4Joseph\real_data_probe_norm\261130'

PX_UM = 0.06                     # 0.09 um / magnification 1.5
SIZE = 161                       # px; real crop is 83 px, enlarged so the frame keeps >99.8 % of the variance at sigma 10-14 px
CENTER_OFFSET = (0.1, -0.3)      # px from the image centre (real spot at (41.1, 40.7))
A_PEAK = -4.9e-4                 # peak contrast, real value at 0 ns, constant at every delay
VAR0 = (10*0.06)**2              # um^2: sigma_1D = 10 px = 0.6 um at 0 ns (real: ~0.03 um^2, 3 px)
D_CM2S = 1.0                     # cm^2/s -> var1d = VAR0 + 2 D t, D = 0.1 um^2/ns
BETA0 = 0.85                     # 'diffusion': shape of the 0 ns spot (1D excess kurtosis 3)
D_FREE = 3.0                     # cm^2/s, 'trap': free excitons ...
TAU_MOBILE = 1.5                 # ns, ... their lifetime ...
LAMBDA_TRAP = 10.0               # 1/ns, ... trapping rate into empty traps ...
C_TRAP = 0.01                    # ... trap density, relative to the 0 ns peak density of free excitons ...
TAU_TRAPPED = 10.0               # ns, ... lifetime of the trapped excitons ...
D_TRAPPED = 0.01                 # cm^2/s, ... which still move a little
TRAP_DT = 0.005                  # ns, split-step
TRAP_T_SNR = 0.5                 # ns, 'trap': the SNR is defined on the peak at this delay (the 0 ns cusp decays fast)
SCENARIOS = ('diffusion', 'trap')
TIMES = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8])   # ns, real grid
SIGMA_REAL = 8.9e-5              # noise std of the real data (same at every delay and pixel)
# normalised noise autocorrelation of the real data, rho(dy, dx), |dy|, |dx| <= 2 (noise_autocorr, all delays)
NOISE_KERNEL_REAL = np.array([[ 0.016,  0.012, 0.010,  0.019,  0.006],
                              [ 0.007,  0.022, 0.003,  0.004,  0.022],
                              [-0.012,  0.016, 1.000,  0.016, -0.012],
                              [ 0.022,  0.004, 0.003,  0.022,  0.007],
                              [ 0.006,  0.019, 0.010,  0.012,  0.016]])

SNR_FIXED = 5.5                  # real peak SNR at 0 ns
TRAP_SNR = 10                    # peak SNR at TRAP_T_SNR of the trap test (panel e, spatial modes)

METHODS = ['Fourier', 'azimuthal', '2D moments']
LABEL = {'Fourier': 'Fourier', 'azimuthal': 'Azimuthal', '2D moments': '2D moments'}
SHORT = {'Fourier': 'F', 'azimuthal': 'A', '2D moments': '2D'}
STYLE = {'Fourier': dict(color = 'tab:green', marker = 'o'),
         'azimuthal': dict(color = 'tab:red', marker = '^'),
         '2D moments': dict(color = 'tab:blue', marker = 's')}


# ---------------------------------------------------------------- signal

def ek_of_beta(beta):
    '''1D (marginal) excess kurtosis of the isotropic 2D generalised Gaussian exp(-(r/alpha)^beta).'''
    return 1.5*G(6/beta)*G(2/beta)/G(4/beta)**2 - 3


def beta_of_ek(ek):
    return brentq(lambda b: ek_of_beta(b) - ek, 0.2, 2.0) if ek > 0 else \
        (2.0 if ek == 0 else brentq(lambda b: ek_of_beta(b) - ek, 2.0, 50.0))


def alpha_from_var1d(var1d, beta):
    return np.sqrt(2*var1d*G(2/beta)/G(4/beta))


def gen_gauss(r_um, var1d, beta):
    '''Peak-normalised 2D generalised Gaussian with marginal variance var1d.'''
    return np.exp(-(r_um/alpha_from_var1d(var1d, beta))**beta)


def truth(t, d_cm2s = D_CM2S, scenario = 'diffusion'):
    '''(var1d, ek1d, beta) of the signal at delay t (ns) for diffusivity d_cm2s. 'diffusion': exact moments of the
    convolved spot (beta = the generalised Gaussian with the same EK, for reference only: the profile is not one).
    'trap': moments of the noise-free simulated frame (linear interpolation between steps of TRAP_DT).'''
    t = np.asarray(t, float)
    d_um = d_cm2s/10
    if scenario == 'diffusion':
        var1d = VAR0 + 2*d_um*t
        ek = ek_of_beta(BETA0)*(VAR0/var1d)**2
    elif scenario == 'trap':
        tt, var_t, ek_t = trap_simulation()[1:]
        var1d, ek = np.interp(t, tt, var_t), np.interp(t, tt, ek_t)
    else:
        raise ValueError(scenario)
    beta = np.vectorize(beta_of_ek)(ek)
    return var1d, ek, beta


def frame_size(d_cm2s = D_CM2S):
    '''Odd frame size (px) that keeps the same fraction of the variance as SIZE does for D_CM2S (>99.8 %):
    SIZE for D <= D_CM2S, larger for faster diffusion.'''
    s_max = np.sqrt(truth(TIMES[-1], d_cm2s)[0])/PX_UM
    s_ref = np.sqrt(truth(TIMES[-1])[0])/PX_UM
    n = int(np.ceil(SIZE*s_max/s_ref))
    return max(SIZE, n + (n % 2 == 0))


def r_grid(center = None, size = SIZE):
    yy, xx = np.indices((size, size))
    cy, cx = center if center is not None else ((size - 1)/2 + CENTER_OFFSET[0], (size - 1)/2 + CENTER_OFFSET[1])
    return np.hypot(yy - cy, xx - cx)*PX_UM


_TRAP_CACHE = {}


def trap_simulation(size = SIZE):
    """Saturable-trap scenario (module docstring), split-step on the frame: diffusion of n and m in Fourier space,
    then trapping and decay. Returns ({t: frame}, times, var1d, ek1d): frames at TIMES rescaled so that the 0 ns peak
    is A, and the 1D (marginal) moments of n + m about the true centre at every step."""
    if size not in _TRAP_CACHE:
        r = r_grid(size = size)
        n = gen_gauss(r, VAR0, BETA0)
        m = np.zeros_like(n)
        k = 2*np.pi*np.fft.fftfreq(size, d = PX_UM)
        K2 = k[:, None]**2 + k[None, :]**2
        pn, pm = np.exp(-K2*D_FREE/10*TRAP_DT), np.exp(-K2*D_TRAPPED/10*TRAP_DT)
        n_steps = int(round(TIMES[-1]/TRAP_DT))
        frames, tt, var_t, ek_t = {}, [], [], []
        for i in range(n_steps + 1):
            t = i*TRAP_DT
            p = n + m
            m2, m4 = (p*r**2).sum()/p.sum(), (p*r**4).sum()/p.sum()
            tt.append(t); var_t.append(m2/2); ek_t.append(1.5*m4/m2**2 - 3)
            j = np.flatnonzero(np.isclose(TIMES, t, atol = TRAP_DT/2))
            if j.size:
                frames[float(TIMES[j[0]])] = p.copy()
            n = np.real(np.fft.ifft2(np.fft.fft2(n)*pn))
            m = np.real(np.fft.ifft2(np.fft.fft2(m)*pm))
            cap = LAMBDA_TRAP*n*np.clip(1 - m/C_TRAP, 0, None)*TRAP_DT
            n, m = (n - cap)*np.exp(-TRAP_DT/TAU_MOBILE), (m + cap)*np.exp(-TRAP_DT/TAU_TRAPPED)
        peak0 = frames[float(TIMES[0])].max()
        frames = {t: A_PEAK*f/peak0 for t, f in frames.items()}
        _TRAP_CACHE[size] = (frames, np.array(tt), np.array(var_t), np.array(ek_t))
    return _TRAP_CACHE[size]


def trap_modes_true(k_values):
    """Normalised spatial modes N(k, t) of the noise-free trap frames at TIMES (about the true centre).
    Returns (n_t, n_k)."""
    c = ((SIZE - 1)/2 + CENTER_OFFSET[0], (SIZE - 1)/2 + CENTER_OFFSET[1])
    return spatial_modes(trap_simulation()[0], c, k_values)


_DIFFUSION_CACHE = {}


def diffusion_frames(d_cm2s = D_CM2S, size = SIZE):
    '''{t: frame} of the 'diffusion' scenario: the 0 ns spot convolved (FFT, circular; the frame is large enough
    that the wrap-around is < 1e-5 of the peak) with a Gaussian of per-axis variance 2Dt, rescaled to peak A.'''
    key = (float(d_cm2s), int(size))
    if key not in _DIFFUSION_CACHE:
        img0 = gen_gauss(r_grid(size = size), VAR0, BETA0)
        k = 2*np.pi*np.fft.fftfreq(size, d = PX_UM)
        K2 = k[:, None]**2 + k[None, :]**2
        F0 = np.fft.fft2(img0)
        frames = {}
        for t in TIMES:
            f = np.real(np.fft.ifft2(F0*np.exp(-K2*(d_cm2s/10)*t)))      # exp(-k^2 var_added / 2), var_added = 2Dt
            frames[float(t)] = A_PEAK*f/f.max()
        _DIFFUSION_CACHE[key] = frames
    return _DIFFUSION_CACHE[key]


def make_signal(t, d_cm2s = D_CM2S, size = SIZE, scenario = 'diffusion'):
    if scenario == 'diffusion':
        return diffusion_frames(d_cm2s, size)[float(t)].copy()
    if scenario == 'trap':                                 # its own D_FREE (d_cm2s unused)
        return trap_simulation(size)[0][float(t)].copy()
    raise ValueError(scenario)


# ---------------------------------------------------------------- noise

def filter_from_kernel(kernel, shape, floor = 0.05):
    '''Fourier amplitude H(k) of the noise with normalised autocorrelation `kernel`, mean |H|^2 = 1.
    Circular synthesis -> exact whitening with 1/H. Power below floor x mean is raised to it (a kernel
    estimated from data can give slightly negative power).'''
    H_, W_ = shape
    L = kernel.shape[0]//2
    acf = np.zeros(shape)
    for dy in range(-L, L + 1):
        for dx in range(-L, L + 1):
            acf[dy % H_, dx % W_] = kernel[dy + L, dx + L]
    psd = np.real(np.fft.fft2(acf))
    psd = np.maximum(psd, floor*psd.mean())
    psd /= psd.mean()
    return np.sqrt(psd)


H_REAL = filter_from_kernel(NOISE_KERNEL_REAL, (SIZE, SIZE))


def gaussian_noise(sigma, rng, H = H_REAL):
    return sigma*np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal(H.shape))*H))


def sigma_of_snr(snr):
    return abs(A_PEAK)/snr


def make_dataset(kind, level, seed, d_cm2s = D_CM2S, scenario = 'diffusion'):
    '''One noisy dataset {t: image} + the true noise std. kind 'gaussian' (the only one): level = peak SNR.
    The frame is frame_size(d_cm2s) px (SIZE for the default D).'''
    rng = np.random.default_rng(seed)
    if kind != 'gaussian':
        raise ValueError(kind)
    size = frame_size(d_cm2s)
    if scenario == 'trap':                                 # SNR on the peak at TRAP_T_SNR
        sigma = np.abs(make_signal(TRAP_T_SNR, d_cm2s, size, scenario)).max()/level
    else:
        sigma = sigma_of_snr(level)
    H = H_REAL if size == SIZE else filter_from_kernel(NOISE_KERNEL_REAL, (size, size))
    merged = {}
    for t in TIMES:
        img = make_signal(t, d_cm2s, size, scenario) + gaussian_noise(sigma, rng, H)
        merged[float(t)] = img
    return merged, sigma


def estimate_noise(merged):
    '''As for real data: uniform variance from the border std of every image (reestimate_white_var),
    spatial autocorrelation from the borders of all delays.'''
    var_maps = {}
    for k, img in merged.items():
        b = _border_mask(img.shape)
        var_maps[k] = np.full(img.shape, img[b].var())
    return var_maps, noise_autocorr(list(merged.values()))


# ---------------------------------------------------------------- methods (from the v1 notebook)

def azimuthal_variance(merged, px_um, center, sign, r_window_px, r_bg_px):
    '''Legacy azimuthal variance: sum x^2 P / sum P of the mirrored azimuthal profile (no MC errors: the spread
    over the N_IMAGES realisations is the error).'''
    keys = sorted(merged)
    H, W = merged[keys[0]].shape
    yy, xx = np.indices((H, W))
    bg = np.hypot(yy - center[0], xx - center[1]) >= r_bg_px
    v = []
    for k in keys:
        I = sign*(merged[k] - merged[k][bg].mean())
        r, p, _ = radial_profile(I, center, r_max_px = r_window_px)
        x = np.concatenate([-r[::-1], r])*px_um
        P = np.concatenate([p[::-1], p])
        v.append(np.sum(x**2*P)/P.sum())
    return np.array(v)


def run_methods(merged, var_maps, kernel, n_mc_fourier = 50, k6 = False):
    '''Variance of the three methods (+ 'Fourier k6' with k6 = True: the Fourier fit with a k^6 term).'''
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mom = get_moments(merged, var_maps, PX_UM, noise_kernel = kernel, plot = False)
        center = mom['center_px']
        H, W = merged[sorted(merged)[0]].shape
        h = min(center[0], center[1], H - 1 - center[0], W - 1 - center[1])
        az = azimuthal_variance(merged, PX_UM, center, mom['sign'], 0.75*h, 0.85*h)
        cum = get_fourier_cumulants(merged, var_maps, PX_UM, center = center, noise_kernel = kernel,
                                    n_mc = n_mc_fourier, plot = False)
        est = {'2D moments': mom['var1d'], 'azimuthal': az, 'Fourier': cum['var1d']}
        if k6:
            est['Fourier k6'] = get_fourier_cumulants(merged, var_maps, PX_UM, center = center, noise_kernel = kernel,
                                                      n_mc = n_mc_fourier, fit_k6 = True, plot = False)['var1d']
    return est, center


def spatial_modes(merged, center, k_values, sign = -1, r_window_frac = 0.95, r_bg_frac = 0.85):
    '''Normalised spatial modes of Sheehan & Tisdale (Eq. 16): N(k, t) = [I(k,t)/I(0,t)] / [I(k,t0)/I(0,t0)], with
    I(k) the same Hankel sum as the Fourier method (baseline-corrected, about `center`). Returns (n_t, n_k).'''
    from scipy.special import j0
    keys = sorted(merged)
    H, W = merged[keys[0]].shape
    cy, cx = center
    h = min(cy, cx, H - 1 - cy, W - 1 - cx)
    yy, xx = np.indices((H, W))
    r_px = np.hypot(yy - cy, xx - cx).ravel()
    win, bg = r_px <= r_window_frac*h, r_px >= r_bg_frac*h
    J = j0(np.outer(np.r_[0.0, k_values], r_px[win]*PX_UM))
    F = np.array([J @ ((sign*merged[k].ravel())[win] - (sign*merged[k].ravel())[bg].mean()) for k in keys])
    R = F[:, 1:]/F[:, :1]
    return R/R[:1]


# ---------------------------------------------------------------- BIC (from the v1 notebook)

class ImageLikelihood:
    '''Gaussian likelihood of one image for noise = sd(p) * (H-filtered white noise).'''

    def __init__(self, img, sd, H, r_um):
        self.H, self.sd, self.r = H, sd, r_um
        self.y = self.whiten(img)
        self.ones = self.whiten(np.ones_like(img))
        self.n = img.size
        self.logdet = 2*np.sum(np.log(sd)) + np.sum(np.log(H**2))

    def whiten(self, a):
        return np.real(np.fft.ifft2(np.fft.fft2(a/self.sd)/self.H)).ravel()

    def chi2(self, var1d, beta):
        if not (np.isfinite(var1d) and var1d > 0 and np.isfinite(beta) and 0.3 <= beta <= 6):
            return np.inf
        X = np.vstack([self.whiten(gen_gauss(self.r, var1d, beta)), self.ones]).T
        if not np.all(np.isfinite(X)):
            return np.inf
        c, *_ = np.linalg.lstsq(X, self.y, rcond = None)
        return float(np.sum((self.y - X @ c)**2))

    def best_beta(self, var1d, bounds = (0.5, 4.0)):
        if not (np.isfinite(var1d) and var1d > 0):
            return np.inf, np.nan
        r = minimize_scalar(lambda b: self.chi2(var1d, b), bounds = bounds, method = 'bounded')
        return r.fun, r.x

    def bic(self, chi2, k):
        return chi2 + self.logdet + self.n*np.log(2*np.pi) + k*np.log(self.n)


def bic_table(merged, var_maps, H, estimates, var1d_true, center_px):
    '''Per delay: BIC of model(p) = A g(r_p; var1d, beta) + b with var1d fixed (beta, A, b fitted), for each method's
    variance and for the true variance. Same k for all, so dBIC = BIC(method) - BIC(true) = d chi2: how much worse
    the method's variance explains the image than the true one (> 10: very strong evidence against). It can be
    slightly negative when the noise favours a variance near the true one.
    Returns {method: {'bic', 'dbic'}} incl. 'truth' (dbic = 0).'''
    keys = sorted(merged)
    r_um = r_grid(center_px, merged[keys[0]].shape[0])
    out = {m: {'bic': [], 'dbic': []} for m in list(estimates) + ['truth']}
    for i, k in enumerate(keys):
        L = ImageLikelihood(merged[k], np.sqrt(var_maps[k]), H, r_um)
        bic_true = L.bic(L.best_beta(var1d_true[i])[0], 3)
        for m, v in list(estimates.items()) + [('truth', var1d_true)]:
            bic = L.bic(L.best_beta(v[i])[0], 3)
            out[m]['bic'].append(bic)
            out[m]['dbic'].append(bic - bic_true)
    return {m: {q: np.array(a) for q, a in d.items()} for m, d in out.items()}


# ---------------------------------------------------------------- sweep

def one_run(kind, level, image, seed, d_cm2s = D_CM2S, scenario = 'diffusion', bic = True, k6 = False):
    '''One noise realisation: variance of every method at every delay + dBIC per delay (long-format rows).
    bic = False: no BIC (NaN). k6 = True: also the 'Fourier k6' estimate (its dBIC is not computed).'''
    merged, sigma = make_dataset(kind, level, seed, d_cm2s, scenario)
    var_maps, kernel = estimate_noise(merged)
    est, center = run_methods(merged, var_maps, kernel, k6 = k6)
    v_true, ek_true, _ = truth(TIMES, d_cm2s, scenario)
    bics = {}
    if bic:
        H = filter_from_kernel(kernel, merged[TIMES[0]].shape)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            bics = bic_table(merged, var_maps, H, {m: est[m] for m in METHODS}, v_true, center)
    nan = {'bic': np.full(len(TIMES), np.nan), 'dbic': np.full(len(TIMES), np.nan)}
    rows = []
    for i, t in enumerate(TIMES):
        for m in METHODS + (['Fourier k6'] if k6 else []) + ['truth']:
            b = bics.get(m, nan)
            v = est[m][i] if m in est else v_true[i]
            rows.append({'scenario': scenario, 'kind': kind, 'level': level, 'snr': level, 'D': d_cm2s, 'image': image,
                         'seed': seed, 'time': t, 'method': m, 'var1d_true': v_true[i], 'ek1d_true': ek_true[i],
                         'var1d': v, 'dBIC': b['dbic'][i], 'BIC': b['bic'][i]})
    return rows


REL_TOL = 0.2                    # accuracy-based failure: |relative error| > REL_TOL (or variance <= 0, or dropped)
N_MAD = 5                        # outlier rule: drop a valid estimate further than N_MAD x MAD from the median


def add_columns(runs):
    '''valid (variance > 0); dropped (valid, but further than N_MAD x MAD from the median of the valid estimates of
    the same (kind, level, D, time, method), i.e. over the N_IMAGES images; plain, unscaled MAD); kept = valid and not
    dropped, the only estimates the plots use; rel_err; abs_err = |var1d_true - var1d| (um^2);
    fail = not kept or |rel_err| > REL_TOL.'''
    runs = runs.copy()
    runs['valid'] = np.isfinite(runs['var1d']) & (runs['var1d'] > 0)
    keys = [c for c in ('scenario', 'kind', 'level', 'D', 'time', 'method') if c in runs]
    v = runs['var1d'].where(runs['valid'])
    med = v.groupby([runs[c] for c in keys]).transform('median')
    mad = (v - med).abs().groupby([runs[c] for c in keys]).transform('median')
    out = (v - med).abs() > N_MAD*mad
    runs['dropped'] = runs['valid'] & out & (runs['method'] != 'truth')
    runs['kept'] = runs['valid'] & ~runs['dropped']
    runs['rel_err'] = (runs['var1d'] - runs['var1d_true'])/runs['var1d_true']
    runs['abs_err'] = np.abs(runs['var1d_true'] - runs['var1d'])
    runs['fail'] = ~runs['kept'] | ~(np.abs(runs['rel_err']) <= REL_TOL)
    return runs


def _run_jobs(jobs, n_jobs):
    out = None
    if n_jobs > 1:
        try:
            from joblib import Parallel, delayed
            out = Parallel(n_jobs = n_jobs)(delayed(one_run)(*j) for j in jobs)
        except ImportError:
            out = None
    if out is None:
        out = [one_run(*j) for j in jobs]
    return add_columns(pd.DataFrame([r for rows in out for r in rows]))


def run_sweep(noise, n_images, n_jobs = 1, k6 = True):
    '''Pure diffusion. noise = {kind: [levels]}; returns the long DataFrame of every (kind, level, image, delay,
    method), with BIC, and the 'Fourier k6' estimate when k6.'''
    jobs = []
    for ki, (kind, levels) in enumerate(noise.items()):
        for li, level in enumerate(levels):
            for i in range(n_images):
                jobs.append((kind, level, i, 10000*(ki + 1) + 100*li + i, D_CM2S, 'diffusion', True, k6))
    return _run_jobs(jobs, n_jobs)


def run_trap_sweep(levels, n_images, n_jobs = 1):
    '''Trap-limited scenario, Gaussian noise at every peak SNR in levels, no BIC (seeds 200000 + 100 li + image).'''
    jobs = [('gaussian', level, i, 200000 + 100*li + i, D_CM2S, 'trap', False, False)
            for li, level in enumerate(levels) for i in range(n_images)]
    return _run_jobs(jobs, n_jobs)


def run_d_sweep(d_values, snr, n_images, n_jobs = 1):
    '''Gaussian noise at peak SNR snr, one dataset per (D, image); frame grows with D (frame_size).'''
    jobs = [('gaussian', snr, i, 50000 + 100*di + i, d) for di, d in enumerate(d_values) for i in range(n_images)]
    return _run_jobs(jobs, n_jobs)


def one_run_fourier(level, image, seed, d_cm2s):
    '''Fourier only, no BIC: one Gaussian-noise dataset at peak SNR level and diffusivity d_cm2s -> long rows.'''
    merged, _ = make_dataset('gaussian', level, seed, d_cm2s)
    var_maps, kernel = estimate_noise(merged)
    est, _ = run_methods(merged, var_maps, kernel)
    v_true, _, _ = truth(TIMES, d_cm2s)
    return [{'kind': 'gaussian', 'level': level, 'snr': level, 'D': d_cm2s, 'image': image, 'seed': seed, 'time': t,
             'method': 'Fourier', 'var1d_true': v_true[i], 'var1d': est['Fourier'][i]} for i, t in enumerate(TIMES)]


def run_fourier_map(d_values, snr_values, n_images, n_jobs = 1):
    '''Fourier variance on the full D x SNR grid (seeds 70000 + 1000 di + 100 li + image).'''
    jobs = [(snr, i, 70000 + 1000*di + 100*li + i, d) for di, d in enumerate(d_values)
            for li, snr in enumerate(snr_values) for i in range(n_images)]
    out = None
    if n_jobs > 1:
        try:
            from joblib import Parallel, delayed
            out = Parallel(n_jobs = n_jobs)(delayed(one_run_fourier)(*j) for j in jobs)
        except ImportError:
            out = None
    if out is None:
        out = [one_run_fourier(*j) for j in jobs]
    return add_columns(pd.DataFrame([r for rows in out for r in rows]))


def fit_d(runs):
    '''Per (D, level, image): D from a straight-line fit var1d = var0 + 2 D t over the kept delays (D in cm^2/s;
    2 D in um^2/ns = slope, D[cm^2/s] = 10 x slope / 2). NaN with fewer than 3 kept delays.'''
    rows = []
    for (d, level, image), g in runs[runs['kept']].groupby(['D', 'level', 'image']):
        if len(g) < 3:
            d_fit = np.nan
        else:
            slope = np.polyfit(g['time'].to_numpy(float), g['var1d'].to_numpy(float), 1)[0]
            d_fit = 10*slope/2
        rows.append({'D': d, 'level': level, 'image': image, 'D_fit': d_fit, 'n_delays': len(g)})
    out = pd.DataFrame(rows)
    out['abs_dD'] = np.abs(out['D_fit'] - out['D'])
    out['rel_dD_pct'] = 100*out['abs_dD']/out['D']
    return out


def summarise(runs):
    '''Per (kind, level, time, method): mean / s.e. / s.d. / median of var1d and dBIC over the kept images (valid, within
    N_MAD MADs), fractions valid, dropped and failed.'''
    rows = []
    for (kind, level, t, m), g in runs.groupby(['kind', 'level', 'time', 'method']):
        ok = g['kept'].to_numpy()
        v = g['var1d'].to_numpy()[ok]
        d = g['dBIC'].to_numpy()
        d = d[ok & np.isfinite(d)]
        n = len(g)
        rows.append({'kind': kind, 'level': level, 'snr': g['snr'].iloc[0], 'time': t, 'method': m,
                     'var1d_true': g['var1d_true'].iloc[0], 'n': n, 'valid': g['valid'].mean(),
                     'dropped': g['dropped'].mean(),
                     'var1d_mean': v.mean() if v.size else np.nan,
                     'var1d_se': v.std(ddof = 1)/np.sqrt(v.size) if v.size > 1 else np.nan,
                     'var1d_sd': v.std(ddof = 1) if v.size > 1 else np.nan,
                     'var1d_median': np.median(v) if v.size else np.nan,
                     'dBIC_mean': d.mean() if d.size else np.nan,
                     'dBIC_se': d.std(ddof = 1)/np.sqrt(d.size) if d.size > 1 else np.nan,
                     'fail': g['fail'].mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Sheehan & Tisdale toolkit (Hankel fit)

def mirrored_profiles(merged, center, sign, times = TIMES):
    """Azimuthal average of every image about `center` (baseline = mean beyond 0.85 h, as the methods here),
    interpolated to integer radii and mirrored to +-r: (rawdata [Nx x Nt], x in nm), positive signal. This is the 1D
    input their toolkit takes (it has no 2D mode); their paper (Sec. 2.3) uses azimuthal averaging for 2D data."""
    H = merged[float(times[0])].shape[0]
    cy, cx = center
    h = min(cy, cx, H - 1 - cy, H - 1 - cx)
    yy, xx = np.indices((H, H))
    bg = np.hypot(yy - cy, xx - cx) >= 0.85*h
    R = int(np.floor(0.95*h))
    ri = np.arange(R + 1)
    cols = []
    for t in times:
        img = sign*(merged[float(t)] - merged[float(t)][bg].mean())
        r, p, _ = radial_profile(img, center, r_max_px = R + 1)
        pi = np.interp(ri, r, p)
        cols.append(np.concatenate([pi[:0:-1], pi]))
    return np.array(cols).T, np.arange(-R, R + 1)*PX_UM*1e3


def tisdale_hankel_dvar(merged, center, sign, times = TIMES):
    """Their Hankel fit (analysis_loop, geometry 'cylindrical', github.com/tisdalelab/
    transient_microscopy_reciprocal_space_analysis_toolkit; must be importable) on the mirrored azimuthal profiles:
    change of the per-axis variance since the first delay, um^2 (NaN if the toolkit fails)."""
    import contextlib
    import io
    import tempfile
    from analysis_loop import analysis_loop
    raw, x_nm = mirrored_profiles(merged, center, sign, times)
    times = np.asarray(times, float)
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        try:
            _, _, msds = analysis_loop(raw, x_nm, times, times[-1] + 0.05, outfilepath = tmp,
                                       geometry = 'cylindrical', background_subtract = False, profile_center = 0)
            return msds[6]/1e6
        except Exception:                                   # noqa: BLE001, their noise-cutoff loop can overrun
            return np.full(len(times), np.nan)


def _one_trap_tisdale(level, image, seed):
    from utils.strobe_eval_v3 import contrast_center
    merged, _ = make_dataset('gaussian', level, seed, D_CM2S, 'trap')
    center, sign = contrast_center(np.mean([merged[t] for t in sorted(merged)], 0))
    dv = tisdale_hankel_dvar(merged, center, sign)
    return [{'level': level, 'image': image, 'seed': seed, 'time': t, 'dvar_hankel': dv[i]} for i, t in enumerate(TIMES)]


def run_trap_tisdale(level, n_images, n_jobs = 1):
    """Their Hankel fit on the trap-sweep datasets at one SNR (same seeds as run_trap_sweep)."""
    li = list(TRAP_LEVELS).index(level)
    jobs = [(level, i, 200000 + 100*li + i) for i in range(n_images)]
    from joblib import Parallel, delayed
    out = Parallel(n_jobs = n_jobs)(delayed(_one_trap_tisdale)(*j) for j in jobs)
    return pd.DataFrame([r for rows in out for r in rows])


TRAP_LEVELS = (30, 20, 14, 10, 7.5, 5.5, 4, 3, 2)          # = the noise levels of the sweeps (seed index)


# ---------------------------------------------------------------- real data

def load_real(folder = REAL_DIR):
    '''Merged real images {t: image} and variance maps of 261130 (MultiChannel analysis output).'''
    merged = np.load(os.path.join(folder, 'analysis_[0]_dataset.npy'), allow_pickle = True).item()
    var = np.load(os.path.join(folder, 'analysis_[0]_dataset_var.npy'), allow_pickle = True).item()
    return merged, var
