'''
Synthetic test v2 of the three variance estimators (plan: tests/PLAN_synthetic_variances.md).

image = signal + noise
  signal: 2D generalised Gaussian A exp(-(r/alpha)^beta), constant peak A, var1d = var0 + 2Dt (D = 1 cm2/s),
          1D excess kurtosis EK from 3 (0 ns) to 1 (1.8 ns): pointed, heavy tails. Scale (A, var0, pixel, crop,
          centre) from the real MoS2 data 261130.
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
EK_START, EK_END = 3.0, 1.0      # 1D excess kurtosis at the first / last delay (linear in t)
TIMES = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8])   # ns, real grid
SIGMA_REAL = 8.9e-5              # noise std of the real data (same at every delay and pixel)
# normalised noise autocorrelation of the real data, rho(dy, dx), |dy|, |dx| <= 2 (noise_autocorr, all delays)
NOISE_KERNEL_REAL = np.array([[ 0.016,  0.012, 0.010,  0.019,  0.006],
                              [ 0.007,  0.022, 0.003,  0.004,  0.022],
                              [-0.012,  0.016, 1.000,  0.016, -0.012],
                              [ 0.022,  0.004, 0.003,  0.022,  0.007],
                              [ 0.006,  0.019, 0.010,  0.012,  0.016]])

SNR_FIXED = 5.5                  # real peak SNR at 0 ns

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


def truth(t, d_cm2s = D_CM2S):
    '''(var1d, ek1d, beta) of the signal at delay t (ns) for diffusivity d_cm2s.'''
    t = np.asarray(t, float)
    var1d = VAR0 + 2*(d_cm2s/10)*t
    ek = EK_START + (EK_END - EK_START)*(t - TIMES[0])/(TIMES[-1] - TIMES[0])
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


def make_signal(t, d_cm2s = D_CM2S, size = SIZE):
    var1d, _, beta = truth(t, d_cm2s)
    return A_PEAK*gen_gauss(r_grid(size = size), var1d, beta)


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


def make_dataset(kind, level, seed, d_cm2s = D_CM2S):
    '''One noisy dataset {t: image} + the true noise std. kind 'gaussian' (the only one): level = peak SNR.
    The frame is frame_size(d_cm2s) px (SIZE for the default D).'''
    rng = np.random.default_rng(seed)
    if kind != 'gaussian':
        raise ValueError(kind)
    sigma = sigma_of_snr(level)
    size = frame_size(d_cm2s)
    H = H_REAL if size == SIZE else filter_from_kernel(NOISE_KERNEL_REAL, (size, size))
    merged = {}
    for t in TIMES:
        img = make_signal(t, d_cm2s, size) + gaussian_noise(sigma, rng, H)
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


def run_methods(merged, var_maps, kernel, n_mc_fourier = 50):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mom = get_moments(merged, var_maps, PX_UM, noise_kernel = kernel, plot = False)
        center = mom['center_px']
        H, W = merged[sorted(merged)[0]].shape
        h = min(center[0], center[1], H - 1 - center[0], W - 1 - center[1])
        az = azimuthal_variance(merged, PX_UM, center, mom['sign'], 0.75*h, 0.85*h)
        cum = get_fourier_cumulants(merged, var_maps, PX_UM, center = center, noise_kernel = kernel,
                                    n_mc = n_mc_fourier, plot = False)
    return {'2D moments': mom['var1d'], 'azimuthal': az, 'Fourier': cum['var1d']}, center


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

def one_run(kind, level, image, seed, d_cm2s = D_CM2S):
    '''One noise realisation: variance of every method at every delay + dBIC per delay (long-format rows).'''
    merged, sigma = make_dataset(kind, level, seed, d_cm2s)
    var_maps, kernel = estimate_noise(merged)
    H = filter_from_kernel(kernel, merged[TIMES[0]].shape)
    est, center = run_methods(merged, var_maps, kernel)
    v_true, ek_true, _ = truth(TIMES, d_cm2s)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        bics = bic_table(merged, var_maps, H, est, v_true, center)
    snr = level
    rows = []
    for i, t in enumerate(TIMES):
        for m in METHODS + ['truth']:
            b = bics[m]
            v = est[m][i] if m in est else v_true[i]
            rows.append({'kind': kind, 'level': level, 'snr': snr, 'D': d_cm2s, 'image': image, 'seed': seed, 'time': t,
                         'method': m, 'var1d_true': v_true[i], 'ek1d_true': ek_true[i], 'var1d': v,
                         'dBIC': b['dbic'][i], 'BIC': b['bic'][i]})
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
    keys = [c for c in ('kind', 'level', 'D', 'time', 'method') if c in runs]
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


def run_sweep(noise, n_images, n_jobs = 1):
    '''noise = {kind: [levels]}; returns the long DataFrame of every (kind, level, image, delay, method).'''
    jobs = []
    for ki, (kind, levels) in enumerate(noise.items()):
        for li, level in enumerate(levels):
            for i in range(n_images):
                jobs.append((kind, level, i, 10000*(ki + 1) + 100*li + i))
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
    '''Per (kind, level, time, method): mean / s.e. / median of var1d and dBIC over the kept images (valid, within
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
                     'var1d_median': np.median(v) if v.size else np.nan,
                     'dBIC_mean': d.mean() if d.size else np.nan,
                     'dBIC_se': d.std(ddof = 1)/np.sqrt(d.size) if d.size > 1 else np.nan,
                     'fail': g['fail'].mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- real data

def load_real(folder = REAL_DIR):
    '''Merged real images {t: image} and variance maps of 261130 (MultiChannel analysis output).'''
    merged = np.load(os.path.join(folder, 'analysis_[0]_dataset.npy'), allow_pickle = True).item()
    var = np.load(os.path.join(folder, 'analysis_[0]_dataset_var.npy'), allow_pickle = True).item()
    return merged, var
