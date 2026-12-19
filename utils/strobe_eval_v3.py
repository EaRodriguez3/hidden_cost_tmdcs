'''
Minimal copy of utils/strobe_eval_core.py (MultiChannel, v3): only what tests/test_variance_methods_snr.ipynb needs,
copied verbatim. Kept apart from strobe_eval_core.py (older version used by tmdcs_full.py) so the published
analysis is not changed. Contents: _border_mask, border_baseline, noise_autocorr, correlated_noise, contrast_center, radial_profile, _moment_quantities, get_moments, fit_msd, _noise_draws, get_fourier_cumulants
'''
import warnings

import numpy as np
from scipy import ndimage
from scipy.signal import convolve2d
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

def _border_mask(shape, width = None):
    if width is None:
        width = max(3, int(0.1*min(shape)))
    mask = np.zeros(shape, dtype = bool)
    mask[:width, :] = mask[-width:, :] = True
    mask[:, :width] = mask[:, -width:] = True
    return mask

def border_baseline(img, width = None):
    '''Mean of the outer frame of the image (width ~10% of the size, at least 3 px).'''
    return img[_border_mask(img.shape, width)].mean()

def noise_autocorr(imgs, max_lag = 4, width = None):
    '''
    Normalised spatial autocorrelation of the noise, rho(dy, dx) for |dy|,|dx| <= max_lag,
    measured on the border frame (no signal) of one or several images. rho(0, 0) = 1.
    Real stroboSCAT images are not white (neighbouring pixels correlate), and ignoring that
    underestimates every error bar.
    '''
    if isinstance(imgs, np.ndarray) and imgs.ndim == 2:
        imgs = [imgs]
    L = max_lag
    num = np.zeros((2*L+1, 2*L+1))
    den = np.zeros((2*L+1, 2*L+1))
    for img in imgs:
        m = _border_mask(img.shape, width)
        a = np.where(m, img - img[m].mean(), 0.0)
        H, W = img.shape
        for dy in range(-L, L+1):
            for dx in range(-L, L+1):
                ys1, ys2 = slice(max(0, dy), H + min(0, dy)), slice(max(0, -dy), H + min(0, -dy))
                xs1, xs2 = slice(max(0, dx), W + min(0, dx)), slice(max(0, -dx), W + min(0, -dx))
                both = m[ys1, xs1] & m[ys2, xs2]
                num[dy+L, dx+L] += np.sum(a[ys1, xs1]*a[ys2, xs2]*both)
                den[dy+L, dx+L] += both.sum()
    cov = num/np.maximum(den, 1)
    return cov/cov[L, L]

def correlated_noise(n, shape, kernel, rng):
    '''n unit-variance noise fields with the spatial autocorrelation `kernel` (FFT synthesis).'''
    H, W = shape
    L = kernel.shape[0]//2
    acf = np.zeros(shape)
    for dy in range(-L, L+1):
        for dx in range(-L, L+1):
            acf[dy % H, dx % W] = kernel[dy+L, dx+L]
    psd = np.clip(np.real(np.fft.fft2(acf)), 0, None)
    white = rng.standard_normal((n,) + shape)
    f = np.real(np.fft.ifft2(np.fft.fft2(white)*np.sqrt(psd)))
    return f/np.sqrt(np.mean(f**2))

def contrast_center(img, smooth = 1.5, n_iter = 50, tol = 1e-3, search_frac = 0.25):
    '''
    Sub-pixel centre of the contrast without assuming a shape:
    iterated intensity-weighted centroid inside a circular window centred on the current estimate.
    For any symmetric profile the window is symmetric around the true centre at convergence,
    so the estimate is unbiased. Window radius = 2 x half-max radius (min 3 px).

    The search ONLY looks around the centre of the image: the starting peak (and the polarity) are taken
    inside the central box |y - H/2| <= search_frac*H, |x - W/2| <= search_frac*W (default: the central
    half of the image). Sample edges, fringes and corners outside the box can no longer be picked up
    (before, they collapsed the common crop of the merged scans to a few pixels). The iteration window is
    capped at search_frac of the image and its weights are limited to the box, so it cannot walk away.
    Use search_frac = 0.5 to search the whole image again.

    Returns (cy, cx), sign   with sign = -1 for negative contrast.
    '''
    s = ndimage.gaussian_filter(img - border_baseline(img), smooth)
    H, W = s.shape
    box = np.zeros(s.shape, dtype = bool)
    box[int(round(H*(0.5 - search_frac))):int(round(H*(0.5 + search_frac))) + 1,
        int(round(W*(0.5 - search_frac))):int(round(W*(0.5 + search_frac))) + 1] = True
    inside = np.where(box, s, 0.0)
    sign = -1.0 if abs(inside.min()) > abs(inside.max()) else 1.0
    a = sign*s
    cy, cx = np.unravel_index(np.argmax(np.where(box, a, -np.inf)), a.shape)
    cy, cx = float(cy), float(cx)
    n_half = ((a >= 0.5*a[int(cy), int(cx)]) & box).sum()
    r_win = min(max(3.0, 2*np.sqrt(n_half/np.pi)), search_frac*min(H, W))
    yy, xx = np.indices(a.shape)
    w0 = np.clip(a, 0, None)*box
    for _ in range(n_iter):
        m = (yy - cy)**2 + (xx - cx)**2 <= r_win**2
        w = w0*m
        if w.sum() <= 0:
            break
        ny, nx = (w*yy).sum()/w.sum(), (w*xx).sum()/w.sum()
        done = abs(ny - cy) < tol and abs(nx - cx) < tol
        cy, cx = ny, nx
        if done:
            break
    return (cy, cx), sign

def radial_profile(img, center, r_max_px = None):
    '''
    Azimuthal average about a (sub-pixel) centre.
    Pixels are binned with floor(r); the radius of each bin is the MEAN radius of its pixels
    (not the bin index), and the r = 0 bin is kept.
    Returns r_mean (px), profile, n_pixels per bin.
    '''
    yy, xx = np.indices(img.shape)
    r = np.hypot(yy - center[0], xx - center[1])
    ib = np.floor(r).astype(int)
    n = np.bincount(ib.ravel())
    keep = n > 0
    r_mean = np.bincount(ib.ravel(), r.ravel())[keep] / n[keep]
    prof = np.bincount(ib.ravel(), img.ravel())[keep] / n[keep]
    n = n[keep]
    if r_max_px is not None:
        m = r_mean <= r_max_px
        r_mean, prof, n = r_mean[m], prof[m], n[m]
    return r_mean, prof, n

def _moment_quantities(M, sf2):
    '''
    M = [S1, Sx2, Sy2, Sx4, Sy4, Sx2y2]  (baseline-corrected pixel sums)
    sf2 = smoothing sigma^2 (um^2) per axis, removed analytically (cumulants of a Gaussian add).
    '''
    S0, Sx2, Sy2, Sx4, Sy4, Sx2y2 = M
    mx2, my2 = Sx2/S0, Sy2/S0
    mx4, my4 = Sx4/S0, Sy4/S0
    mr2 = mx2 + my2
    mr4 = (Sx4 + 2*Sx2y2 + Sy4)/S0
    # remove the Gaussian filter (exact for the untruncated distribution)
    mx2c, my2c = mx2 - sf2, my2 - sf2
    mx4c = mx4 - 6*sf2*mx2c - 3*sf2**2
    my4c = my4 - 6*sf2*my2c - 3*sf2**2
    mr2c = mr2 - 2*sf2
    mr4c = mr4 - 8*sf2*mr2c - 8*sf2**2
    ekx = mx4c/mx2c**2 - 3
    eky = my4c/my2c**2 - 3
    return {'var2d': mr2c,                     # <r^2>            (4 D t)
            'var1d': 0.5*mr2c,                 # <x^2> average    (2 D t)
            'varx': mx2c, 'vary': my2c,
            'ek2d': mr4c/mr2c**2 - 2,          # 2D excess kurtosis, 0 for a 2D Gaussian
            'ek1d': 0.5*(ekx + eky),           # marginal (projected) excess kurtosis, 0 for a Gaussian
            'ekx': ekx, 'eky': eky,
            'intensity': S0}

def get_moments(merged, var_maps, px_um, center = None, r_window_px = None, r_bg_px = None,
                smooth_sigma_px = 0.0, noise_kernel = None, plot = True):
    '''
    Variance and kurtosis without assuming a shape.

    For every delay:
      I(p) = sign * (image - baseline),  baseline = mean of pixels with r >= r_bg_px
      moments over pixels with r <= r_window_px about ONE fixed sub-pixel centre
      (the centre of the summed positive-delay images), exact pixel distances (no binning).
    Errors: every moment is linear in the pixels (baseline included), so the variance of any
    derived quantity is sum_p (grad . c(p))^2 var(p), with var(p) from the variance maps
    (with noise_kernel = info['noise_kernel'] the spatial correlation of the noise is included).
    NOTE: validated on synthetic data, the r^2 / r^4 weights amplify the noise of the outer pixels:
    unbiased, but ~3x noisier than get_fourier_msd for D, and kurtosis errors are typically >> 1.

    r_window_px default: 0.75 x (distance centre -> nearest edge); r_bg_px default: 0.85 x that.
    The window must contain the whole population at the LATEST delay (warning otherwise):
    truncation lowers the variance and makes the kurtosis negative.

    Returns dict of arrays (one entry per delay, sorted by delay).
    '''
    keys = sorted(merged)
    imgs = np.array([merged[k] for k in keys])
    vars_ = np.array([var_maps[k] for k in keys])
    t = np.array(keys, dtype = float)

    pos = t >= 0 if np.any(t >= 0) else np.ones(len(t), bool)
    if center is None:
        center, sign = contrast_center(imgs[pos].mean(0))
    else:
        _, sign = contrast_center(imgs[pos].mean(0))
    cy, cx = center

    H, W = imgs.shape[1:]
    h = min(cy, cx, H-1-cy, W-1-cx)
    if r_window_px is None:
        r_window_px = 0.75*h
    if r_bg_px is None:
        r_bg_px = 0.85*h
    yy, xx = np.indices((H, W))
    y_um, x_um = (yy - cy)*px_um, (xx - cx)*px_um
    r_px = np.hypot(yy - cy, xx - cx)
    win = (r_px <= r_window_px).ravel()
    bg = (r_px >= r_bg_px).ravel()
    if bg.sum() < 20:
        raise ValueError('Not enough background pixels, reduce r_bg_px')

    x2, y2 = (x_um**2).ravel(), (y_um**2).ravel()
    basis = np.array([np.ones_like(x2), x2, y2, x2**2, y2**2, x2*y2])          # (6, Npix)
    # c_k(p): window weights minus the baseline estimate (also linear in the pixels)
    C = basis*win - (basis*win).sum(1, keepdims = True)/bg.sum() * bg         # (6, Npix)

    sf2 = (smooth_sigma_px*px_um)**2
    names = ['var2d', 'var1d', 'varx', 'vary', 'ek2d', 'ek1d', 'ekx', 'eky', 'intensity']
    out = {n: [] for n in names}
    out.update({n + '_err': [] for n in names})

    for img, var in zip(imgs, vars_):
        I = sign*img.ravel()
        M = C @ I
        q0 = _moment_quantities(M, sf2)
        # numerical gradient d q / d M_k
        grads = {n: np.zeros(6) for n in names}
        for k in range(6):
            dk = 1e-6*max(abs(M[k]), 1e-30)
            Mp, Mm = M.copy(), M.copy()
            Mp[k] += dk
            Mm[k] -= dk
            qp, qm = _moment_quantities(Mp, sf2), _moment_quantities(Mm, sf2)
            for n in names:
                grads[n][k] = (qp[n] - qm[n])/(2*dk)
        sd = np.sqrt(var.ravel())
        for n in names:
            out[n].append(q0[n])
            G = ((grads[n] @ C)*sd).reshape(H, W)
            if noise_kernel is None:
                out[n + '_err'].append(np.sqrt(np.sum(G**2)))
            else:   # correlated noise: var = sum_pq G_p rho(p-q) G_q
                out[n + '_err'].append(np.sqrt(max(np.sum(G*ndimage.correlate(G, noise_kernel, mode = 'constant')), 0)))

    res = {n: np.array(v) for n, v in out.items()}
    res['intensity'] *= px_um**2
    res['intensity_err'] *= px_um**2
    res['time'] = t
    res['center_px'] = (cy, cx)
    res['sign'] = sign
    res['r_window_um'] = r_window_px*px_um
    res['r_bg_um'] = r_bg_px*px_um
    res['smooth_sigma_um'] = np.sqrt(sf2)

    # radial profiles about the same centre (for plotting / saving)
    r_mean, _, _ = radial_profile(imgs[0], center, r_max_px = r_window_px)
    profs = []
    for img in imgs:
        I = sign*(img - img.ravel()[bg].mean())
        profs.append(radial_profile(I, center, r_max_px = r_window_px)[1])
    res['r_profile_um'] = r_mean*px_um
    res['profiles'] = np.array(profs)

    # truncation check (Gaussian-equivalent: 3 sigma inside the window)
    sig_last = np.sqrt(np.nanmax(res['var1d'][pos]))
    if 3*sig_last > res['r_window_um']:
        warnings.warn(f"Window radius {res['r_window_um']:.2f} um < 3 x sigma ({3*sig_last:.2f} um) at late "
                      'delays: variance biased low and kurtosis biased negative. Use a larger crop/r_window_px.')

    if plot:
        fig, ax = plt.subplots(1, 3, figsize = (15, 4))
        ax[0].imshow(sign*imgs[pos].mean(0), cmap = 'gray')
        ax[0].add_patch(plt.Circle((cx, cy), r_window_px, ec = 'r', fc = 'none', label = 'moment window'))
        ax[0].add_patch(plt.Circle((cx, cy), r_bg_px, ec = 'c', fc = 'none', ls = '--', label = 'background beyond'))
        ax[0].plot(cx, cy, 'r+')
        ax[0].legend(fontsize = 8, loc = 'lower right')
        ax[0].set_title('Mean positive-delay image' + (' x (-1): population shown positive' if sign < 0 else ''),
                        fontsize = 9 if sign < 0 else None)
        ax[1].errorbar(t, res['intensity'], res['intensity_err'], fmt = 'o', color = 'k')
        ax[1].set_xlabel('Time (ns)')
        ax[1].set_ylabel(r'Integrated contrast ($\mu m^2$)')
        cols = plt.get_cmap('magma')(np.linspace(0, 0.85, len(t)))
        for p, c, tt in zip(res['profiles'], cols, t):
            ax[2].plot(res['r_profile_um'], p/np.max(res['profiles'][pos]), color = c, label = f'{tt} ns')
        ax[2].set_xlabel(r'r ($\mu$m)')
        ax[2].set_ylabel('Azimuthal profile (norm.)')
        ax[2].legend(fontsize = 7, ncol = 2)
        plt.tight_layout()
        plt.show()

    return res

def fit_msd(time_arr, var, err = None, dim = 2, t_range = (0.0, np.inf), cov = None, time_unit = 'ns'):
    '''
    Weighted fit  var(t) = var0 + 2*dim*D*t   (dim = 2 for <r^2>, dim = 1 for the 1D variance).
    Intercept is free (not forced through the first point).
    err = None -> unweighted. cov (n x n) -> generalised least squares with the full covariance
    between delays (use it for get_fourier_msd: all points share the reference image).
    The reported D error is scaled by sqrt(chi2_red) when chi2_red > 1 (scatter larger than the
    propagated errors).
    time_unit: unit of time_arr, 'ns' (default) or 'ps' (UF setup): D is always returned in cm^2/s
               (um^2/ns x 10 = cm^2/s, um^2/ps x 1e4 = cm^2/s).
    Returns dict with D (cm^2/s), D_err, var0, var0_err, chi2_red, mask.
    '''
    to_cm2s = {'ns': 10.0, 'ps': 1e4}[time_unit]
    t = np.asarray(time_arr, float)
    v = np.asarray(var, float)
    m = np.isfinite(v) & (t >= t_range[0]) & (t <= t_range[1])
    if err is not None:
        e = np.asarray(err, float)
        m &= np.isfinite(e) & (e > 0)
    if cov is not None:
        m &= np.isfinite(np.diag(cov))
    if m.sum() < 3:
        raise ValueError('Fewer than 3 points in the fit range')

    def model(tt, D, v0):
        return v0 + 2*dim*D*tt

    if cov is not None:
        C = np.asarray(cov, float)[np.ix_(m, m)]
        C = C + 1e-9*np.diag(np.diag(C))
        Ci = np.linalg.inv(C)
        A = np.vstack([2*dim*t[m], np.ones(m.sum())]).T
        P = np.linalg.inv(A.T @ Ci @ A)
        popt = P @ A.T @ Ci @ v[m]
        r = v[m] - A @ popt
        chi2_red = float(r @ Ci @ r)/max(m.sum() - 2, 1)
        perr = np.sqrt(np.diag(P))*np.sqrt(max(chi2_red, 1.0))
        return {'D': popt[0]*to_cm2s, 'D_err': perr[0]*to_cm2s, 'var0': popt[1], 'var0_err': perr[1],
                'chi2_red': chi2_red, 'mask': m, 'dim': dim, 'model': model, 'popt': popt}

    p0 = [max((v[m][-1] - v[m][0])/(2*dim*(t[m][-1] - t[m][0] + 1e-12)), 1e-4), v[m][0]]
    if err is None:
        popt, pcov = curve_fit(model, t[m], v[m], p0 = p0)
        chi2_red = np.nan
        scale = 1.0
    else:
        popt, pcov = curve_fit(model, t[m], v[m], p0 = p0, sigma = e[m], absolute_sigma = True)
        dof = max(m.sum() - 2, 1)
        chi2_red = np.sum(((v[m] - model(t[m], *popt))/e[m])**2)/dof
        scale = np.sqrt(max(chi2_red, 1.0))
    perr = np.sqrt(np.diag(pcov))*scale
    return {'D': popt[0]*to_cm2s, 'D_err': perr[0]*to_cm2s, 'var0': popt[1], 'var0_err': perr[1],
            'chi2_red': chi2_red, 'mask': m, 'dim': dim, 'model': model, 'popt': popt}

def _noise_draws(n_mc, shape, var_map, kernel, rng, win):
    '''(n_mc, n_win) noise realisations with per-pixel variance var_map and correlation kernel.'''
    if kernel is None:
        unit = rng.standard_normal((n_mc,) + tuple(shape))
    else:
        unit = correlated_noise(n_mc, shape, kernel, rng)
    return (unit*np.sqrt(var_map)).reshape(n_mc, -1)[:, win]

def get_fourier_cumulants(merged, var_maps, px_um, center = None, r_window_px = None, r_bg_px = None,
                          rel_threshold = 0.2, n_k = 15, fit_kurtosis = True, fit_k6 = False, smooth_sigma_px = 0.0,
                          noise_kernel = None, n_mc = 300, seed = 0, plot = True):
    '''
    Variance and excess kurtosis from the small-k expansion of the Fourier transform of the
    population (cumulant expansion, valid for ANY shape):

        ln I(k) = ln N - var * k^2 / 2 + kappa4 * k^4 / 24 - ...

    I(k) is the angle-averaged 2D Fourier transform about the contrast centre,
        I(k) = sum_p  I(p) J0(k r_p)            (Hankel transform, exact pixel radii)
    which is the Fourier transform of the 1D marginal for an isotropic population.
    Why: the real-space moments weight pixels by r^2 and r^4, which amplifies the noise of the
    outer pixels; here every pixel has a weight |J0| <= 1, so the noise is not amplified.
    A Gaussian filter multiplies I(k) by exp(-sf^2 k^2 / 2): its effect is removed exactly.

    k range per delay: from 0 to the k where I(k)/I(0) drops to rel_threshold (same relative range
    for every delay, so any residual bias from higher cumulants is the same fraction at every delay).
    fit_k6 = True adds a k^6 term (with fit_kurtosis): removes most of the truncation bias of heavy-tailed
    profiles, at the cost of ~2x more noise on the variance (synthetic test v3).
    fit_kurtosis = False fits only the k^2 term (less noise on the variance, but biased if the
    population is not Gaussian) -> use only to compare.

    Errors: Monte Carlo with n_mc noise realisations drawn from the variance maps, spatially
    correlated with noise_kernel (= info['noise_kernel'] from merge_scans_weighted; None = white).
    Returns dict like get_moments(): time, var1d, var1d_err, var2d (= 2 var1d), ek1d, ek1d_err, ...
    NOTE (synthetic validation): the variance is accurate for near-Gaussian populations but biased
    low for heavy-tailed ones (the tails only show at very small k); the kurtosis is reliable only
    at the early, high-SNR delays. Use get_fourier_msd() for D.
    '''
    from scipy.special import j0

    keys = sorted(merged)
    imgs = np.array([merged[k] for k in keys])
    vars_ = np.array([var_maps[k] for k in keys])
    t = np.array(keys, dtype = float)
    pos = t >= 0 if np.any(t >= 0) else np.ones(len(t), bool)
    if center is None:
        center, sign = contrast_center(imgs[pos].mean(0))
    else:
        _, sign = contrast_center(imgs[pos].mean(0))
    cy, cx = center
    H, W = imgs.shape[1:]
    h = min(cy, cx, H-1-cy, W-1-cx)
    if r_window_px is None:
        r_window_px = 0.95*h
    if r_bg_px is None:
        r_bg_px = 0.85*h
    yy, xx = np.indices((H, W))
    r_px = np.hypot(yy - cy, xx - cx).ravel()
    win = r_px <= r_window_px
    bg = r_px >= r_bg_px
    r_um = r_px[win]*px_um
    sf2 = (smooth_sigma_px*px_um)**2
    rng = np.random.default_rng(seed)

    def baseline_corrected(I):
        return I[win] - I[bg].mean()

    def fit_one(k, y, w):
        A = np.vstack([np.ones_like(k), k**2] + ([k**4] if fit_kurtosis else [])
                      + ([k**6] if fit_kurtosis and fit_k6 else [])).T
        c = np.linalg.lstsq(A*w[:, None], y*w, rcond = None)[0]
        var = -2*c[1] - sf2
        k4 = 24*c[2] if fit_kurtosis else 0.0
        return var, k4

    out = {n: [] for n in ['var1d', 'var1d_err', 'ek1d', 'ek1d_err', 'kappa4', 'k_max', 'intensity']}
    spectra = []
    for img, var in zip(imgs, vars_):
        I = baseline_corrected(sign*img.ravel())
        # find k_max on a coarse grid
        k_test = np.linspace(0, np.pi/px_um, 200)
        F_test = j0(np.outer(k_test, r_um)) @ I
        below = np.nonzero(F_test/F_test[0] < rel_threshold)[0]
        k_max = k_test[below[0]] if below.size else k_test[-1]
        k = np.linspace(0, k_max, n_k)
        J = j0(np.outer(k, r_um))                       # (n_k, Npix)
        F = J @ I
        noise = _noise_draws(n_mc, (H, W), var, noise_kernel, rng, win)
        Fnoise = noise @ J.T                            # (n_mc, n_k)
        F_err = Fnoise.std(axis = 0)
        ok = F > 0
        y = np.log(F[ok])
        w = (F[ok]/F_err[ok])                           # 1 / sigma(ln F)
        var1d, kappa4 = fit_one(k[ok], y, w)
        # Monte Carlo errors (same k grid)
        Fmc = F + Fnoise
        vmc, emc = [], []
        for Fi in Fmc:
            okm = Fi > 0
            if okm.sum() < (3 + fit_kurtosis + (fit_kurtosis and fit_k6)):
                continue
            vi, ki = fit_one(k[okm], np.log(Fi[okm]), Fi[okm]/F_err[okm])
            vmc.append(vi)
            emc.append(ki/vi**2)
        out['var1d'].append(var1d)
        out['var1d_err'].append(np.std(vmc))
        out['kappa4'].append(kappa4)
        out['ek1d'].append(kappa4/var1d**2)
        out['ek1d_err'].append(np.std(emc) if fit_kurtosis else 0.0)
        out['k_max'].append(k_max)
        out['intensity'].append(F[0]*px_um**2)
        spectra.append((k, F))

    res = {n: np.array(v) for n, v in out.items()}
    res['var2d'] = 2*res['var1d']
    res['var2d_err'] = 2*res['var1d_err']
    res['time'] = t
    res['center_px'] = (cy, cx)
    res['sign'] = sign
    res['r_window_um'] = r_window_px*px_um
    res['spectra'] = spectra

    if plot:
        fig, ax = plt.subplots(1, 2, figsize = (10, 4))
        cols = plt.get_cmap('magma')(np.linspace(0, 0.85, len(t)))
        for (k, F), c, tt in zip(spectra, cols, t):
            ax[0].plot(k**2, np.log(F/F[0]), 'o-', ms = 3, color = c, label = f'{tt} ns')
        ax[0].set_xlabel(r'$k^2$ ($\mu m^{-2}$)')
        ax[0].set_ylabel(r'ln $\tilde{I}(k)/\tilde{I}(0)$')
        ax[0].legend(fontsize = 7, ncol = 2)
        ax[0].set_title('Straight line = Gaussian; curvature = kurtosis')
        ax[1].errorbar(t, res['intensity'], fmt = 'o', color = 'k')
        ax[1].set_xlabel('Time (ns)')
        ax[1].set_ylabel(r'Integrated contrast ($\mu m^2$)')
        plt.tight_layout()
        plt.show()
    return res
