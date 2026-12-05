'''
Minimal copy of utils/strobe_eval_zarr.py (MultiChannel): only what tmdcs_full.py needs.
Contents: _profile_quantities, get_profile_moments
'''
import warnings
import numpy as np
from scipy import ndimage
import matplotlib.pyplot as plt
from utils.strobe_eval_core import contrast_center


def _profile_quantities(M, sf2):
    '''
    M = [P0, P2, P4, A0, A2, A4] (baseline-corrected sums, see get_profile_moments)
      P: the azimuthal profile used as a 1D (mirrored) distribution, sum_b P_b r_b^k
      A: the same profile weighted with the ring area (n pixels per bin) = 2D moments
    sf2: Gaussian smoothing sigma^2 per axis (um^2), removed analytically.
    '''
    P0, P2, P4, A0, A2, A4 = M
    v = P2/P0
    m4 = P4/P0
    vc = v - sf2
    m4c = m4 - 6*sf2*vc - 3*sf2**2          # exact only if the smoothing is Gaussian and the profile too
    mr2, mr4 = A2/A0, A4/A0
    mr2c = mr2 - 2*sf2
    mr4c = mr4 - 8*sf2*mr2c - 8*sf2**2
    return {'var_prof': vc,                  # 1D variance of the profile (= sigma^2 of a Gaussian)
            'ek_prof': m4c/vc**2 - 3,        # 1D excess kurtosis of the profile (0 for a Gaussian)
            'var1d_area': 0.5*mr2c,          # marginal variance from the area-weighted profile (2 D t)
            'var2d_area': mr2c,              # <r^2>                                         (4 D t)
            'ek2d_area': mr4c/mr2c**2 - 2,   # 2D excess kurtosis
            'ek1d_area': 1.5*mr4c/mr2c**2 - 3,   # marginal excess kurtosis, isotropic population
            'intensity_prof': P0}


def get_profile_moments(merged, var_maps, px_um, center = None, r_window_px = None, r_bg_px = None,
                        smooth_sigma_px = 0.0, noise_kernel = None, plot = True):
    '''
    Azimuthal average about the contrast centre, then variance and excess kurtosis of that 1D
    profile WITHOUT any fit. Same centre / window / background conventions as get_moments
    (pass center = moments['center_px'] and the same radii to compare one-to-one).

    Profile: P(r_b) = mean of the pixels in the ring floor(r) = b (r_b = mean radius of its pixels),
             baseline = mean of the pixels with r >= r_bg_px, sign flipped so the population is positive.
    Two sets of numbers:
      *_prof : the profile as a 1D distribution (mirrored around r = 0):
               var = sum P r^2 / sum P,  EK = sum P r^4 sum P / (sum P r^2)^2 - 3
               This is what a Gaussian fit of the azimuthal profile measures: for a Gaussian population
               var = sigma^2 (= marginal variance) and EK = 0; for other shapes it is NOT the marginal variance.
      *_area : the profile weighted with the ring area (pixels per ring) = the true 2D moments
               (<r^2>, <r^4>), identical to get_moments up to the binning of r. var1d_area = <r^2>/2,
               EK2D = <r^4>/<r^2>^2 - 2, EK1D (isotropic) = 1.5 <r^4>/<r^2>^2 - 3.
    Errors: every sum is linear in the pixels (profile + baseline), propagated with the variance maps
    (and the noise correlation kernel), as in get_moments.
    '''
    keys = sorted(merged)
    imgs = np.array([merged[k] for k in keys])
    vars_ = np.array([var_maps[k] for k in keys])
    t = np.array(keys, dtype = float)
    pos = t >= 0 if np.any(t >= 0) else np.ones(len(t), bool)
    c_found, sign = contrast_center(imgs[pos].mean(0))
    if center is None:
        center = c_found
    cy, cx = center
    H, W = imgs.shape[1:]
    h = min(cy, cx, H-1-cy, W-1-cx)
    r_window_px = 0.75*h if r_window_px is None else r_window_px
    r_bg_px = 0.85*h if r_bg_px is None else r_bg_px

    yy, xx = np.indices((H, W))
    r = np.hypot(yy - cy, xx - cx).ravel()
    ib = np.floor(r).astype(int)
    nb = np.bincount(ib)
    rb = np.bincount(ib, r)/np.maximum(nb, 1)            # mean radius of every ring (px)
    in_bin = (nb > 0) & (rb <= r_window_px)
    win = in_bin[ib]
    bg = r >= r_bg_px
    if bg.sum() < 20:
        raise ValueError('Not enough background pixels, reduce r_bg_px')
    rb_um = rb*px_um
    used = np.nonzero(in_bin)[0]

    # c_k(p): profile sums are sum_b P_b w_b = sum_p I_p w_b(p) / n_b(p); baseline is linear too
    rp = rb_um[ib]
    w_prof = [np.where(win, rp**k/nb[ib], 0.0) for k in (0, 2, 4)]
    w_area = [np.where(win, rp**k, 0.0) for k in (0, 2, 4)]
    corr_prof = [np.sum(rb_um[used]**k) for k in (0, 2, 4)]                 # sum_b w_b (baseline term)
    corr_area = [np.sum(nb[used]*rb_um[used]**k) for k in (0, 2, 4)]
    C = np.array([w - c*bg/bg.sum() for w, c in zip(w_prof + w_area, corr_prof + corr_area)])   # (6, Npix)

    sf2 = (smooth_sigma_px*px_um)**2
    names = list(_profile_quantities(np.ones(6), sf2).keys())
    out = {n: [] for n in names}
    out.update({n + '_err': [] for n in names})
    profiles, profiles_err = [], []
    for img, var in zip(imgs, vars_):
        I = sign*img.ravel()
        M = C @ I
        q0 = _profile_quantities(M, sf2)
        grads = {n: np.zeros(6) for n in names}
        for k in range(6):
            dk = 1e-6*max(abs(M[k]), 1e-30)
            Mp, Mm = M.copy(), M.copy()
            Mp[k] += dk
            Mm[k] -= dk
            qp, qm = _profile_quantities(Mp, sf2), _profile_quantities(Mm, sf2)
            for n in names:
                grads[n][k] = (qp[n] - qm[n])/(2*dk)
        sd = np.sqrt(var.ravel())
        for n in names:
            out[n].append(q0[n])
            G = ((grads[n] @ C)*sd).reshape(H, W)
            if noise_kernel is None:
                out[n + '_err'].append(np.sqrt(np.sum(G**2)))
            else:
                out[n + '_err'].append(np.sqrt(max(np.sum(G*ndimage.correlate(G, noise_kernel, mode = 'constant')), 0)))
        base = I[bg].mean()
        prof = np.bincount(ib, I - base)[used]/nb[used]
        profiles.append(prof)
        profiles_err.append(np.sqrt(np.bincount(ib, var.ravel())[used])/nb[used])   # white-noise estimate

    res = {n: np.array(v) for n, v in out.items()}
    res['time'] = t
    res['center_px'] = (cy, cx)
    res['sign'] = sign
    res['r_profile_um'] = rb_um[used]
    res['profiles'] = np.array(profiles)
    res['profiles_err'] = np.array(profiles_err)
    res['r_window_um'] = r_window_px*px_um
    res['r_bg_um'] = r_bg_px*px_um

    v_last = np.nanmax(res['var1d_area'][pos])
    if v_last > 0 and 3*np.sqrt(v_last) > res['r_window_um']:
        warnings.warn(f"Window radius {res['r_window_um']:.2f} um < 3 x sigma ({3*np.sqrt(v_last):.2f} um): "
                      'variance biased low, kurtosis biased negative.')
    if np.any(res['profiles'][pos].min(1) < -0.2*res['profiles'][pos].max(1)):
        warnings.warn('The profile changes sign (ring of opposite sign deeper than 20 % of the peak, e.g. the '
                      'interference ring of the stroboSCAT PSF). Image = population convolved with the PSF and '
                      'cumulants add, so: *_area / 2D moments: absolute variance offset by the (negative) PSF '
                      'variance, but its GROWTH (and D) is still exact, only noisier; *_prof (profile as a 1D '
                      'distribution): meaningless; excess kurtosis: contains the PSF kurtosis.')

    if plot:
        fig, ax = plt.subplots(1, 3, figsize = (16, 4.2))
        cols = plt.get_cmap('magma')(np.linspace(0, 0.85, len(t)))
        norm = np.max(res['profiles'][pos])
        for p, e, c, tt in zip(res['profiles'], res['profiles_err'], cols, t):
            ax[0].plot(res['r_profile_um'], p/norm, color = c, label = f'{tt} ns')
            ax[0].fill_between(res['r_profile_um'], (p - e)/norm, (p + e)/norm, color = c, alpha = 0.2, lw = 0)
        ax[0].axhline(0, color = 'gray', lw = 0.5)
        ax[0].axvline(res['r_window_um'], color = 'r', ls = '--', lw = 0.8)
        ax[0].set_xlabel(r'r ($\mu$m)')
        ax[0].set_ylabel('azimuthal profile (norm.)')
        ax[0].legend(fontsize = 6, ncol = 2)
        ax[1].errorbar(t, res['var_prof'], res['var_prof_err'], fmt = 'o', color = 'k', capsize = 2, label = '1D profile')
        ax[1].errorbar(t + 0.01, res['var1d_area'], res['var1d_area_err'], fmt = 's', mfc = 'w',
                       color = 'tab:orange', capsize = 2, label = 'area weighted (<r$^2$>/2)')
        ax[1].set_xlabel('Time (ns)')
        ax[1].set_ylabel(r'variance ($\mu m^2$)')
        ax[1].legend(fontsize = 8)
        ax[2].errorbar(t, res['ek_prof'], res['ek_prof_err'], fmt = 'o', color = 'k', capsize = 2, label = '1D profile')
        ax[2].errorbar(t + 0.01, res['ek1d_area'], res['ek1d_area_err'], fmt = 's', mfc = 'w', color = 'tab:orange',
                       capsize = 2, label = 'area weighted, marginal')
        ax[2].axhline(0, color = 'r', ls = '--', lw = 1)
        ax[2].set_xlabel('Time (ns)')
        ax[2].set_ylabel('excess kurtosis')
        ax[2].legend(fontsize = 8)
        plt.tight_layout()
        plt.show()
    return res
