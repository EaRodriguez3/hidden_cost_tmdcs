'''
Synthetic stroboSCAT data for the variance-method tests (from MultiChannel/tests/test_variance_methods.py).
Used by tests/test_variance_methods_snr.ipynb (the noise sweep) and tests/figure_variance_methods.py (chapter
figure), so both see the same data for a given (snr0, seed).
'''
import numpy as np
from scipy.special import gamma as G


def alpha_from_var1d(var1d, beta):
    return np.sqrt(2*var1d*G(2/beta)/G(4/beta))


def gen_gauss(r_um, var1d, beta):
    '''Peak-normalised 2D generalised Gaussian with marginal variance var1d.'''
    return np.exp(-(r_um/alpha_from_var1d(var1d, beta))**beta)


def noise_filter(shape, corr_px):
    '''Fourier amplitude H(k) of the noise correlation filter, normalised so that the noise has
    unit variance (mean |H|^2 = 1). Circular synthesis -> exact whitening with 1/H.'''
    ky = 2*np.pi*np.fft.fftfreq(shape[0])
    kx = 2*np.pi*np.fft.fftfreq(shape[1])
    k2 = ky[:, None]**2 + kx[None, :]**2
    P = np.exp(-corr_px**2*k2)
    P /= P.mean()
    return np.sqrt(P)


def make_synthetic(n_delays = 10, t_max = 1.8, size = 100, px_um = 0.06, D_cm2s = 1.0, var0 = 0.09,
                   beta0 = 1.2, beta1 = 1.6, tau = 2.0, peak0 = 3e-3, snr0 = 150.0, noise_growth = 3.0,
                   edge_gain = 1.5, corr_px = 0.7, center_offset = (0.3, -0.4), seed = 1, noise0 = None):
    rng = np.random.default_rng(seed)
    t = np.round(np.linspace(0, t_max, n_delays), 2)
    D = D_cm2s/10                                     # um^2/ns
    var1d = var0 + 2*D*t
    beta = np.linspace(beta0, beta1, n_delays)
    yy, xx = np.indices((size, size))
    cy, cx = (size - 1)/2 + center_offset[0], (size - 1)/2 + center_offset[1]
    r_um = np.hypot(yy - cy, xx - cx)*px_um
    r_img = np.hypot(yy - (size - 1)/2, xx - (size - 1)/2)/((size - 1)/2)   # 0 centre, 1 edge mid
    H = noise_filter((size, size), corr_px)

    # integrated population N(t) ~ exp(-t/tau); peak = N / (integral of the peak-normalised shape)
    norm0 = gen_gauss(r_um, var1d[0], beta[0]).sum()
    sigma0 = peak0/snr0 if noise0 is None else noise0
    merged, var_maps, sd_maps, clean = {}, {}, {}, {}
    for i, tt in enumerate(t):
        g = gen_gauss(r_um, var1d[i], beta[i])
        img = -peak0*np.exp(-tt/tau)*norm0/g.sum()*g
        sig_t = sigma0*(1 + (noise_growth - 1)*i/(n_delays - 1))
        sd = sig_t*(1 + edge_gain*r_img**2)
        c = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((size, size)))*H))
        k = float(tt)
        clean[k] = img
        merged[k] = img + sd*c
        sd_maps[k] = sd
        var_maps[k] = sd**2
    return {'merged': merged, 'var_maps': var_maps, 'clean': clean, 'sd_maps': sd_maps, 'H': H,
            'time': t, 'var1d_true': var1d, 'beta_true': beta, 'D_true': D_cm2s, 'px_um': px_um,
            'center_true': (cy, cx)}
