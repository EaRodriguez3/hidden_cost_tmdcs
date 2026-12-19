'''
Sanity check: our three variance methods vs the Tisdale-lab toolkit (Sheehan & Tisdale, arXiv:2610.23756,
github.com/tisdalelab/transient_microscopy_reciprocal_space_analysis_toolkit, python `analysis_loop`).

Pure diffusion (D = 1 cm2/s, sigma0^2 = 0.36 um^2) from two starting shapes:
  'gaussian'  beta = 2    (EK 0 at every delay)
  'pointed'   beta = 0.85 (EK 3 at 0 ns, kappa4 constant -> EK 0.75 at 1.8 ns): the v3 main signal
on a uniform 0.1 ns grid (0 - 1.8 ns; the toolkit assumes uniform time steps), peak SNR 1000 / 30 / 5.5, 20 images.

Every noisy image is analysed by both:
  ours    the 2D image (run_methods: Fourier k^4, azimuthal, 2D moments), D from a line through var1d(t)
  theirs  analysis_loop(geometry='cylindrical') on the azimuthal average of the same image (same centre, same
          baseline), mirrored to +-r on the pixel grid: their Hankel fit, numerical integration 1D (= mirrored-profile
          variance, like our azimuthal) and 2D (r-weighted radial moment), Gaussian fit; D from their MSD(t) line.
Needs the toolkit on the path (tisdale_reciprocal_toolkit.pth in site-packages).
Output: data/synthetic_test/tisdale_compare.csv (one row per image and method) + a printed table.
'''
import contextlib
import io
import os
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import utils.utils_synthetic_variances as usv
from utils.strobe_eval_v3 import radial_profile

OUT_CSV = os.path.join(ROOT, 'data', 'synthetic_test', 'tisdale_compare.csv')
T_UNI = np.round(np.arange(0, 1.8001, 0.1), 3)
D_TRUE = 1.0                                     # cm2/s
SHAPES = {'gaussian': 2.0, 'pointed': usv.BETA0}
SNRS = (1000, 30, 5.5)
N_IMAGES = 20
THEIRS = {0: 'gauss fit', 3: 'num int 1D', 4: 'num int 2D', 6: 'Hankel fit'}    # rows of their msds / diffs


def frames(beta):
    '''Pure diffusion of a generalised Gaussian (var0 = VAR0) on the uniform grid, peak A, 161 px.'''
    img0 = usv.gen_gauss(usv.r_grid(), usv.VAR0, beta)
    k = 2*np.pi*np.fft.fftfreq(usv.SIZE, d = usv.PX_UM)
    K2 = k[:, None]**2 + k[None, :]**2
    F0 = np.fft.fft2(img0)
    out = {}
    for t in T_UNI:
        f = np.real(np.fft.ifft2(F0*np.exp(-K2*(D_TRUE/10)*t)))
        out[float(t)] = usv.A_PEAK*f/f.max()
    return out


def mirrored_profiles(merged, center, sign):
    '''Azimuthal average about `center` (baseline = mean beyond 0.85 h, as ours), interpolated to integer radii and
    mirrored: (rawdata [Nx x Nt], x in nm). Positive signal.'''
    H = merged[T_UNI[0]].shape[0]
    cy, cx = center
    h = min(cy, cx, H - 1 - cy, H - 1 - cx)
    yy, xx = np.indices((H, H))
    bg = np.hypot(yy - cy, xx - cx) >= 0.85*h
    R = int(np.floor(0.95*h))
    ri = np.arange(R + 1)
    cols = []
    for t in T_UNI:
        img = sign*(merged[float(t)] - merged[float(t)][bg].mean())
        r, p, _ = radial_profile(img, center, r_max_px = R + 1)
        pi = np.interp(ri, r, p)
        cols.append(np.concatenate([pi[:0:-1], pi]))
    x_nm = np.arange(-R, R + 1)*usv.PX_UM*1e3
    return np.array(cols).T, x_nm


def d_line(t, v):
    ok = np.isfinite(v)
    return 10*np.polyfit(t[ok], v[ok], 1)[0]/2 if ok.sum() >= 3 else np.nan


def one(shape, snr, i):
    from analysis_loop import analysis_loop
    warnings.simplefilter('ignore')
    rng = np.random.default_rng(300000 + 1000*list(SHAPES).index(shape) + 100*SNRS.index(snr) + i)
    sig = FRAMES[shape]
    merged = {t: v + usv.gaussian_noise(usv.sigma_of_snr(snr), rng) for t, v in sig.items()}
    var_maps, kernel = usv.estimate_noise(merged)
    est, center = usv.run_methods(merged, var_maps, kernel)
    rows = []
    v_true = usv.VAR0 + 2*(D_TRUE/10)*T_UNI
    for m, v in est.items():
        rows.append({'shape': shape, 'snr': snr, 'image': i, 'who': 'ours', 'method': m,
                     'D': d_line(T_UNI, v), **{f'dvar_{t:g}': v[j] - v[0] for j, t in enumerate(T_UNI)}})
    sign = -1 if usv.A_PEAK < 0 else 1
    raw, x_nm = mirrored_profiles(merged, center, sign)
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        try:
            diffs, _, msds = analysis_loop(raw, x_nm, T_UNI, T_UNI[-1] + 0.05, outfilepath = tmp,
                                           geometry = 'cylindrical', background_subtract = False, profile_center = 0)
        except Exception as err:                                    # noqa: BLE001, report and go on
            diffs, msds = np.full((7, 1), np.nan), np.full((7, len(T_UNI)), np.nan)
            print(f'toolkit failed: {shape} SNR {snr} image {i}: {err!r}', file = sys.stderr)
    for row, name in THEIRS.items():
        dv = msds[row]/1e6                                          # nm^2 -> um^2, zero at t = 0
        rows.append({'shape': shape, 'snr': snr, 'image': i, 'who': 'theirs', 'method': name,
                     'D': float(diffs[row, 0]), **{f'dvar_{t:g}': dv[j] for j, t in enumerate(T_UNI)}})
    return rows


FRAMES = {s: frames(b) for s, b in SHAPES.items()}

if __name__ == '__main__':
    from joblib import Parallel, delayed
    jobs = [(s, snr, i) for s in SHAPES for snr in SNRS for i in range(N_IMAGES)]
    res = Parallel(n_jobs = 12)(delayed(one)(*j) for j in jobs)
    df = pd.DataFrame([r for rows in res for r in rows])
    df.to_csv(OUT_CSV, index = False)
    pd.set_option('display.width', 160)
    g = df.groupby(['shape', 'snr', 'who', 'method'])['D']
    tab = pd.DataFrame({'D mean': g.mean(), 'D sd': g.std(), 'n': g.count()}).round(3)
    print(f'true D = {D_TRUE} cm2/s; dVar(1.8 ns) true = {2*D_TRUE/10*1.8:.3f} um2')
    print(tab.to_string())
