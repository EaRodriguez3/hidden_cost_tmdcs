'''
Minimal copy of utils/strobe_compare_old.py (MultiChannel): only what tmdcs_full.py needs.
Contents: PX_CAMERA_UM, fit_common_D, read_magnification
'''
import os
import glob
import json
import numpy as np


PX_CAMERA_UM = 0.09   # 9 um (2x2 binned pixel) / 100x objective, divided by the optical magnification of the metadata


def read_magnification(folder):
    mags = set()
    for j in glob.glob(os.path.join(glob.escape(folder), '*metadata*.json')):
        with open(j) as fh:
            m = json.load(fh).get('Magnification')
        if m is not None:
            mags.add(m)
    if len(mags) != 1:
        raise ValueError(f'{folder}: need one magnification in the metadata .json, found {sorted(mags)}: set opt_mag')
    return mags.pop()


def fit_common_D(series, t_range):
    '''
    var = var0[series] + 2 D t with one D for all the series: generalised least squares with the covariances,
    error scaled by sqrt(chi2_red) if > 1. series = list of {'t', 'var', 'cov'}. Returns None if there are too few points.
    '''
    rows = []
    for i, s in enumerate(series):
        m = (s['t'] >= t_range[0]) & (s['t'] <= t_range[1])
        if m.sum() >= 2:      # a single point only fixes its own starting width
            rows.append((i, s['t'][m], s['var'][m], s['cov'][np.ix_(m, m)]))
    n, n_par = sum(len(r[1]) for r in rows), len(rows) + 1
    if not rows or n <= n_par:
        return None
    A, y, Ci = np.zeros((n, n_par)), np.concatenate([r[2] for r in rows]), np.zeros((n, n))
    j = 0
    for q, (i, t, v, C) in enumerate(rows):
        s = slice(j, j + len(t))
        A[s, 0], A[s, q + 1] = 2*t, 1.0
        Ci[s, s] = np.linalg.inv(C + 1e-9*np.diag(np.diag(C)))
        j += len(t)
    P = np.linalg.inv(A.T @ Ci @ A)
    p = P @ A.T @ Ci @ y
    r = y - A @ p
    chi2 = float(r @ Ci @ r)/(n - n_par)
    return {'D': p[0]*10, 'D_err': np.sqrt(P[0, 0]*max(chi2, 1.0))*10, 'chi2_red': chi2, 'n': n,
            'var0': {rows[q][0]: p[q + 1] for q in range(len(rows))}}   # um^2/ns x 10 = cm^2/s
