'''
Minimal copy of utils/strobe_eval_core.py (MultiChannel): only what tmdcs_full.py needs.
Contents: _border_mask, _moment_quantities, _noise_draws, _remove_static, border_baseline, border_noise, contrast_center, correlated_noise, crop_roi, detect_delay_sign, find_spot_and_polarity, fourier_shift_image, get_fourier_msd, get_moments, is_sums_format, load_scan, make_scans_negative, merge_loaded_scans, merge_scans_weighted, noise_autocorr, norm_key, radial_profile, reestimate_white_var, subtract_reference, swap_on_off
'''
import os
import warnings
import numpy as np
from scipy import ndimage
import matplotlib.pyplot as plt


def norm_key(k, decimals = 2):
    '''Delay keys come as str, np.float64, '1.0999999999999999', -0.0 ... -> clean python float.'''
    v = round(float(k), decimals)
    return 0.0 if v == 0 else v


def is_sums_format(data_dict):
    '''True if the file was written by the block-sum acquisition (new format).'''
    first = data_dict[next(iter(data_dict))]
    return isinstance(first, dict) and 'sum_on' in first


def crop_roi(img, ROI):
    '''ROI = [[x0, x1], [y0, y1]] (same convention as make_ROI). Works on (..., y, x) arrays.'''
    if ROI is None:
        return img
    return img[..., ROI[1][0]:ROI[1][1], ROI[0][0]:ROI[0][1]]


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


def border_noise(img, width = None):
    '''Robust per-pixel noise (1.4826 x MAD) of the outer frame, where there is no signal.
    Unlike the Laplacian estimate it is not inflated by the curvature of the signal.'''
    b = img[_border_mask(img.shape, width)]
    return 1.4826*np.median(np.abs(b - np.median(b)))


def load_scan(file, dark = None, ROI_pic = None, saturation_frac = 0.9, verbose = True):
    '''
    Load one measurement file (either format).

    Returns: scan = {delay(float): {'diff': 2D, 'var': 2D per-pixel variance of 'diff' or None,
                                    'sat': 2D bool mask or None}},
             fmt  = 'sums' or 'diff'

    New format: diff = (sum_ON - N*dark) / (sum_OFF - N*dark) - 1   (ratio of sums)
                var  = scatter of the per-block ratios / n_blocks
                sat  = pixels whose mean ON or OFF level is above saturation_frac * max_value
                       (saturated pixels are replaced by the local median, their variance inflated)
    '''
    raw = np.load(file, allow_pickle = True).item()
    name = os.path.basename(file)
    scan = {}

    if not is_sums_format(raw):
        for k, img in raw.items():
            scan[norm_key(k)] = {'diff': crop_roi(np.asarray(img, dtype = float), ROI_pic), 'var': None, 'sat': None}
        if verbose:
            print(f'{name}: old format (averaged differentials), {len(scan)} delays')
        return dict(sorted(scan.items())), 'diff'

    n_sat_total = 0
    for k, v in raw.items():
        sum_on = np.asarray(v['sum_on'], dtype = float)     # (n_blocks, y, x)
        sum_off = np.asarray(v['sum_off'], dtype = float)
        n = np.asarray(v['n_pairs'], dtype = float).reshape(-1, 1, 1)

        if dark is not None:
            d = crop_roi(np.asarray(dark['mean'], dtype = float), v['roi'])
            if d.shape != sum_on.shape[1:]:
                warnings.warn(f'{name}: dark frame shape {d.shape} does not match data {sum_on.shape[1:]}, '
                              'no dark subtraction (was the camera ROI changed?)')
                d = 0.0
        else:
            d = 0.0

        on_b = sum_on - n*d
        off_b = sum_off - n*d
        diff = on_b.sum(0) / off_b.sum(0) - 1

        if sum_on.shape[0] >= 2:
            diff_b = on_b / off_b - 1
            var = diff_b.var(axis = 0, ddof = 1) / sum_on.shape[0]
        else:
            var = None

        # saturation, from the raw (not dark-subtracted) mean levels of every block
        sat = None
        max_value = v.get('max_value', None)
        if max_value is not None:
            level = max(np.max(sum_on/n, axis = 0).max(), 0)  # just for the message
            sat = (np.max(sum_on/n, axis = 0) >= saturation_frac*max_value) | \
                  (np.max(sum_off/n, axis = 0) >= saturation_frac*max_value)
            if sat.any():
                n_sat_total += int(sat.sum())
                med = ndimage.median_filter(diff, size = 3)
                diff[sat] = med[sat]
                if var is not None:
                    var[sat] = 100*np.nanmedian(var)

        scan[norm_key(k)] = {'diff': crop_roi(diff, ROI_pic),
                             'var': crop_roi(var, ROI_pic) if var is not None else None,
                             'sat': crop_roi(sat, ROI_pic) if sat is not None else None}

    if verbose:
        nb = np.asarray(raw[next(iter(raw))]['n_pairs']).size
        msg = f'{name}: new format (block sums), {len(scan)} delays, {nb} blocks/delay'
        msg += ', dark subtracted' if dark is not None else ', NO dark subtraction'
        if n_sat_total:
            msg += f', WARNING {n_sat_total} saturated pixel-delays replaced'
        print(msg)
    return dict(sorted(scan.items())), 'sums'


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


def fourier_shift_image(img, shift):
    '''Sub-pixel shift without interpolation blur (would broaden the profile).'''
    return np.real(np.fft.ifft2(ndimage.fourier_shift(np.fft.fft2(img), shift)))


def detect_delay_sign(keys):
    '''
    The delay keys are stored with the sign of the acquisition script: old files use -delay, so the real
    (post-pump) delays are the NEGATIVE keys and the reference images sit at positive keys (e.g. -2.8 ... 0.2, 3.9).
    The sign is where MOST delays are: returns -1.0 if more keys are negative than positive (the keys must be
    flipped to get the pump-probe delay), else +1.0.
    '''
    k = np.asarray(list(keys), dtype = float)
    return -1.0 if (k < 0).sum() > (k > 0).sum() else 1.0


def _remove_static(images):
    '''
    {delay: 2D} of one scan minus the static pattern (sample edges, dust, offset), which does not change sign with
    the ON/OFF order: image - a*ref - b, with ref = image at the most negative (pre-pump) delay and a, b fitted per
    image. Without a pre-pump delay only the border mean is removed. Used to FIND the spot, not for the analysis.
    '''
    kr = min(images)
    if kr >= 0:
        return {k: v - border_baseline(v) for k, v in images.items()}, None
    ref = images[kr]
    A = np.vstack([ref.ravel(), np.ones(ref.size)]).T
    out = {}
    for k, v in images.items():
        if k != kr:
            c = np.linalg.lstsq(A, v.ravel(), rcond = None)[0]
            out[k] = v - c[0]*ref - c[1]
    return out, kr


def find_spot_and_polarity(scans, smooth = 1.0, search_frac = 0.35, max_jump = 12):
    '''
    Position of the pump spot and polarity of EVERY image of all the scans, when each image may be ON/OFF or OFF/ON.
      1. static pattern removed (_remove_static)
      2. template = clearest spot of all the scans (smoothed, disk around its contrast centre, zero mean), with the
         sign of its CENTRE. One template for all the scans: ring-like spots are judged the same way in every file.
      3. position in each scan = maximum of the sum over the delays of (correlation with the template)^2: independent
         of the signs, uses all the delays. Searched within +-search_frac of the image around its middle.
         With >= 3 scans, one that is > max_jump px away from the median position is searched again near it.
      4. each scan gets its own template (sign-aligned sum of its images); amplitude of every image = projection on it
    Returns list (one per scan) of {'center': (cy, cx), 'amplitude': {delay: a}, 'snr': {delay: snr}}
            a > 0 = POSITIVE contrast at the centre of the spot (1 = typical of the scan)
    '''
    from scipy.signal import fftconvolve
    corr = lambda img, T: fftconvolve(img, T[::-1, ::-1], mode = 'same')
    raw = [{k: d['diff'] - border_baseline(d['diff']) for k, d in s['data'].items()} for s in scans]
    cleaned = [_remove_static(r) for r in raw]

    def box(shape):
        H, W = shape
        yy, xx = np.indices(shape)
        return (np.abs(yy - H/2) <= search_frac*H) & (np.abs(xx - W/2) <= search_frac*W)

    # clearest spot of all
    best = (-1, None)
    for c, _ in cleaned:
        for img in c.values():
            g = ndimage.gaussian_filter(img, 1.5)
            q = np.abs(g[box(g.shape)]).max()/max(border_noise(g), 1e-30)
            if q > best[0]:
                best = (q, img)
    img = best[1]
    (cy, cx), sgn = contrast_center(img, search_frac = search_frac)
    g = ndimage.gaussian_filter(img, smooth)
    H, W = g.shape
    yy, xx = np.indices(g.shape)
    r = np.hypot(yy - cy, xx - cx)
    a = sgn*ndimage.gaussian_filter(img, 1.5)
    r_half = np.sqrt(((a >= 0.5*a[box(a.shape)].max()) & (r < 0.25*min(H, W))).sum()/np.pi)
    r_win = min(max(5.0, 3*r_half), 0.2*min(H, W))
    h = int(np.ceil(r_win))
    iy, ix = int(round(cy)), int(round(cx))
    if g[r <= 2].mean() < 0:
        g = -g                                              # positive centre
    dy, dx = np.mgrid[-h:h + 1, -h:h + 1]
    disk = np.hypot(dy, dx) <= r_win
    def cut(im, y, x):
        t = np.pad(im, h)[y:y + 2*h + 1, x:x + 2*h + 1]
        t = np.where(disk, t - t[disk].mean(), 0.0)         # zero mean: insensitive to offsets / broad background
        return t/np.sqrt((t**2).sum())
    T0 = cut(g, iy, ix)

    all_maps, scores, pos = [], [], []
    for c, _ in cleaned:
        maps = {k: corr(v, T0) for k, v in c.items()}
        score = sum((m/max(1.4826*np.median(np.abs(m - np.median(m))), 1e-30))**2 for m in maps.values())
        all_maps.append(maps)
        scores.append(score)
        pos.append(np.unravel_index(np.argmax(np.where(box(score.shape), score, -np.inf)), score.shape))
    # a file far from where most of the others have the spot has locked on something else (sample edge)
    med = np.median(pos, axis = 0)
    for i, score in enumerate(scores):
        if len(pos) >= 3 and np.hypot(*(np.array(pos[i]) - med)) > max_jump:
            yy, xx = np.indices(score.shape)
            near = np.hypot(yy - med[0], xx - med[1]) <= max_jump
            new = np.unravel_index(np.argmax(np.where(near, score, -np.inf)), score.shape)
            print(f"WARNING {scans[i]['file']}: strongest structure at (y, x) = {tuple(int(v) for v in pos[i])}, far from the spot of "
                  f"the other files; using {tuple(int(v) for v in new)} instead. If the spot really moved, analyse it separately.")
            pos[i] = new

    out = []
    for r0, (c, kr), maps, score, (py, px) in zip(raw, cleaned, all_maps, scores, pos):
        frac = []
        for ax in (0, 1):
            e = np.eye(2, dtype = int)[ax]
            lo, hi = (py - e[0], px - e[1]), (py + e[0], px + e[1])
            if min(lo) < 0 or hi[0] >= score.shape[0] or hi[1] >= score.shape[1]:
                frac.append(0.0)
                continue
            den = score[lo] - 2*score[py, px] + score[hi]
            frac.append(float(np.clip(0.5*(score[lo] - score[hi])/den, -0.5, 0.5)) if den < 0 else 0.0)
        # template of this scan: its own spot shape, sign-aligned with the common template
        # (leaving out the image that is being judged: its own noise must not vote for it)
        signed = {k: np.sign(maps[k][py, px])*v for k, v in c.items()}
        agg = sum(signed.values())
        yy, xx = np.indices(score.shape)
        far = np.hypot(yy - py, xx - px) > 2*r_win
        amp, snr = {}, {}
        for k, v in r0.items():
            T = T0 if len(signed) < 3 else cut(ndimage.gaussian_filter(agg - signed.get(k, 0.0), smooth), py, px)
            m = corr(v, T)
            n = corr(c[k], T) if k in c else m                # noise: without the static structure
            noise = 1.4826*np.median(np.abs(n[far] - np.median(n[far])))
            amp[k], snr[k] = float(m[py, px]), float(abs(m[py, px])/max(noise, 1e-30))
        scale = max(np.median(np.abs(list(amp.values()))), 1e-30)
        out.append({'center': (py + cy - iy + frac[0], px + cx - ix + frac[1]),
                    'amplitude': {k: x/scale for k, x in amp.items()}, 'snr': snr})
    return out


def swap_on_off(diff, var = None):
    '''Differential with ON and OFF exchanged: ON/OFF - 1 -> OFF/ON - 1 = 1/(1 + diff) - 1 (+ its variance).'''
    return 1/(1 + diff) - 1, None if var is None else var/(1 + diff)**4


def make_scans_negative(scans, override = None, min_snr = 3.0, plot = True):
    '''
    Old data without ON/OFF identification: every delay may have been stored as OFF/ON - 1. Every image with
    POSITIVE contrast gets ON and OFF exchanged (swap_on_off), so that all images are negative BEFORE averaging.
    Done image by image: in the old data the order is random for every delay of every file.
      override : {(position in scans, delay): True (swap) / False (do not swap)} to decide by hand
      min_snr  : images below this are still made negative, but listed as uncertain (their sign is
                 close to a coin toss: forcing noise to be negative leaves a small negative bias)
    Negative = negative at the CENTRE of the spot. The spot position is stored in s['center'] (used by the merge).
    Changes scans in place. Returns {file: {'swapped': [delays], 'uncertain': [delays], 'amplitude', 'snr', 'center'}}
    '''
    override = override or {}
    info = {}
    found = find_spot_and_polarity(scans)
    for i, (s, q) in enumerate(zip(scans, found)):
        s['center'] = q['center']
        pol = {k: (q['amplitude'][k], q['snr'][k]) for k in s['data']}
        unknown = [k for j, k in override if j == i and norm_key(k) not in pol]
        if unknown:
            raise KeyError(f"swap override: delays {unknown} are not in {s['file']} (delays: {list(pol)})")
        ov = {norm_key(k): v for (j, k), v in override.items() if j == i}
        swapped, uncertain = [], []
        for k, d in s['data'].items():
            amp, snr = pol[k]
            if ov.get(k, amp > 0):
                d['diff'], d['var'] = swap_on_off(d['diff'], d['var'])
                swapped.append(k)
            if snr < min_snr and k not in ov:
                uncertain.append(k)
        info[s['file']] = {'swapped': swapped, 'uncertain': uncertain, 'center': q['center'],
                           'amplitude': {k: v[0] for k, v in pol.items()}, 'snr': {k: v[1] for k, v in pol.items()}}
        print(f"{s['file']}: ON/OFF swapped for {len(swapped)} of {len(pol)} delays {swapped}"
              + (f' | UNCERTAIN sign (S/N < {min_snr:g}): {uncertain}' if uncertain else ''))
    if plot:
        fig, axs = plt.subplots(1, len(scans), figsize = (3.6*len(scans), 3.2), squeeze = False, sharey = True)
        for ax, s in zip(axs[0], scans):
            q = info[s['file']]
            ks = list(q['amplitude'])
            a = np.array([q['amplitude'][k] for k in ks])
            sw = np.isin(ks, q['swapped'])
            un = np.isin(ks, q['uncertain'])
            ax.plot(ks, a, 'o', color = 'tab:red', mfc = 'none', label = 'as stored')
            ax.plot(ks, np.where(sw, -a, a), '.', color = 'k', label = 'after the swap')
            if un.any():
                ax.plot(np.array(ks)[un], a[un], 'x', color = 'tab:orange', ms = 10, label = 'uncertain')
            ax.axhline(0, color = 'gray', lw = 0.5)
            ax.set_xlabel('delay')
            ax.set_title(s['file'][-28:], fontsize = 8)
        axs[0, 0].set_ylabel('contrast (relative)')
        axs[0, 0].legend(fontsize = 7)
        plt.tight_layout()
        plt.show()
    return info


def merge_scans_weighted(path, arraySelection, ROI_pic = None, dark = None, align = True,
                         smooth_sigma = None, saturation_frac = 0.9, time_offsets = None, plot = True, delay_sign = 'auto',
                         center_delay = None, edge_cut = 1, make_negative = True, swap_override = None):
    '''
    Load the selected files (any mix of formats), baseline-correct, align on the contrast centre,
    crop to a common size and average with inverse-variance weights.

    smooth_sigma: Gaussian filter sigma in px applied to the merged images (None/0 = no filter).
                  Its broadening is known exactly (+sigma^2 per axis) and get_moments() removes it.
    time_offsets: {file index in path: offset in ns} added to the delays of that file before
                  merging, e.g. {1: +0.1} for a file whose delays were stored 0.1 ns too early.
                  (Applied to the keys as stored, i.e. before any flip_delay_sign.)

    delay_sign:   'auto' (default) = every scan is flipped (key -> -key) when most of its keys are negative,
                  i.e. the delay sign convention is detected from where most delays are (detect_delay_sign),
                  per scan, so scans stored with either convention can be mixed. +1 / -1 forces the same
                  sign on all scans ('keep' = no flip). After this the merged keys are the pump-probe delay,
                  so the `oposite_` flip in the notebook is no longer needed.

    make_negative: True (default) = every image with positive contrast gets ON and OFF exchanged before averaging
                  (make_scans_negative; needed for data without ON/OFF identification). False = trust the stored
                  signs: use it when the contrast REALLY changes sign with the delay (e.g. heat vs carriers).
    swap_override: {(file index in path, delay): True / False} = swap / do not swap that image, by hand.

    Returns merged {delay: 2D}, var_maps {delay: 2D per-pixel variance (unsmoothed)}, info dict
    '''
    time_offsets = time_offsets or {}
    scans = []
    flipped = []
    for i in arraySelection:
        scan, fmt = load_scan(path[i], dark = dark, ROI_pic = ROI_pic, saturation_frac = saturation_frac)
        if time_offsets.get(i, 0):
            scan = {norm_key(k + time_offsets[i]): v for k, v in scan.items()}
            print(f'{os.path.basename(path[i])}: delays shifted by {time_offsets[i]:+} ns')
        if delay_sign == 'auto':
            sgn = detect_delay_sign(scan.keys())
        elif delay_sign == 'keep':
            sgn = 1.0
        else:
            sgn = float(delay_sign)
        if sgn < 0:
            scan = dict(sorted({norm_key(-k): v for k, v in scan.items()}.items()))
            print(f'{os.path.basename(path[i])}: delay keys flipped (most keys were negative)')
        flipped.append(sgn < 0)
        scans.append({'file': os.path.basename(path[i]), 'fmt': fmt, 'data': scan})

    swap_info = None
    if make_negative:
        sel = list(arraySelection)
        not_selected = [k for k in (swap_override or {}) if k[0] not in sel]
        if not_selected:
            raise KeyError(f'swap_override: files {not_selected} are not in arraySelection {sel}')
        swap_info = make_scans_negative(scans, {(sel.index(i), k): v for (i, k), v in (swap_override or {}).items()},
                                        plot = plot)

    merged, var_maps, info = merge_loaded_scans(scans, align = align, smooth_sigma = smooth_sigma, plot = plot,
                                                center_delay = center_delay, edge_cut = edge_cut)
    info.update({'dark': None if dark is None else dark.get('path'), 'time_offsets': time_offsets,
                 'delay_flipped': flipped, 'swap': swap_info})
    return merged, var_maps, info


def merge_loaded_scans(scans, align = True, smooth_sigma = None, plot = True, center_delay = None, edge_cut = 1):
    '''
    Merging part of merge_scans_weighted, for scans that are already loaded (from .npy files or from
    the zarr stores, see utils/strobe_eval_zarr.py):
        scans = [{'file': name, 'fmt': format, 'data': {delay: {'diff': 2D, 'var': 2D or None, 'sat': ...}}}]
    with the delay keys already final (time offsets / sign flips applied).
    Baseline (border mean) removed per image, missing variance maps replaced by a white-noise estimate,
    sub-pixel alignment on the contrast centre + common crop, inverse-variance weighted average.
    Delays present in only some scans are kept (they are simply averaged over fewer scans).
    center_delay: None = centre of each scan from the weighted mean of its delays >= 0 (old behaviour);
                  a delay (e.g. 0.0) = centre from the image of each scan at the delay CLOSEST to it.
                  Not used for scans with a 'center' entry (set by make_scans_negative from all the delays).
    edge_cut    : pixels removed at every edge of the common crop on top of the region all scans share:
                  the sub-pixel shift wraps (Fourier) / extrapolates (variance) the outermost pixels.
    Returns merged {delay: 2D}, var_maps {delay: 2D}, info dict
    '''
    for s in scans:
        for k, d in s['data'].items():
            d['diff'] = d['diff'] - border_baseline(d['diff'])   # remove offset per image
            if d['var'] is None:                                    # old format: white-noise estimate
                d['var'] = np.full(d['diff'].shape, border_noise(d['diff'])**2)

    # --- alignment ---------------------------------------------------------------------------
    centers, center_keys, center_imgs = [], [], []
    if align:
        for s in scans:
            if center_delay is not None:
                kc = min(s['data'], key = lambda k: abs(k - center_delay))
                img_c = s['data'][kc]['diff']
            else:
                kc = None
                ks = [k for k in s['data'] if k >= 0] or list(s['data'])
                w = [1/max(np.median(s["data"][k]["var"]), 1e-30) for k in ks]
                img_c = np.average([s['data'][k]['diff'] for k in ks], axis = 0, weights = w)
            # old data: the swap step already located the spot (all delays, static structures removed)
            c = s['center'] if 'center' in s else contrast_center(img_c)[0]
            centers.append(c)
            center_keys.append(kc)
            center_imgs.append(img_c)
        # common half size: largest square around the centre that is inside EVERY scan, minus edge_cut
        h = int(min(min(round(cy), round(cx), shp[0]-1-round(cy), shp[1]-1-round(cx))
                    for (cy, cx), shp in zip(centers, [next(iter(s['data'].values()))['diff'].shape for s in scans])))
        h -= int(edge_cut)
        if h < 3:
            raise ValueError(f'Common crop too small ({2*h+1} px): the contrast centres are too close to the image '
                             f'edge {centers}. Check the centring delay / ROI_pic.')
        for s, (cy, cx) in zip(scans, centers):
            sh = (round(cy) - cy, round(cx) - cx)
            ys = slice(int(round(cy)) - h, int(round(cy)) + h + 1)
            xs = slice(int(round(cx)) - h, int(round(cx)) + h + 1)
            for k, d in s['data'].items():
                d['diff'] = fourier_shift_image(d['diff'], sh)[ys, xs]
                d['var'] = ndimage.shift(d['var'], sh, order = 1, mode = 'nearest')[ys, xs]
        for s, (cy, cx), kc in zip(scans, centers, center_keys):
            print(f"{s['file']}: centre (y, x) = ({cy:.2f}, {cx:.2f}) px"
                  + (' (from all delays, ON/OFF swap step)' if 'center' in s else
                     f' (from delay {kc})' if kc is not None else ' (from the mean of all delays >= 0)'))
        print(f'All scans cropped to {2*h+1} x {2*h+1} px, contrast centre at ({h}, {h}); '
              f'pixels outside (and {edge_cut} px at the edges) discarded')
        if plot:
            fig, axs = plt.subplots(1, len(scans), figsize = (3.2*len(scans), 3.4), squeeze = False)
            for ax, s, img_c, (cy, cx), kc in zip(axs[0], scans, center_imgs, centers, center_keys):
                lim = np.percentile(np.abs(img_c), 99.5)
                ax.imshow(img_c, cmap = 'gray', vmin = -lim, vmax = lim)
                ax.plot(cx, cy, 'r+', ms = 12)
                ax.add_patch(plt.Rectangle((round(cx) - h - 0.5, round(cy) - h - 0.5), 2*h + 1, 2*h + 1,
                                           edgecolor = 'r', facecolor = 'none', lw = 1.5))
                ax.set_title(f"{s['file'][:24]}\n{'shown: delay ' + str(kc) if kc is not None else 'shown: mean'}", fontsize = 8)
                ax.axis('off')
            fig.suptitle('alignment: contrast centre (+) and the region kept (box)', fontsize = 10)
            plt.tight_layout()
            plt.show()
    else:
        shapes = {next(iter(s['data'].values()))['diff'].shape for s in scans}
        if len(shapes) > 1:
            raise ValueError(f'Scans have different sizes {shapes}: use align = True')

    # --- weighted average -----------------------------------------------------------------------
    all_keys = sorted(set().union(*[s['data'].keys() for s in scans]))
    merged, var_maps, weights = {}, {}, {}
    for k in all_keys:
        imgs, vars_, ws = [], [], []
        for s in scans:
            if k in s['data']:
                imgs.append(s['data'][k]['diff'])
                vars_.append(s['data'][k]['var'])
                ws.append(1/max(np.median(s["data"][k]["var"]), 1e-30))
        ws = np.array(ws)
        merged[k] = np.tensordot(ws, np.array(imgs), axes = 1) / ws.sum()
        var_maps[k] = np.tensordot(ws**2, np.array(vars_), axes = 1) / ws.sum()**2
        weights[k] = ws / ws.sum()

    # spatial correlation of the noise, measured on the (signal-free) border of the unsmoothed images
    noise_kernel = noise_autocorr([merged[k] for k in all_keys])
    print(f'Noise correlation with nearest neighbours: x {noise_kernel[3, 4]:.2f}, y {noise_kernel[4, 3]:.2f} '
          f'(0 = white). Errors account for it via info["noise_kernel"].')

    if smooth_sigma:
        for k in all_keys:
            merged[k] = ndimage.gaussian_filter(merged[k], smooth_sigma)

    if len(scans) > 1:
        print('Relative weight of each scan per delay:')
        for k in all_keys:
            print(f'  {k:6.2f} ns: ' + ', '.join(f'{w:.2f}' for w in weights[k]))

    info = {'files': [s['file'] for s in scans], 'formats': [s['fmt'] for s in scans],
            'scan_centers': centers, 'center_keys': center_keys, 'center_delay': center_delay,
            'edge_cut': edge_cut, 'aligned': align, 'smooth_sigma': smooth_sigma or 0.0,
            'weights': weights, 'noise_kernel': noise_kernel}

    if plot:
        keys = list(merged)
        ncol = 5
        nrow = int(np.ceil(len(keys)/ncol))
        fig, axs = plt.subplots(nrow, ncol, figsize = (3*ncol, 3*nrow), squeeze = False)
        for ax in axs.flat:
            ax.axis('off')
        for ax, k in zip(axs.flat, keys):
            ax.imshow(merged[k], cmap = 'gray')
            ax.set_title(f'{k} ns', fontsize = 11)
        plt.tight_layout()
        plt.show()

    return merged, var_maps, info


def subtract_reference(merged, var_maps, ref_key):
    '''
    Subtract the image at a delay before time zero (pump-independent background, long-lived signal
    from the previous pulse, residual offsets) from every delay. Variances add.
    The reference itself is removed from the returned dicts.
    '''
    ref, ref_var = merged[ref_key], var_maps[ref_key]
    out = {k: v - ref for k, v in merged.items() if k != ref_key}
    out_var = {k: v + ref_var for k, v in var_maps.items() if k != ref_key}
    print(f'Subtracted reference delay {ref_key} ns from all images')
    return out, out_var


def reestimate_white_var(images):
    '''
    Old-format data only (no block sums -> no measured variance maps): per-image white-noise variance
    from the border of the images actually analysed. Call it AFTER subtract_reference: before, the
    static background structure in the border is counted as noise.
    '''
    return {k: np.full(img.shape, border_noise(img)**2) for k, img in images.items()}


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


def _noise_draws(n_mc, shape, var_map, kernel, rng, win):
    '''(n_mc, n_win) noise realisations with per-pixel variance var_map and correlation kernel.'''
    if kernel is None:
        unit = rng.standard_normal((n_mc,) + tuple(shape))
    else:
        unit = correlated_noise(n_mc, shape, kernel, rng)
    return (unit*np.sqrt(var_map)).reshape(n_mc, -1)[:, win]


def get_fourier_msd(merged, var_maps, px_um, ref_key = None, center = None, r_window_px = None,
                    r_bg_px = None, rel_threshold = 0.1, snr_min = 3.0, n_k = 20, fit_quartic = False,
                    noise_kernel = None, n_mc = 300, seed = 0, plot = True):
    '''
    Variance GROWTH without any assumption on the shape of the population.  (RECOMMENDED for D)

    For linear transport the population at time t is the population at t_ref convolved with the
    propagator, so in Fourier space (angle averaged, Hankel transform about the contrast centre)

        ln[ I(k,t) / I(k,t_ref) ] = ln[N(t)/N(t_ref)] - dvar(t) k^2 / 2  (+ dkappa4 k^4 / 24 ...)

    The initial shape cancels exactly. For Fickian diffusion the propagator is Gaussian and the
    relation is exactly linear in k^2 (fit_quartic = False). Since cumulants add, dvar(t) is exactly
    the growth of the true variance:  dvar = var(t) - var(t_ref) = 2 D (t - t_ref)  (1D variance).
    fit_quartic = True also fits the k^4 term (propagator kurtosis = non-Fickian transport).
    A Gaussian filter applied to all images cancels exactly in the ratio.

    k range: 0 .. k where I(k, t_ref)/I(0, t_ref) = rel_threshold, and only k where both spectra
    have SNR > snr_min.  ref_key: default = the positive delay with the highest SNR of I(0).
    Errors: Monte Carlo (both images perturbed with their variance maps).

    Returns dict: time, dvar1d, dvar1d_err (1D variance growth, um^2), dvar2d (= 2 dvar1d), ref_key,
                  dkappa4 (if fit_quartic), intensity = I(k=0) ...
    The reference delay itself gets NaN (it is the zero by construction, the MSD fit has a free
    intercept anyway).
    '''
    from scipy.special import j0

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
    r_window_px = 0.95*h if r_window_px is None else r_window_px
    r_bg_px = 0.85*h if r_bg_px is None else r_bg_px
    yy, xx = np.indices((H, W))
    r_px = np.hypot(yy - cy, xx - cx).ravel()
    win, bg = r_px <= r_window_px, r_px >= r_bg_px
    r_um = r_px[win]*px_um
    rng = np.random.default_rng(seed)

    Is = np.array([sign*(im.ravel()[win] - im.ravel()[bg].mean()) for im in imgs])
    Vs = np.array([v.ravel()[win] for v in vars_])
    snr0 = Is.sum(1)/np.sqrt(Vs.sum(1))
    if ref_key is None:
        cand = np.where(pos)[0]
        i_ref = int(cand[np.argmax(snr0[cand])])
    else:
        i_ref = keys.index(ref_key)

    k_test = np.linspace(0, np.pi/px_um, 300)
    F_test = j0(np.outer(k_test, r_um)) @ Is[i_ref]
    below = np.nonzero(F_test/F_test[0] < rel_threshold)[0]
    k_max = k_test[below[0]] if below.size else k_test[-1]
    k = np.linspace(0, k_max, n_k)
    J = j0(np.outer(k, r_um))                   # (n_k, Npix)
    F = Is @ J.T                                # (n_t, n_k)
    # noise of every spectrum (Monte Carlo, includes the spatial correlation of the noise)
    Fnoise = np.array([_noise_draws(n_mc, (H, W), v, noise_kernel, rng, win) @ J.T for v in vars_])
    F_err = Fnoise.std(axis = 1)                # (n_t, n_k)

    n_min = 4 if fit_quartic else 3

    def fit(a, b, ea, eb, n_iter = 4):
        '''
        Iteratively reweighted fit of ln(a/b) vs k^2. The k points used and the weights come from
        the MODEL prediction of a (not from the noisy a itself): selecting / weighting on the noisy
        values favours upward fluctuations and biases D low. The second-order bias of the log,
        E[ln a] = ln a - ea^2 / (2 a^2), is corrected as well.
        '''
        sel = (a > snr_min*ea) & (b > snr_min*eb)
        a_pred = np.where(a > 0, a, np.nan)
        c = None
        for _ in range(n_iter):
            ok = sel & (a > 0) & (b > 0)
            if ok.sum() < n_min:
                return np.nan, np.nan, ok
            kk = k[ok]
            y = np.log(a[ok]) - np.log(b[ok]) + 0.5*(ea[ok]/a_pred[ok])**2 - 0.5*(eb[ok]/b[ok])**2
            w = 1/np.sqrt((ea[ok]/a_pred[ok])**2 + (eb[ok]/b[ok])**2)
            A = np.vstack([np.ones_like(kk), kk**2] + ([kk**4] if fit_quartic else [])).T
            c = np.linalg.lstsq(A*w[:, None], y*w, rcond = None)[0]
            poly = c[0] + c[1]*k**2 + (c[2]*k**4 if fit_quartic else 0)
            a_pred = b*np.exp(poly)
            sel = (a_pred > snr_min*ea) & (b > snr_min*eb)
        return -2*c[1], (24*c[2] if fit_quartic else np.nan), ok

    out = {n: [] for n in ['dvar1d', 'dvar1d_err', 'dkappa4', 'dkappa4_err', 'k_max_used']}
    Fref_mc = F[i_ref] + Fnoise[i_ref]
    mc_dvar = np.full((len(t), n_mc), np.nan)  # joint MC samples -> covariance between delays
    for i in range(len(t)):
        if i == i_ref:
            dv = np.nan
        else:
            dv, dk4, ok = fit(F[i], F[i_ref], F_err[i], F_err[i_ref])
        if not np.isfinite(dv):
            for n in out:
                out[n].append(np.nan)
            continue
        Fi_mc = F[i] + Fnoise[i]
        dvs, dk4s = [], []
        for j, (a, b) in enumerate(zip(Fi_mc, Fref_mc)):
            r = fit(a, b, F_err[i], F_err[i_ref])
            mc_dvar[i, j] = r[0]
            if np.isfinite(r[0]):
                dvs.append(r[0])
                dk4s.append(r[1])
        out['dvar1d'].append(dv)
        out['dvar1d_err'].append(np.std(dvs))
        out['dkappa4'].append(dk4)
        out['dkappa4_err'].append(np.std(dk4s) if fit_quartic else np.nan)
        out['k_max_used'].append(k[ok].max())

    res = {n: np.array(v, dtype = float) for n, v in out.items()}
    res['dvar2d'] = 2*res['dvar1d']
    res['dvar2d_err'] = 2*res['dvar1d_err']
    # covariance between delays: all dvar share the same reference image, so their errors are
    # correlated. fit_msd(..., cov = ...) uses it (GLS); ignoring it misjudges the D error.
    rows = np.isfinite(res['dvar1d'])
    cols = np.all(np.isfinite(mc_dvar[rows]), axis = 0)
    cov = np.full((len(t), len(t)), np.nan)
    if rows.sum() >= 2 and cols.sum() > rows.sum():
        cov[np.ix_(rows, rows)] = np.cov(mc_dvar[rows][:, cols])
    res['dvar1d_cov'] = cov
    res['dvar2d_cov'] = 4*cov
    res['time'] = t
    res['ref_key'] = keys[i_ref]
    res['intensity'] = F[:, 0]*px_um**2
    res['intensity_err'] = F_err[:, 0]*px_um**2
    res['center_px'] = (cy, cx)
    res['sign'] = sign
    res['k'] = k
    res['spectra'] = F
    res['spectra_err'] = F_err

    if plot:
        fig, ax = plt.subplots(1, 2, figsize = (10, 4))
        cols = plt.get_cmap('magma')(np.linspace(0, 0.85, len(t)))
        for i, (c, tt) in enumerate(zip(cols, t)):
            ok = (F[i] > snr_min*F_err[i]) & (F[i_ref] > snr_min*F_err[i_ref])
            if i == i_ref or ok.sum() < 2:
                continue
            ax[0].plot(k[ok]**2, np.log(F[i, ok]/F[i_ref, ok]) - np.log(F[i, 0]/F[i_ref, 0]), 'o-', ms = 3,
                       color = c, label = f'{tt} ns')
        ax[0].set_xlabel(r'$k^2$ ($\mu m^{-2}$)')
        ax[0].set_ylabel(r'ln[$\tilde I(k,t)/\tilde I(k,t_{ref})$] - offset')
        ax[0].set_title(f'ref = {keys[i_ref]} ns; straight lines = Fickian')
        ax[0].legend(fontsize = 7, ncol = 2)
        ax[1].errorbar(t, res['intensity'], res['intensity_err'], fmt = 'o', color = 'k')
        ax[1].set_xlabel('Time (ns)')
        ax[1].set_ylabel(r'Integrated contrast ($\mu m^2$)')
        plt.tight_layout()
        plt.show()
    return res
