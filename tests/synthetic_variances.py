# %% 1. Imports, settings, sweep
'''
Synthetic test v3 of the three variance estimators (Fourier, azimuthal, 2D moments).
Plan and choices: tests/PLAN_synthetic_variances_v3.md. Model: utils/utils_synthetic_variances.py.
Main signal: pure diffusion of a pointed spot (EK 3 -> 0.75); second signal: trap-limited transport (cells 12-13).

  1  settings + sweeps (or load the saved runs)
  2  real vs synthetic images                  -> a_synthetic_image
  3  variance vs delay (fixed SNR)             -> b_variance_vs_time
  4  |relative error| (%) vs SNR               -> c_err_methods            (+ extra_ signed relative error)
  5  dBIC vs SNR / delay                       -> extra_dbic_snr, extra_dbic_vs_delay   (not judged against
                                                  the truth here: the BIC model family misses the diffused shape)
  6  |relative error| (%) vs D (fixed SNR)     -> extra_err_D              (+ extra_ dBIC vs D)
  7  failed delays %, accuracy based           -> extra_fail_vs_level
  8  Fourier only: D_fit / D on D x SNR       -> extra_fourier_D_map
 10  Fourier fit at one delay                  -> extra_fourier_fit
 11  Fourier bias, k^4 vs k^6, vs SNR          -> d_fourier_bias
 12  Fourier sigma^2 vs true                   -> f_sigma_fit_vs_true
 13  trap-limited transport: Fourier k^4 vs the Sheehan & Tisdale Hankel fit -> e_trap_variance
                                               (+ extra_trap_variance_vs_time, extra_trap_err_methods,
                                                  extra_trap_spatial_modes)
 14  chapter figure a-e                        -> fig_variance_methods

Every point = N_IMAGES independent noise realisations: each method's variance (and its dBIC) is computed on
every image. Invalid estimates (variance <= 0) and outliers (further than N_MAD = 5 MADs from the median of the
20 images, per delay and method) are removed from every plot; panel c reports how many.
Outputs (pdf + png panels, csv) in data/synthetic_test/.
'''
import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
if __name__ == '__main__' and not hasattr(sys, 'ps1') and 'ipykernel' not in sys.modules:
    matplotlib.use('Agg')     # run as a script: only save the figures
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.ticker import NullFormatter
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
ROOT = os.path.dirname(HERE) if os.path.basename(HERE) == 'tests' else HERE
sys.path.insert(0, ROOT)
import utils.utils_synthetic_variances as usv
from utils.utils_synthetic_variances import METHODS, LABEL, SHORT, STYLE, TIMES, SNR_FIXED, TRAP_SNR

OUT_DIR = os.path.join(ROOT, 'data', 'synthetic_test')
os.makedirs(OUT_DIR, exist_ok = True)
RUNS_CSV = os.path.join(OUT_DIR, 'v3_runs.csv')
SUMMARY_CSV = os.path.join(OUT_DIR, 'v3_summary.csv')
RUNS_D_CSV = os.path.join(OUT_DIR, 'v3_runs_D.csv')
RUNS_MAP_CSV = os.path.join(OUT_DIR, 'v3_runs_fourier_D_SNR.csv')
RUNS_TRAP_CSV = os.path.join(OUT_DIR, 'v3_runs_trap.csv')
TRAP_TISDALE_CSV = os.path.join(OUT_DIR, 'v3_trap_tisdale.csv')

RERUN = False                    # True: run the noise sweep again even if v2_runs.csv exists
RERUN_D = False                  # True: run the D sweep again even if v2_runs_D.csv exists
RERUN_MAP = False                # True: run the Fourier D x SNR sweep again even if its csv exists
RERUN_TRAP = False               # True: run the trap-limited sweep again even if its csv exists
RERUN_TISDALE = False            # True: run the Sheehan & Tisdale Hankel fit on the trap data again
N_IMAGES = 20                    # noise realisations per (kind, level)
NOISE = {'gaussian': [30, 20, 14, 10, 7.5, 5.5, 4, 3, 2]}     # peak SNR = |A| / sigma
T_FIXED = 1.0                    # ns, delay of the dBIC vs SNR and vs D plots
D_VALUES = [0.01, 0.1, 1.0, 10.0]   # cm^2/s, D sweep (Gaussian noise at SNR_FIXED)
N_JOBS = max(1, min(20, (os.cpu_count() or 2) - 2))
DBIC_TOP = 1e3                   # top of the dBIC axes

XLABEL = {'gaussian': 'peak SNR'}
KIND_TITLE = {'gaussian': 'Gaussian noise'}

C_IN, C_OUT = 7.5, 11           # text inside the axes (titles, legends, labels) / axis labels outside (ticks: C_OUT - 1)
plt.rcParams.update({'font.size': C_OUT, 'axes.labelsize': C_OUT, 'axes.titlesize': C_OUT, 'legend.fontsize': C_IN,
                     'legend.title_fontsize': C_IN, 'xtick.labelsize': C_OUT - 1, 'ytick.labelsize': C_OUT - 1,
                     'axes.linewidth': 0.7,
                     'xtick.major.width': 0.7, 'ytick.major.width': 0.7, 'xtick.minor.width': 0.5,
                     'ytick.minor.width': 0.5, 'xtick.direction': 'in', 'ytick.direction': 'in',
                     'xtick.top': True, 'ytick.right': True, 'lines.linewidth': 1.2,
                     'lines.markersize': 5, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
FIGSIZE = (3.4, 3.0)             # every line-plot panel
HEAD = 0.08                      # top fraction of each axes kept free for the title (panel b: + legend, HEAD_B)
HEAD_B = 0.15


def show(fig):
    '''On screen in an interactive session; closed when run as a script (the figure is already saved).'''
    if matplotlib.get_backend().lower() == 'agg':
        plt.close(fig)
    else:
        plt.show()


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT_DIR, f'{name}.{ext}'), dpi = 300, bbox_inches = 'tight', pad_inches = 0.03)


def headroom(ax, data_frac = 1 - HEAD):
    '''Raise the top of a linear or log y axis so the data fill the bottom data_frac of the axes.'''
    lo, hi = ax.get_ylim()
    if ax.get_yscale() == 'log':
        ax.set_ylim(lo, lo*(hi/lo)**(1/data_frac))
    elif ax.get_yscale() == 'linear':
        ax.set_ylim(lo, lo + (hi - lo)/data_frac)


def finish(fig, ax, title, legend = False, layout = True):
    '''Full box with inward ticks on all four sides; title top left inside the axes; legend (panel b only) as one
    column in the top right corner. The other panels use the colours and markers of b, without a legend.'''
    ax.tick_params(which = 'both', direction = 'in', top = True, right = True)
    ax.tick_params(which = 'major', length = 3.5)
    ax.tick_params(which = 'minor', length = 2)
    ax.text(0.03, 0.965, title, transform = ax.transAxes, ha = 'left', va = 'top', color = '0.3', fontsize = C_IN)
    if legend:
        ax.legend(loc = 'upper right', ncol = 1, borderaxespad = 0.4, frameon = False, handlelength = 1.0,
                  handletextpad = 0.2, labelspacing = 0.25)
    if layout:
        fig.tight_layout(pad = 0.3)


def new_axes(ax):
    '''Own figure (standalone panel) when ax is None, else draw into ax (composite figure).'''
    return (*plt.subplots(figsize = FIGSIZE), True) if ax is None else (ax.figure, ax, False)


def level_axis(ax, kind):
    lv = NOISE[kind]
    ax.set_xscale('log')
    ax.set_xlim(max(lv)*1.15, min(lv)/1.15)              # noise increases to the right
    ticks = [30, 20, 10, 5, 3, 2]
    ax.set_xticks(ticks, [f'{t:g}' for t in ticks])
    ax.set_xticks([], minor = True)
    ax.set_xlabel(XLABEL[kind])


def offset(x, j, kind_or_time):
    '''Small horizontal shift per method so the error bars do not overlap.'''
    if kind_or_time == 'gaussian':
        return x*1.035**(j - 1)
    return x + 0.02*(j - 1)


def plot_series(ax, x, y, e, m, top = None):
    st = STYLE[m]
    y, e = np.asarray(y, float), np.asarray(e, float)
    off = np.zeros(y.size, bool)
    if top is not None:
        off = np.isfinite(y) & (y > top)
        y = np.where(off, top, y)
    ax.errorbar(x, y, yerr = np.where(off, 0, e), color = st['color'], lw = 0.8, alpha = 0.6, ls = 'none', capsize = 0)
    ax.plot(x, y, color = st['color'], lw = 1.0, alpha = 0.8)
    ax.plot(x[~off], y[~off], ls = 'none', marker = st['marker'], color = st['color'], mec = 'white', mew = 0.5,
            label = LABEL[m])
    if off.any():
        ax.plot(x[off], y[off], ls = 'none', marker = st['marker'], mfc = 'white', mec = st['color'], mew = 0.9,
                clip_on = False)


if RERUN or not os.path.exists(RUNS_CSV):
    t0 = time.time()
    n_runs = sum(len(v) for v in NOISE.values())*N_IMAGES
    print(f'running {n_runs} datasets of {len(TIMES)} delays on {N_JOBS} jobs ...')
    runs = usv.run_sweep(NOISE, N_IMAGES, n_jobs = N_JOBS)
    runs.to_csv(RUNS_CSV, index = False)
    print(f'done in {time.time() - t0:.0f} s')
runs = pd.read_csv(RUNS_CSV)
runs['dBIC'] = runs['dBIC'].replace(-np.inf, np.inf)
runs = usv.add_columns(runs)          # failure criterion etc. recomputed from the saved variances
summary = usv.summarise(runs)
summary.to_csv(SUMMARY_CSV, index = False)
print(f'{len(runs)} rows; saved {RUNS_CSV} and {SUMMARY_CSV}')

if RERUN_D or not os.path.exists(RUNS_D_CSV):
    t0 = time.time()
    print(f'running the D sweep {D_VALUES} cm2/s at SNR {SNR_FIXED:g}: {len(D_VALUES)*N_IMAGES} datasets ...')
    usv.run_d_sweep(D_VALUES, SNR_FIXED, N_IMAGES, n_jobs = N_JOBS).to_csv(RUNS_D_CSV, index = False)
    print(f'done in {time.time() - t0:.0f} s')
runs_d = pd.read_csv(RUNS_D_CSV)
runs_d['dBIC'] = runs_d['dBIC'].replace(-np.inf, np.inf)
runs_d = usv.add_columns(runs_d)


# %% 2. Real vs synthetic (0.0 and 1.0 ns); only the synthetic pair is saved as a panel
T_IMG = (0.0, 1.0)
syn, _ = usv.make_dataset('gaussian', SNR_FIXED, 10000*1 + 100*NOISE['gaussian'].index(SNR_FIXED) + 0)  # image 0 of the sweep
try:
    real, _ = usv.load_real()
except OSError as err:
    real = None
    print(f'real data not available ({err}): only the synthetic images are shown')

VMIN = 1.1*usv.A_PEAK*1e3
VMAX = -0.5*VMIN


BOX = dict(facecolor = 'black', alpha = 0.5, edgecolor = 'none')


def show_image(ax, img, t, title = None):
    '''Image with the delay (top left) and a scale bar (bottom left), each on a semi-transparent black box.'''
    n = img.shape[0]
    L = n*usv.PX_UM
    im = ax.imshow(img*1e3, cmap = 'gray', vmin = VMIN, vmax = VMAX, extent = [0, L, 0, L], origin = 'lower',
                   interpolation = 'nearest')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.04, 0.96, f'{t:.1f} ns', transform = ax.transAxes, color = 'white', ha = 'left', va = 'top',
            fontsize = C_IN, bbox = dict(BOX, boxstyle = 'round,pad=0.25'))
    bar = 2.0 if L > 6 else 1.0                                    # um
    x0, y0, pad = 0.06*L, 0.06*L, 0.025*L
    ax.add_patch(Rectangle((x0 - pad, y0 - pad), bar + 2*pad, 0.115*L, zorder = 2, **BOX))
    ax.plot([x0, x0 + bar], [y0, y0], color = 'white', lw = 2, solid_capstyle = 'butt', zorder = 3)
    ax.text(x0 + bar/2, y0 + 0.025*L, rf'{bar:g} $\mu$m', color = 'white', ha = 'center', va = 'bottom',
            fontsize = C_IN, zorder = 3)
    if title:
        ax.set_title(title, loc = 'left', color = '0.3')
    return im


def colorbar(fig, im, ax):
    cb = fig.colorbar(im, ax = ax, fraction = 0.046, pad = 0.03)
    cb.set_label(r'contrast ($\times 10^{-3}$)', fontsize = C_OUT)
    cb.ax.tick_params(labelsize = C_OUT - 1, width = 0.5, length = 2, direction = 'in')
    cb.outline.set_linewidth(0.5)


# comparison, on screen only
rows = [('real 261130', real)] if real is not None else []
rows.append((f'synthetic, SNR {SNR_FIXED:g}', syn))
fig, ax = plt.subplots(len(rows), 2, figsize = (4.6, 2.2*len(rows)), squeeze = False)
for r, (name, d) in enumerate(rows):
    for c, t in enumerate(T_IMG):
        im = show_image(ax[r, c], d[min(d, key = lambda k: abs(k - t))], t, name)
colorbar(fig, im, ax.ravel().tolist())
show(fig)

# panel: synthetic pair
fig, ax = plt.subplots(1, 2, figsize = (4.6, 2.1))
for a, t in zip(ax, T_IMG):
    im = show_image(a, syn[t], t)
colorbar(fig, im, ax.tolist())
save(fig, 'a_synthetic_image')
show(fig)


# %% 3. Methods vs delay at fixed noise: variance (mean +- s.d. over the images) + true
def plot_variance_vs_delay(kind, level, ax = None, data = None):
    data = summary if data is None else data
    s = data[(data['kind'] == kind) & np.isclose(data['level'], level)]
    fig, ax, own = new_axes(ax)
    for j, m in enumerate(METHODS):
        g = s[s['method'] == m].sort_values('time')
        plot_series(ax, offset(g['time'].to_numpy(), j, 'time'), g['var1d_mean'], g['var1d_sd'], m)
    tr = s[s['method'] == 'truth'].sort_values('time')
    ax.plot(tr['time'], tr['var1d_true'], 'k--', lw = 1.2, label = 'true', zorder = 5)
    ax.axhline(0, color = '0.6', lw = 0.5, zorder = 0)
    vmax = tr['var1d_true'].max()
    lo, hi = ax.get_ylim()
    ax.set_ylim(max(lo, -0.5*vmax), min(hi, 2.5*vmax))
    headroom(ax, 1 - HEAD_B)
    ax.set_xlabel('delay (ns)')
    ax.set_ylabel(r'$\sigma^2_{1D}$ ($\mu$m$^2$)')
    finish(fig, ax, f'SNR {level:g}', legend = True, layout = own)
    return fig


fig = plot_variance_vs_delay('gaussian', SNR_FIXED)
save(fig, 'b_variance_vs_time')
show(fig)


# %% 4. Methods vs SNR: absolute error |true - method| (panel c) and relative error (extra), all delays
ERR_LABEL = r'$|\sigma^2_{method} - \sigma^2_{true}|\,/\,\sigma^2_{true}$ (%)'


def abs_rel_error(r, x):
    '''Mean |relative error| (%) per x value: per image the mean over its kept delays, then mean +- s.e. over the
    images. Returns {method: (x, mean, se)}.'''
    r = r[r['method'].isin(METHODS) & r['kept']]
    per_image = (100*r['rel_err'].abs()).groupby([r['method'], r[x], r['image']]).mean()
    out = {}
    for m in METHODS:
        g = per_image.loc[m].groupby(level = 0)
        out[m] = (g.mean().index.to_numpy(float), g.mean().values, (g.std(ddof = 1)/np.sqrt(g.size())).values)
    return out


def pct_log_axis(ax, data_frac):
    '''Log y axis in %, labels only on the data range, top raised to data_frac.'''
    ax.set_yscale('log')
    lo, hi = ax.get_ylim()
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500) if lo <= t <= hi]      # none in the title band
    headroom(ax, data_frac)
    ax.set_yticks(ticks, [f'{t:g}' for t in ticks])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(ERR_LABEL)


def plot_abs_error_vs_level(kind, ax = None, data = None):
    data = runs if data is None else data
    fig, ax, own = new_axes(ax)
    for j, (m, (x, mean, se)) in enumerate(abs_rel_error(data[data['kind'] == kind], 'level').items()):
        plot_series(ax, offset(x, j, kind), mean, se, m)
    level_axis(ax, kind)
    pct_log_axis(ax, 0.86)                                 # top left for the insets
    ax.tick_params(which = 'both', direction = 'in', top = True, right = True)
    ax.tick_params(which = 'major', length = 3.5)
    ax.tick_params(which = 'minor', length = 2)
    removed_insets(ax, kind, SNR_FIXED, data)
    if own:
        fig.tight_layout(pad = 0.3)
    return fig


def removed_insets(ax, kind, level, data = None):
    '''Two small bar insets, top left, at one noise level: number of invalid fits (variance <= 0) and % of the
    valid fits dropped as outliers, out of N_IMAGES x len(TIMES) estimates per method.'''
    data = runs if data is None else data
    r = data[(data['kind'] == kind) & np.isclose(data['level'], level) & data['method'].isin(METHODS)]
    n_invalid = (~r['valid']).groupby(r['method']).sum()
    pct_drop = 100*r['dropped'].groupby(r['method']).sum()/r['valid'].groupby(r['method']).sum()
    fs = C_IN - 1.5
    ax.text(0.04, 0.965, f'SNR = {level:g}', transform = ax.transAxes, ha = 'left', va = 'top', fontsize = C_IN,
            color = '0.3')
    for i, (vals, title) in enumerate(((n_invalid, f'invalid (/{N_IMAGES*len(TIMES)})'), (pct_drop, 'dropped (%)'))):
        ins = ax.inset_axes([0.13 + 0.31*i, 0.66, 0.21, 0.17])     # 30 % larger than 0.16 x 0.13
        y = [vals.get(m, 0) for m in METHODS]
        ins.bar(range(len(METHODS)), y, color = [STYLE[m]['color'] for m in METHODS], width = 0.7)
        ins.set_ylim(0, max(max(y), 1)*1.15)
        ins.set_xlim(-0.6, len(METHODS) - 0.4)
        ins.set_xticks(range(len(METHODS)), [SHORT[m] for m in METHODS])
        ins.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2, integer = (i == 0)))
        ins.tick_params(which = 'both', direction = 'in', top = True, right = True, labelsize = fs, length = 2,
                        pad = 1)
        ins.set_title(title, fontsize = fs, color = '0.3', pad = 1.5)


fig = plot_abs_error_vs_level('gaussian')
save(fig, 'c_err_methods')
show(fig)


def plot_error_vs_level(kind):
    r = runs[(runs['kind'] == kind) & runs['method'].isin(METHODS) & runs['kept']]
    # per image: mean relative error over its kept delays; then mean +- s.e. over the images
    per_image = r.groupby(['method', 'level', 'image'])['rel_err'].mean()
    fig, ax = plt.subplots(figsize = FIGSIZE)
    for j, m in enumerate(METHODS):
        g = per_image.loc[m].groupby('level')
        mean, se = g.mean(), g.std(ddof = 1)/np.sqrt(g.size())
        plot_series(ax, offset(mean.index.to_numpy(float), j, kind), mean.values, se.values, m)
    ax.axhline(0, color = 'k', ls = '--', lw = 1.0, zorder = 0)
    level_axis(ax, kind)
    headroom(ax)
    ax.set_ylabel(r'relative error of $\sigma^2_{1D}$')
    finish(fig, ax, 'all delays')
    return fig


fig = plot_error_vs_level('gaussian')
save(fig, 'extra_rel_error_vs_level')
show(fig)


# %% 5. dBIC vs SNR (fixed delay) and vs delay (fixed noise), extras only: mean +- s.e. over the valid images
def dbic_axis(ax):
    ax.set_yscale('symlog', linthresh = 1, linscale = 0.6)
    # -1 .. DBIC_TOP fills the bottom 1 - HEAD of the axes: 2 x 0.6 (linear part, -1..1) + log10(top) units.
    # dBIC < 0: the noisy image fits the method's variance slightly better than the true one
    units = (1.2 + np.log10(DBIC_TOP))/(1 - HEAD)
    ax.set_ylim(-1, 10**(units - 1.2))
    ax.set_yticks([-1, 0, 1, 10, 100], [r'$-$1', '0', '1', '10', '100'])     # 10^3 would sit beside the title
    ax.axhline(0, color = '0.6', lw = 0.5, zorder = 0)
    ax.set_yticks([m*10**e for e in range(3) for m in range(2, 10)], minor = True)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(r'$\Delta$BIC vs true $\sigma^2$')


def plot_dbic_vs_delay(kind, level):
    s = summary[(summary['kind'] == kind) & np.isclose(summary['level'], level)]
    fig, ax = plt.subplots(figsize = FIGSIZE)
    for j, m in enumerate(METHODS):
        g = s[s['method'] == m].sort_values('time')
        plot_series(ax, offset(g['time'].to_numpy(), j, 'time'), g['dBIC_mean'], g['dBIC_se'], m, top = DBIC_TOP)
    dbic_axis(ax)
    ax.set_xlabel('delay (ns)')
    finish(fig, ax, f'SNR {level:g}')
    return fig


def plot_dbic_vs_level(kind, t, ax = None):
    s = summary[(summary['kind'] == kind) & np.isclose(summary['time'], t)]
    fig, ax, own = new_axes(ax)
    for j, m in enumerate(METHODS):
        g = s[s['method'] == m].sort_values('level')
        plot_series(ax, offset(g['level'].to_numpy(float), j, kind), g['dBIC_mean'], g['dBIC_se'], m, top = DBIC_TOP)
    dbic_axis(ax)
    level_axis(ax, kind)
    finish(fig, ax, f't = {t:.1f} ns', layout = own)
    return fig


fig = plot_dbic_vs_level('gaussian', T_FIXED)
save(fig, 'extra_dbic_snr')
show(fig)
fig = plot_dbic_vs_delay('gaussian', SNR_FIXED)
save(fig, 'extra_dbic_vs_delay')
show(fig)


# %% 6. Error vs D at fixed SNR, all delays; dBIC vs D at fixed delay (extras)
def plot_error_vs_d(ax = None):
    fig, ax, own = new_axes(ax)
    for j, (m, (x, mean, se)) in enumerate(abs_rel_error(runs_d, 'D').items()):
        plot_series(ax, x*1.12**(j - 1), mean, se, m)
    ax.set_xscale('log')
    ax.set_xlim(min(D_VALUES)/2, max(D_VALUES)*2)
    ax.set_xticks(D_VALUES, [f'{d:g}' for d in D_VALUES])
    ax.set_xticks([], minor = True)
    ax.set_xlabel(r'D (cm$^2$/s)')
    pct_log_axis(ax, 1 - HEAD)
    finish(fig, ax, f'SNR {SNR_FIXED:g}, all delays', layout = own)
    return fig


fig = plot_error_vs_d()
save(fig, 'extra_err_D')
show(fig)


def plot_dbic_vs_d(t):
    r = runs_d[np.isclose(runs_d['time'], t) & runs_d['kept'] & np.isfinite(runs_d['dBIC'])]
    fig, ax = plt.subplots(figsize = FIGSIZE)
    for j, m in enumerate(METHODS):
        g = r[r['method'] == m].groupby('D')['dBIC']
        mean, se = g.mean(), g.std(ddof = 1)/np.sqrt(g.size())
        x = mean.index.to_numpy(float)*1.12**(j - 1)
        plot_series(ax, x, mean.values, se.values, m, top = DBIC_TOP)
    dbic_axis(ax)
    ax.set_xscale('log')
    ax.set_xlim(min(D_VALUES)/2, max(D_VALUES)*2)
    ax.set_xticks(D_VALUES, [f'{d:g}' for d in D_VALUES])
    ax.set_xticks([], minor = True)
    ax.set_xlabel(r'D (cm$^2$/s)')
    finish(fig, ax, f'SNR {SNR_FIXED:g}, t = {t:.1f} ns')
    return fig


fig = plot_dbic_vs_d(T_FIXED)
save(fig, 'extra_dbic_vs_D')
show(fig)


# %% 7. Failed delays %: invalid, dropped or |relative error| > REL_TOL, all delays
def plot_fail_vs_level(kind):
    r = runs[(runs['kind'] == kind) & runs['method'].isin(METHODS)]
    per_image = r.groupby(['method', 'level', 'image'])['fail'].mean()
    fig, ax = plt.subplots(figsize = FIGSIZE)
    for j, m in enumerate(METHODS):
        g = per_image.loc[m].groupby('level')
        mean, se = 100*g.mean(), 100*g.std(ddof = 1)/np.sqrt(g.size())
        plot_series(ax, offset(mean.index.to_numpy(float), j, kind), mean.values, se.values, m)
    level_axis(ax, kind)
    ax.set_ylim(0, 100/(1 - HEAD))
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel('failed delays (%)')
    finish(fig, ax, r'$\sigma^2 \leq 0$, outlier or |err| > ' + f'{usv.REL_TOL:.0%}')
    return fig


fig = plot_fail_vs_level('gaussian')
save(fig, 'extra_fail_vs_level')
show(fig)

# %% 8. Fourier only: D from a linear fit of var1d(t), D_fit / D on the D x SNR grid
if RERUN_MAP or not os.path.exists(RUNS_MAP_CSV):
    t0 = time.time()
    n = len(D_VALUES)*len(NOISE['gaussian'])*N_IMAGES
    print(f'running the Fourier D x SNR sweep: {n} datasets ...')
    usv.run_fourier_map(D_VALUES, NOISE['gaussian'], N_IMAGES, n_jobs = N_JOBS).to_csv(RUNS_MAP_CSV, index = False)
    print(f'done in {time.time() - t0:.0f} s')
runs_map = usv.add_columns(pd.read_csv(RUNS_MAP_CSV))
dfit = usv.fit_d(runs_map)


def plot_fourier_d_map():
    '''Fourier only: mean D_fit / D over the images on the D x SNR grid. Diverging log colour scale centred at 1
    (white = correct D, red = too high, blue = too low).'''
    snrs = sorted(NOISE['gaussian'], reverse = True)                 # SNR 30 at the top, noise grows downward
    dfit['ratio'] = dfit['D_fit']/dfit['D']
    M = dfit.groupby(['level', 'D'])['ratio'].mean().unstack().reindex(index = snrs, columns = D_VALUES)
    vals = M.to_numpy(float)
    m = np.nanmax(np.abs(np.log10(vals[vals > 0])))
    norm = matplotlib.colors.LogNorm(vmin = 10**-m, vmax = 10**m)
    fig, ax = plt.subplots(figsize = (3.6, 3.2))
    im = ax.imshow(np.where(vals > 0, vals, np.nan), cmap = 'RdBu_r', norm = norm, aspect = 'auto', origin = 'upper')
    for (i, j), v in np.ndenumerate(vals):
        if np.isfinite(v):
            strong = abs(norm(v) - 0.5) > 0.3
            ax.text(j, i, f'{v:.2g}', ha = 'center', va = 'center', fontsize = C_IN - 1,
                    color = 'white' if strong else 'black')
    ax.set_xticks(range(len(D_VALUES)), [f'{d:g}' for d in D_VALUES])
    ax.set_yticks(range(len(snrs)), [f'{s:g}' for s in snrs])
    ax.tick_params(which = 'both', direction = 'in', top = True, right = True, length = 0)
    ax.set_xlabel(r'D (cm$^2$/s)')
    ax.set_ylabel('peak SNR')
    cb = fig.colorbar(im, ax = ax, fraction = 0.05, pad = 0.03)
    cb.set_label(r'$D_{fit}\,/\,D$')
    cb.ax.tick_params(direction = 'in')
    ticks = [t for t in (0.03, 0.1, 0.3, 1, 3, 10, 30) if 10**-m <= t <= 10**m]
    cb.set_ticks(ticks, labels = [f'{t:g}' for t in ticks])
    cb.ax.yaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout(pad = 0.3)
    return fig


fig = plot_fourier_d_map()
save(fig, 'extra_fourier_D_map')
show(fig)

# %% 10. Fourier method explained: ln I(k) vs k^2 at one delay, and how sigma^2 comes out of the fit
T_FIT = 1.0                      # ns, delay shown


def plot_fourier_fit(t = T_FIT, snr = SNR_FIXED, image = 0, ax = None):
    '''One image of the sweep (same seed as image `image` at this SNR): angle-averaged transform ln[I(k)/I(0)]
    vs k^2, the fit ln N - var k^2/2 + kappa4 k^4/24 used by the method, and its Gaussian part (slope -var/2).'''
    seed = 10000 + 100*NOISE['gaussian'].index(snr) + image
    merged, _ = usv.make_dataset('gaussian', snr, seed)
    var_maps, kernel = usv.estimate_noise(merged)
    _, center = usv.run_methods(merged, var_maps, kernel)
    cum = usv.get_fourier_cumulants(merged, var_maps, usv.PX_UM, center = center, noise_kernel = kernel,
                                    n_mc = 50, plot = False)
    i = list(TIMES).index(t)
    k, F = cum['spectra'][i]
    var, kappa4 = cum['var1d'][i], cum['kappa4'][i]
    var_true = usv.truth(np.array([t]))[0][0]

    ok = F > 0
    y = np.log(F[ok]/F[0])
    shape = -var/2*k[ok]**2 + kappa4/24*k[ok]**4
    c0 = np.mean(y - shape)                                          # intercept (ln N), the only free part left
    kk = np.linspace(0, k.max(), 200)

    fig, ax, own = new_axes(ax)
    ax.plot(k[ok]**2, y, 'o', color = STYLE['Fourier']['color'], mfc = 'none', label = 'data')
    ax.plot(kk**2, c0 - var/2*kk**2 + kappa4/24*kk**4, '-', color = 'k', lw = 1.2, label = r'fit up to $k^4$')
    ax.plot(kk**2, c0 - var/2*kk**2, '--', color = '0.5', lw = 1.0, label = r'$k^2$ term: slope $=-\sigma^2/2$')
    ax.set_xlabel(r'$k^2$ ($\mu$m$^{-2}$)')
    ax.set_ylabel(r'$\ln[\tilde{I}(k)/\tilde{I}(0)]$')
    ax.set_xlim(0, None)
    headroom(ax, 0.72)
    ax.text(0.97, 0.965, rf'$\sigma^2_{{fit}}$ = {var:.3f} $\mu$m$^2$' '\n'
            rf'$\sigma^2_{{true}}$ = {var_true:.3f} $\mu$m$^2$',
            transform = ax.transAxes, ha = 'right', va = 'top', fontsize = C_IN)
    ax.legend(loc = 'lower left', frameon = False, handlelength = 1.6, borderaxespad = 0.4)
    finish(fig, ax, f'{t:g} ns, SNR {snr:g}', layout = own)
    return fig


fig = plot_fourier_fit()
save(fig, 'extra_fourier_fit')
show(fig)

# %% 11. Panel d: Fourier bias, fit up to k^4 (the method) vs up to k^6, pure diffusion, all delays
LIME = '#9ACD32'
K6_STYLE = {'Fourier': dict(color = STYLE['Fourier']['color'], mfc = STYLE['Fourier']['color'], ls = '-',
                            label = r'up to $k^4$'),
            'Fourier k6': dict(color = LIME, mfc = 'white', ls = '--', label = r'up to $k^6$')}


def plot_fourier_bias(ax = None):
    """Signed relative error of the Fourier variance, fit up to k^4 (green) and up to k^6 (lime): mean (the bias)
    +- s.d. of the single kept estimates (all images and delays) per SNR. Legend: k^6 is not in panel b."""
    r = runs[runs['method'].isin(K6_STYLE) & runs['kept']]
    fig, ax, own = new_axes(ax)
    for j, (m, st) in enumerate(K6_STYLE.items()):
        g = (100*r[r['method'] == m]['rel_err']).groupby(r['level'])
        x = g.mean().index.to_numpy(float)*1.04**(2*j - 1)
        ax.errorbar(x, g.mean(), g.std(ddof = 1), color = st['color'], lw = 0.9, alpha = 0.8, ls = 'none',
                    capsize = 0)
        ax.plot(x, g.mean(), color = st['color'], ls = st['ls'], lw = 1.0, marker = 'o', mfc = st['mfc'],
                mec = st['color'], mew = 1.0, label = st['label'])
    ax.axhline(0, color = 'k', ls = ':', lw = 0.8, zorder = 0)
    level_axis(ax, 'gaussian')
    headroom(ax, 1 - HEAD_B)
    ax.set_ylabel(r'$(\sigma^2_{fit} - \sigma^2_{true})\,/\,\sigma^2_{true}$ (%)')
    finish(fig, ax, 'Fourier, mean $\\pm$ s.d.', legend = True, layout = own)
    return fig


fig = plot_fourier_bias()
save(fig, 'd_fourier_bias')
show(fig)
for m in K6_STYLE:
    d = usv.fit_d(runs[runs['method'] == m]).groupby('level')['D_fit']
    print(f'{m:10s} D_fit (true 1): ' + '  '.join(f'SNR {lv:g}: {mu:.2f}+-{sd:.2f}'
                                                 for lv, mu, sd in zip(d.mean().index, d.mean(), d.std())))


# %% 12. Fourier variance vs true variance (pure diffusion, SNR 5.5): mean +- s.d. over the images, every delay
def plot_sigma_fit_vs_true(level = SNR_FIXED, ax = None):
    r = runs[(runs['method'] == 'Fourier') & runs['kept'] & np.isclose(runs['level'], level)]
    g = r.groupby('time')
    x, y, e = g['var1d_true'].first(), g['var1d'].mean(), g['var1d'].std(ddof = 1)
    fig, ax, own = new_axes(ax)
    lo, hi = min(x.min(), (y - e).min()) - 0.07, 1.08*max(x.max(), (y + e).max())     # room for the 0 ns label
    ax.plot([lo, hi], [lo, hi], 'k--', lw = 1.0, zorder = 0, label = r'$\sigma^2_{fit} = \sigma^2_{true}$')
    ax.errorbar(x, y, e, color = STYLE['Fourier']['color'], lw = 0.8, alpha = 0.6, ls = 'none', capsize = 0)
    ax.plot(x, y, ls = 'none', marker = 'o', color = STYLE['Fourier']['color'], mec = 'white', mew = 0.5,
            label = 'Fourier')
    for t in (TIMES[0], TIMES[-1]):                                 # below right of the point, off the y = x line
        ax.annotate(f'{t:g} ns', (x[t], y[t] - e[t]), xytext = (3, -3), textcoords = 'offset points',
                    ha = 'left', va = 'top', fontsize = C_IN, color = '0.3')
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    headroom(ax, 1 - HEAD_B)
    ax.set_xlabel(r'true $\sigma^2_{1D}$ ($\mu$m$^2$)')
    ax.set_ylabel(r'fitted $\sigma^2_{1D}$ ($\mu$m$^2$)')
    finish(fig, ax, f'SNR {level:g}', legend = True, layout = own)
    return fig


fig = plot_sigma_fit_vs_true()
save(fig, 'f_sigma_fit_vs_true')
show(fig)


# %% 13. Trap-limited transport: methods (variance, error) and the normalised spatial modes of Sheehan & Tisdale
if RERUN_TRAP or not os.path.exists(RUNS_TRAP_CSV):
    t0 = time.time()
    print(f'running the trap-limited sweep: {len(NOISE["gaussian"])*N_IMAGES} datasets ...')
    usv.run_trap_sweep(NOISE['gaussian'], N_IMAGES, n_jobs = N_JOBS).to_csv(RUNS_TRAP_CSV, index = False)
    print(f'done in {time.time() - t0:.0f} s')
runs_trap = usv.add_columns(pd.read_csv(RUNS_TRAP_CSV))
summary_trap = usv.summarise(runs_trap)


_tt = np.linspace(TIMES[0], TIMES[-1], 1801)
T_PEAK = _tt[np.argmax(usv.truth(_tt, scenario = 'trap')[0])]     # delay of the largest true variance (~0.74 ns)


def mark_trap(ax):
    '''Delay where the true variance peaks: after it the mobile species has decayed and the profile contracts
    (nothing if the peak is beyond the last delay).'''
    if T_PEAK >= TIMES[-1]:
        return
    ax.axvline(T_PEAK, color = '0.6', ls = ':', lw = 0.8, zorder = 0)


fig = plot_variance_vs_delay('gaussian', TRAP_SNR, data = summary_trap)
mark_trap(fig.axes[0])
save(fig, 'extra_trap_variance_vs_time')
show(fig)
fig = plot_abs_error_vs_level('gaussian', data = runs_trap)
save(fig, 'extra_trap_err_methods')
show(fig)

K_MODES = [0.5, 1.0, 1.5, 2.0]                     # 1/um
MODE_SNRS = (None, 30, TRAP_SNR)                  # None = no noise


def trap_modes(snr):
    '''ln N(k, t) for K_MODES: no noise (one array) or the N_IMAGES datasets of the trap sweep at this SNR, each
    about the contrast centre of its summed images, as for real data. Returns (n_images, n_t, n_k).'''
    from utils.strobe_eval_v3 import contrast_center
    if snr is None:
        clean = {float(t): usv.make_signal(t, scenario = 'trap') for t in TIMES}
        c = ((usv.SIZE - 1)/2 + usv.CENTER_OFFSET[0], (usv.SIZE - 1)/2 + usv.CENTER_OFFSET[1])
        return np.log(usv.spatial_modes(clean, c, K_MODES))[None]
    li = NOISE['gaussian'].index(snr)
    out = []
    for i in range(N_IMAGES):
        merged, _ = usv.make_dataset('gaussian', snr, 200000 + 100*li + i, scenario = 'trap')
        c, sign = contrast_center(np.mean([merged[t] for t in merged], 0))
        with np.errstate(invalid = 'ignore', divide = 'ignore'):
            out.append(np.log(usv.spatial_modes(merged, c, K_MODES, sign = sign)))
    return np.array(out)


def plot_trap_spatial_modes():
    '''One column per noise level: ln N(k, t) (mean +- s.d. over the images) for each k; dashed = the exact modes of
    the saturable-trap model.'''
    cols = plt.get_cmap('Blues')(np.linspace(0.45, 0.95, len(K_MODES)))
    fig, axs = plt.subplots(1, len(MODE_SNRS), figsize = (7.2, 2.7), sharey = True)
    modes_true = usv.trap_modes_true(K_MODES)
    for ax, snr in zip(axs, MODE_SNRS):
        L = trap_modes(snr)
        for j, (k, c) in enumerate(zip(K_MODES, cols)):
            y = L[:, :, j]
            mu = np.nanmean(y, 0)
            if L.shape[0] > 1:
                sd = np.nanstd(y, 0)
                ax.fill_between(TIMES, mu - sd, mu + sd, color = c, alpha = 0.25, lw = 0)
            ax.plot(TIMES, mu, '-o', color = c, ms = 3, lw = 1.0, label = rf'$k$ = {k:g} $\mu$m$^{{-1}}$')
            ax.plot(TIMES, np.log(modes_true[:, j]), '--', color = c, lw = 0.8)
        mark_trap(ax)
        ax.set_xlabel('delay (ns)')
        finish(fig, ax, 'no noise' if snr is None else f'SNR {snr:g} at 0.5 ns', layout = False)
    axs[0].set_ylabel(r'$\ln N(k,t)$')
    axs[0].legend(loc = 'lower left', frameon = False, handlelength = 1.4, labelspacing = 0.2)
    fig.tight_layout(pad = 0.3, w_pad = 0.4)
    return fig


fig = plot_trap_spatial_modes()
save(fig, 'extra_trap_spatial_modes')
show(fig)


# Panel e: Fourier k^4 vs the Sheehan & Tisdale Hankel fit (their toolkit, on the azimuthal average) at TRAP_SNR
if RERUN_TISDALE or not os.path.exists(TRAP_TISDALE_CSV):
    t0 = time.time()
    print(f'running their Hankel fit on the {N_IMAGES} trap datasets at SNR {TRAP_SNR:g} ...')
    usv.run_trap_tisdale(TRAP_SNR, N_IMAGES, n_jobs = N_JOBS).to_csv(TRAP_TISDALE_CSV, index = False)
    print(f'done in {time.time() - t0:.0f} s')
trap_tisdale = pd.read_csv(TRAP_TISDALE_CSV)
HANKEL_STYLE = dict(color = 'tab:purple', marker = 'D', label = 'Hankel fit (S&T)')


def trap_dvar(level = TRAP_SNR):
    """Change of the variance since the first delay, per image: ours (Fourier k^4, var(t) - var(t0)) and theirs (their
    MSD). Same outlier rule for both: drop values further than N_MAD MADs from the median over the images.
    Returns {name: (time, mean, sd)} and the true change."""
    f = runs_trap[(runs_trap['method'] == 'Fourier') & np.isclose(runs_trap['level'], level)]
    f = f.pivot(index = 'image', columns = 'time', values = 'var1d')
    h = trap_tisdale[np.isclose(trap_tisdale['level'], level)].pivot(index = 'image', columns = 'time',
                                                                       values = 'dvar_hankel')
    out = {}
    for name, d in (('Fourier', f.sub(f[TIMES[0]], axis = 0)), ('Hankel', h)):
        med = d.median()
        mad = (d - med).abs().median()
        d = d.where((d - med).abs() <= usv.N_MAD*mad.replace(0, np.inf))
        out[name] = (d.columns.to_numpy(float), d.mean().to_numpy(), d.std(ddof = 1).to_numpy())
    v_true = usv.truth(TIMES, scenario = 'trap')[0]
    return out, v_true - v_true[0]


def plot_trap_tisdale(level = TRAP_SNR, ax = None):
    dv, true = trap_dvar(level)
    fig, ax, own = new_axes(ax)
    for j, (name, st) in enumerate((('Fourier', dict(STYLE['Fourier'], label = r'Fourier, $k^4$')),
                                    ('Hankel', HANKEL_STYLE))):
        t, mu, sd = dv[name]
        x = t + 0.02*(2*j - 1)
        ax.errorbar(x, mu, sd, color = st['color'], lw = 0.8, alpha = 0.6, ls = 'none', capsize = 0)
        ax.plot(x, mu, color = st['color'], lw = 1.0, alpha = 0.8)
        ax.plot(x, mu, ls = 'none', marker = st['marker'], color = st['color'], mec = 'white', mew = 0.5,
                label = st['label'])
    ax.plot(TIMES, true, 'k--', lw = 1.2, label = 'true', zorder = 5)
    if T_PEAK < TIMES[-1]:
        ax.axvline(T_PEAK, color = '0.5', ls = ':', lw = 0.9, zorder = 0)
        ax.text(T_PEAK - 0.04, 0.72, r'max $\sigma^2_{true}$', transform = ax.get_xaxis_transform(), ha = 'right',
                va = 'center', rotation = 90, fontsize = C_IN, color = '0.4')
    ax.axhline(0, color = '0.6', lw = 0.5, zorder = 0)
    headroom(ax, 1 - HEAD_B)
    ax.set_xlabel('delay (ns)')
    ax.set_ylabel(r'$\sigma^2(t) - \sigma^2(0)$ ($\mu$m$^2$)')
    finish(fig, ax, f'saturable traps, SNR {level:g} at 0.5 ns', layout = own)
    ax.legend(loc = 'lower right', frameon = False, handlelength = 1.0, handletextpad = 0.3, labelspacing = 0.25,
              borderaxespad = 0.3)                                  # the empty corner (top: title, data)
    return fig


fig = plot_trap_tisdale()
save(fig, 'e_trap_variance')
show(fig)
for name, (t, mu, sd) in trap_dvar()[0].items():
    print(f'{name:8s} dvar(1.8 ns) {mu[-1]:.3f}+-{sd[-1]:.3f}  (true {trap_dvar()[1][-1]:.3f}); '
          f'dvar(1.0 ns) {mu[list(t).index(1.0)]:.3f}+-{sd[list(t).index(1.0)]:.3f} (true {trap_dvar()[1][10]:.3f})')

# %% 14. Chapter figure: panels a-e in one 8 x 5 in figure (same drawing code as the standalone panels)
def chapter_figure():
    W, H = 8, 5
    fig = plt.figure(figsize = (W, H))

    def axes_in(x, y, w, h):                                         # position in inches from the bottom left
        return fig.add_axes([x/W, y/H, w/W, h/H])

    # top row: two square images + colourbar | b; bottom row: c | d | e
    ax_a = [axes_in(0.05, 2.9, 1.9, 1.9), axes_in(2.03, 2.9, 1.9, 1.9)]
    cax = axes_in(4.0, 2.9, 0.1, 1.9)
    ax_b = axes_in(5.5, 2.9, 2.4, 1.9)
    ax_c, ax_d, ax_e = (axes_in(x, 0.55, 1.85, 1.65) for x in (0.72, 3.4, 6.1))

    for a, t in zip(ax_a, T_IMG):
        im = show_image(a, syn[t], t)
    cb = fig.colorbar(im, cax = cax)
    cb.set_label(r'contrast ($\times 10^{-3}$)')
    cb.ax.tick_params(width = 0.5, length = 2, direction = 'in')
    cb.outline.set_linewidth(0.5)
    plot_variance_vs_delay('gaussian', SNR_FIXED, ax = ax_b)
    plot_abs_error_vs_level('gaussian', ax = ax_c)
    plot_fourier_bias(ax = ax_d)
    plot_trap_tisdale(ax = ax_e)

    for letter, ax in zip('abcde', (ax_a[0], ax_b, ax_c, ax_d, ax_e)):
        ax.text(0, 1.015, letter, transform = ax.transAxes, ha = 'left', va = 'bottom', fontsize = C_OUT + 1,
                fontweight = 'bold')
    return fig


fig = chapter_figure()
save(fig, 'fig_variance_methods')
show(fig)

# %%
