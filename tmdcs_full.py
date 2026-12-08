#%%
'''
D of the mixed TMDCs (MoS2x Se2(1-x)) from the raw files. Analysis of strobe_eval_diff_v1.ipynb.
  1. selection of folders / files       2. analysis of every dataset: MSD + linear fit (Fourier, azimuthal, 2D moments)
  3. average D and error per composition       4. D vs x with the simulations       5. table
'''
import os
import sys
import glob
import io
import contextlib
import warnings

import numpy as np
import matplotlib
if __name__ == '__main__' and not hasattr(sys, 'ps1') and 'ipykernel' not in sys.modules:
    matplotlib.use('Agg')     # run as a script: only save the figures
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from matplotlib_scalebar.scalebar import ScaleBar

# everything relative to this folder: mixed_tmdcs/utils (the functions) and mixed_tmdcs/data (the measurements)
here = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
sys.path.insert(0, here)
from utils.strobe_eval_core import (load_scan, merge_scans_weighted, subtract_reference, reestimate_white_var,
                                    noise_autocorr, get_moments, get_fourier_msd)
from utils.strobe_eval_zarr import get_profile_moments
from utils.strobe_compare_old import read_magnification, fit_common_D, PX_CAMERA_UM

root = os.path.join(here, 'data')        # data/<composition>/<folder>/2*.npy, data/sims/new/*.dat
save_folder = os.path.join(root, 'tmdcs_full_v2')

COMPOSITIONS = {'pureSe': 0.0, '26_32': 23/66, '50_50': 0.5, '0_45': 45/66, 'pureS': 1.0}    # folder: x

# {composition: {folder: files}}, files = 'all' or a list of positions in the sorted 2*.npy of the folder
DATASETS = {
    'pureSe': {'250425': 'all',
               '250624_2': 'all',
               '260129': 'all',
               },       
    '26_32':  {'250714': 'all',
               '250716': 'all',        # files named MoSSe_mystery: check the composition
               '250717': 'all',
               '260129': 'all',
               },
    '50_50':  { 
               '250630_2': 'all',
               '250702': 'all',
               '260129': 'all',
            },
    '0_45':   {'250717': 'all',
               '250723': 'all',
               '250916': 'all',
              
               },
    'pureS':  {'250624': 'all',
               '260129': 'all',
               '250704': 'all'},
}
# True: also analyse and plot every other folder with 2*.npy files of each composition (all its files), marked as
# not selected. They are shown in the MSD and comparison figures and in datasets_all.csv, but never enter the
# average, the D vs x figure or the table.
SHOW_ALL = False

# [[x0, x1], [y0, y1]] px, cut before anything else: only where the spot finder locks on an edge / dust
ROI_PIC = {
    'pureS/250704': [[36, 110], [48, 122]],
    '0_45/250717':     [[40, 100], [45, 105]],     # not selected now
    '0_45/250723':     [[33, 107], [41, 115]],     # not selected now
    '26_32/260207/f2': [[16, 90], [28, 102]],      # not selected now
}

METHODS = ('fourier', 'azimuthal', '2D')
METHOD = 'fourier'        # the one used for the figure and the table
t_fit = (0.0, 1.5)          # ns, the same for all
half_um = 2.7               # um, the analysed square is +- half_um around the spot
min_half_um = 2.4           # um, smaller squares (spot close to the edge) are marked CUT: D is biased low
min_snr = 5                 # delays with integrated contrast < min_snr x its error are not used
subtract_ref = False        # subtract the pre-pump image (only exists in the 2025 files)
min_err = 0.02              # cm2/s, smallest error a single dataset can have in the average

os.makedirs(save_folder, exist_ok = True)


#%%
def dataset_groups(raw, files, roi):
    ''' files with the same delays -> one group '''
    groups = {}
    for i in files:
        groups.setdefault(tuple(load_scan(raw[i], ROI_pic = roi, verbose = False)[0]), []).append(i)
    return list(groups.values())


def merge_group(raw, files, px_um, roi):
    ''' merge one group of raw files (every image negative first), keep t >= 0 and the square of +- half_um '''
    merged, var, info = merge_scans_weighted(raw, files, ROI_pic = roi, make_negative = True, plot = False)
    before = [k for k in merged if k < 0]
    if subtract_ref and before:
        merged, var = subtract_reference(merged, var, min(before))
    merged = {k: v for k, v in sorted(merged.items()) if k >= 0}

    # square of +- half_um around the spot (the merge leaves the spot in the central pixel)
    c = (next(iter(merged.values())).shape[0] - 1)//2
    h = min(c, int(round(half_um/px_um)))
    merged = {k: v[c - h:c + h + 1, c - h:c + h + 1] for k, v in merged.items()}
    var = reestimate_white_var(merged)                 # old format: noise from the border of the images
    kw = dict(center = (h, h), noise_kernel = noise_autocorr(list(merged.values())), plot = False)
    return merged, var, info, h, kw


def analyse_group(raw, files, px_um, roi):
    ''' variance vs time of one group of raw files with the three methods '''
    merged, var, info, h, kw = merge_group(raw, files, px_um, roi)

    m2 = get_moments(merged, var, px_um, **kw)
    az = get_profile_moments(merged, var, px_um, **kw)
    good = m2['intensity'] > min_snr*m2['intensity_err']
    msd = {'2D': {'t': m2['time'][good], 'var': m2['var1d'][good], 'cov': np.diag(m2['var1d_err'][good]**2)},
           'azimuthal': {'t': az['time'][good], 'var': az['var_prof'][good], 'cov': np.diag(az['var_prof_err'][good]**2)}}
    msd['fourier'] = {'t': np.array([]), 'var': np.array([]), 'cov': np.zeros((0, 0))}
    strong = [k for k, g in zip(merged, good) if g]
    if len(strong) >= 3:
        fo = get_fourier_msd({k: merged[k] for k in strong}, {k: var[k] for k in strong}, px_um, n_mc = 200, **kw)
        ok = np.isfinite(fo['dvar1d']) & np.isfinite(np.diag(fo['dvar1d_cov']))
        msd['fourier'] = {'t': fo['time'][ok], 'var': fo['dvar1d'][ok], 'cov': fo['dvar1d_cov'][np.ix_(ok, ok)]}

    centers = np.array(info['scan_centers'])
    swap = list(info['swap'].values())
    return {'files': files, 'msd': msd, 'half_um': h*px_um, 'image': merged[min(merged)], 'n_good': int(good.sum()), 'n_delays': len(good),
            'drift_px': float(np.hypot(*(centers - np.median(centers, axis = 0)).T).max()),
            'n_images': sum(len(s['snr']) for s in swap), 'n_swapped': sum(len(s['swapped']) for s in swap),
            'n_uncertain': sum(len(s['uncertain']) for s in swap)}


def analyse_dataset(comp, folder, files):
    path = os.path.join(root, comp, *folder.split('/'))
    raw = sorted(glob.glob(os.path.join(glob.escape(path), '2*.npy')))
    files = list(range(len(raw))) if files == 'all' else list(files)
    px_um = PX_CAMERA_UM/read_magnification(path)
    roi = ROI_PIC.get(f'{comp}/{folder}')
    groups, failed = [], []
    for g in dataset_groups(raw, files, roi):
        try:
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                warnings.simplefilter('ignore')
                groups.append(analyse_group(raw, g, px_um, roi))
        except Exception as err:
            failed.append(f'files {g}: {type(err).__name__}: {err}')
    fits = {m: fit_common_D([g['msd'][m] for g in groups], t_fit) if groups else None for m in METHODS}
    return {'comp': comp, 'folder': folder, 'files': files, 'groups': groups, 'fits': fits, 'failed': failed}


def warnings_of(d):
    ''' reasons to look at the dataset again; none of them uses the value of D '''
    g = d['groups']
    if not g:
        return ['NOTHING ANALYSED']
    out = []
    n, s, u = (sum(q[k] for q in g) for k in ('n_images', 'n_swapped', 'n_uncertain'))
    if n >= 20 and not 0.2 < s/n < 0.8:
        out.append(f'SPOT? {s/n:.0%} of the images swapped')
    if u/n > 0.25:
        out.append(f'SIGN uncertain in {u/n:.0%}')
    if min(q['half_um'] for q in g) < min_half_um:
        out.append(f"CUT +-{min(q['half_um'] for q in g):.1f} um")
    if max(q['drift_px'] for q in g) > 3:
        out.append(f"DRIFT {max(q['drift_px'] for q in g):.1f} px")
    if sum(q['n_good'] for q in g) < 0.5*sum(q['n_delays'] for q in g):
        out.append(f"WEAK {sum(q['n_good'] for q in g)}/{sum(q['n_delays'] for q in g)} delays usable")
    return out + d['failed']


def all_folders(comp):
    ''' every folder (also subfolders, e.g. 260207/f1) of the composition that has 2*.npy files '''
    base = os.path.join(root, comp)
    found = {os.path.relpath(os.path.dirname(f), base).replace(os.sep, '/')
             for f in glob.glob(os.path.join(glob.escape(base), '**', '2*.npy'), recursive = True)}
    return sorted(found)


results = {}
for comp, folders in DATASETS.items():
    print(f'\n=== {comp}, x = {COMPOSITIONS[comp]:.2f} ===   D (cm2/s): ' + ' | '.join(f'{m:>14}' for m in METHODS))
    todo = [(f, files, True) for f, files in folders.items()]
    if SHOW_ALL:
        todo += [(f, 'all', False) for f in all_folders(comp) if f not in folders]
        todo.sort(key = lambda q: q[0])
    results[comp] = []
    for folder, files, selected in todo:
        try:
            d = analyse_dataset(comp, folder, files)
        except Exception as err:
            if selected:
                raise
            print(f'{folder:>30}: not selected, could not be analysed ({type(err).__name__}: {err})')
            continue
        d['selected'] = selected
        results[comp].append(d)
        print(f'{folder:>30}: ' + ' | '.join('      --      ' if f is None else f"{f['D']:6.2f} +- {f['D_err']:4.2f}" for f in d['fits'].values())
              + '   ' + ('' if selected else '[not selected] ') + ', '.join(warnings_of(d)))
tag = '_all' if SHOW_ALL else ''         # with SHOW_ALL the figures / csv of the selection alone are not overwritten
np.save(os.path.join(save_folder, f'results{tag}.npy'), results, allow_pickle = True)


#%%
def show(fig):
    if matplotlib.get_backend().lower() != 'agg':
        plt.show()
    plt.close(fig)


def plot_msd_fit(ax, d, method):
    fit = d['fits'][method]
    if fit is None:
        ax.text(0.5, 0.5, 'too few delays', ha = 'center', transform = ax.transAxes)
        return
    for i, g in enumerate(d['groups']):
        q = g['msd'][method]
        if i not in fit['var0']:
            continue
        used = q['t'] <= t_fit[1]
        for sel, face in ((used, f'C{i}'), (~used, 'w')):
            ax.errorbar(q['t'][sel], q['var'][sel] - fit['var0'][i], np.sqrt(np.diag(q['cov']))[sel], fmt = 'o', ms = 4,
                        color = f'C{i}', mfc = face, capsize = 2)
    t = np.array(t_fit)
    ax.plot(t, 2*fit['D']/10*t, 'k--', label = f"D = {fit['D']:.2f} $\\pm$ {fit['D_err']:.2f} cm$^2$/s\n$\\chi^2_r$ = {fit['chi2_red']:.1f}")
    ax.axhline(0, color = 'gray', lw = 0.5)
    ax.set_xlim(-0.1, 3.0)
    ax.set_ylim(-0.2, 0.6)
    ax.legend(fontsize = 8, frameon = False, loc = 'upper left')


for comp, ds in results.items():
    fig, ax = plt.subplots(len(ds), 4, figsize = (14, 2.9*len(ds) + 0.4), squeeze = False)
    for row, d in zip(ax, ds):
        if d['groups']:
            g = d['groups'][0]
            lim, e = np.percentile(np.abs(g['image']), 99.7), g['half_um']
            row[0].imshow(g['image'], cmap = 'gray', vmin = -lim, vmax = lim, extent = (-e, e, e, -e))
        row[0].set_title(f"{comp}/{d['folder']}" + ('' if d['selected'] else '  [NOT SELECTED]')
                         + f"\n{', '.join(warnings_of(d))[:60]}", fontsize = 8, color = 'k' if d['selected'] else 'gray')
        for a, m in zip(row[1:], METHODS):
            plot_msd_fit(a, d, m)
            a.set_title(m + (' (used)' if m == METHOD else ''), fontsize = 9)
        row[1].set_ylabel(r'$\sigma^2 - \sigma_0^2$ ($\mu m^2$)')
    for a in ax[-1, 1:]:
        a.set_xlabel('Time (ns)')
    fig.tight_layout()
    fig.savefig(os.path.join(save_folder, f'msd_{comp}{tag}.png'), dpi = 130)
    show(fig)


#%%
def average(D, s):
    ''' random-effects average (Paule-Mandel): fit error of every dataset + differences between datasets '''
    D, s = np.asarray(D, float), np.maximum(np.asarray(s, float), min_err)
    n = len(D)
    if n == 0:
        return {'N': 0, 'D': np.nan, 'D_err': np.nan, 'tau': np.nan}

    def excess(tau2):
        w = 1/(s**2 + tau2)
        return np.sum(w*(D - np.sum(w*D)/w.sum())**2) - (n - 1)

    tau2 = brentq(excess, 0, 10*np.ptp(D)**2 + 1) if n > 1 and excess(0) > 0 else 0.0
    w = 1/(s**2 + tau2)
    return {'N': n, 'D': np.sum(w*D)/w.sum(), 'D_err': 1/np.sqrt(w.sum()), 'tau': np.sqrt(tau2)}


def values(comp, method, selected = True):
    ''' selected = True: only the datasets of DATASETS (the ones that enter the average); None: all the analysed ones '''
    f = [(d['folder'], d['fits'][method]) for d in results[comp]
         if d['fits'][method] is not None and (selected is None or d['selected'] == selected)]
    return [n for n, _ in f], [q['D'] for _, q in f], [q['D_err'] for _, q in f]


averages = {m: {comp: average(*values(comp, m)[1:]) for comp in results} for m in METHODS}
COMPARISON_YLIM = (-1.0, 3.0)    # cm2/s; values outside are drawn as an arrow at the edge with the number

# flake labels f1, f2, ... per composition, in the order of the analysis (folder name -> label in datasets.csv)
FLAKE = {comp: {d['folder']: f'f{i + 1}' for i, d in enumerate(ds)} for comp, ds in results.items()}
print('\nFlake labels: ' + '; '.join(f'{comp}: ' + ', '.join(f'{l} = {f}' for f, l in lab.items()) for comp, lab in FLAKE.items()))

fig, ax = plt.subplots(1, len(results), figsize = (3.4*len(results) + (3 if SHOW_ALL else 0), 4.6), sharey = True, squeeze = False)
for a, comp in zip(ax[0], results):
    names, D, s = values(comp, METHOD, selected = None)
    sel = [d['selected'] for d in results[comp] if d['fits'][METHOD] is not None]
    q = averages[METHOD][comp]
    for i, (Di, si, ok) in enumerate(zip(D, s, sel)):
        a.errorbar(i, Di, si, fmt = 'o', color = 'k' if ok else 'gray', mfc = 'w' if ok else 'lightgray', capsize = 3)
        if not COMPARISON_YLIM[0] < Di < COMPARISON_YLIM[1]:       # outside the axis: arrow at the edge + value
            up = Di > 0
            a.plot(i, COMPARISON_YLIM[up] + (-0.08 if up else 0.08), '^' if up else 'v', color = 'k' if ok else 'gray', ms = 8)
            a.annotate(f'{Di:.2f}', (i, COMPARISON_YLIM[up]), xytext = (4, -12 if up else 4), textcoords = 'offset points',
                       fontsize = 7, color = 'k' if ok else 'gray')
    a.axhline(q['D'], color = 'r', ls = '--')
    a.axhspan(q['D'] - q['D_err'], q['D'] + q['D_err'], color = 'r', alpha = 0.2, lw = 0)
    a.axhline(0, color = 'gray', lw = 0.5)
    a.set_xticks(range(len(D)), [FLAKE[comp][n] for n in names], fontsize = 9)
    for lab, ok in zip(a.get_xticklabels(), sel):
        lab.set_color('k' if ok else 'gray')
    a.set_title(f"{comp} (x = {COMPOSITIONS[comp]:.2f})\n{q['D']:.2f} $\\pm$ {q['D_err']:.2f}, $\\tau$ = {q['tau']:.2f}, N = {q['N']}", fontsize = 9)
ax[0, 0].set_ylabel(f'D (cm$^2$/s), {METHOD}')
ax[0, 0].set_ylim(*COMPARISON_YLIM)
if SHOW_ALL:
    fig.suptitle('black: selected (average in red)   gray: not selected', fontsize = 9)
fig.tight_layout()
fig.savefig(os.path.join(save_folder, f'datasets_comparison{tag}.png'), dpi = 150)
show(fig)


#%%
sims_folder = os.path.join(root, 'sims', 'new')
# shaded band between the smallest and largest (a_Se, a_S), dashed line the intermediate one
SIM_FILES = {'low': 'diffusivities_a_0.515_0.440.new.dat', 'high': 'diffusivities_a_0.824_0.704.new.dat',
             'mid': 'diffusivities_a_0.618_0.528.new.dat'}
sim = {k: np.loadtxt(os.path.join(sims_folder, f)) for k, f in SIM_FILES.items()}      # x, D (nm2/ns)
nm2ns_to_cm2s = 1e-5
# errors of the simulated D: diffusivities.new.dat (a_Se, a_S, x, D cm2/s, error cm2/s). Its a labels are not those of
# the per-run files, so every run takes the block whose D matches its own
sim_tab = np.loadtxt(os.path.join(sims_folder, 'diffusivities.new.dat'))
sim_err = {}
for k, q in sim.items():
    blocks = [sim_tab[sim_tab[:, 0] == a] for a in np.unique(sim_tab[:, 0])]
    b = min(blocks, key = lambda b: np.abs(np.interp(q[:, 0], b[:, 2], b[:, 3]) - q[:, 1]*nm2ns_to_cm2s).max())
    assert np.abs(np.interp(q[:, 0], b[:, 2], b[:, 3]) - q[:, 1]*nm2ns_to_cm2s).max() < 0.01, f'no errors found for {k}'
    sim_err[k] = np.interp(q[:, 0], b[:, 2], b[:, 4])

ratios = np.array([COMPOSITIONS[c] for c in results])
diffusivities = np.array([averages[METHOD][c]['D'] for c in results])
diff_errors = np.array([averages[METHOD][c]['D_err'] for c in results])
# limits of ratios_mixed_tmdcs.py, larger only if a point or an error bar does not fit
ylim = (min(-0.05, np.nanmin(diffusivities - diff_errors) - 0.05), max(1.1, np.nanmax(diffusivities + diff_errors) + 0.05))

fig = plt.figure(figsize=(10,6))
plt.errorbar(ratios, diffusivities, yerr=diff_errors,
            fmt='o', color='black', ecolor='black', elinewidth=2, capsize=4,
            markersize=14, markerfacecolor='white', markeredgecolor='black', markeredgewidth=3,
            label='Data')
# band from the lowest run - its error to the highest run + its error
band_lo = sim['low'][:,1]*nm2ns_to_cm2s - sim_err['low']
band_hi = sim['high'][:,1]*nm2ns_to_cm2s + sim_err['high']
plt.fill_between(sim['low'][:,0], band_lo, band_hi, where=(band_hi > band_lo), color='blue', alpha=0.3, interpolate=True)
plt.plot(sim['mid'][:,0], sim['mid'][:,1]*nm2ns_to_cm2s, label='Simulation', color='blue', linestyle='--')
plt.errorbar(sim['mid'][:,0], sim['mid'][:,1]*nm2ns_to_cm2s, yerr=sim_err['mid'], fmt='none', ecolor='blue',
             elinewidth=1.2, capsize=3, alpha=0.7)
plt.xlabel(r'x ', fontsize=20)
plt.ylabel('Diffusivity ($cm^2$/s)', fontsize=20)
plt.xticks([0, 0.25, 0.5, 0.75, 1.0], fontsize=20)
plt.yticks(np.arange(0, ylim[1], 0.25), fontsize=20)
plt.xlim(-0.05, 1.05)
plt.ylim(*ylim)
fig.savefig(os.path.join(save_folder, 'diffusivities_simulations.pdf'), dpi=300)
fig.savefig(os.path.join(save_folder, 'diffusivities_simulations.png'), dpi=150)
if ylim != (-0.05, 1.1):
    print(f'D vs x: y limits enlarged to {ylim[0]:.2f}, {ylim[1]:.2f} to show all the error bars')
show(fig)


#%%
lines = ['| composition | D avg (cm2/s) | D_err (cm2/s) | N datasets |', '|---|---|---|---|']
for comp, x in COMPOSITIONS.items():
    q = averages[METHOD][comp]
    lines.append(f"| {comp} (x = {x:.2f}) | {q['D']:.2f} | {q['D_err']:.2f} | {q['N']} |")
print(f'\n{METHOD}, fit {t_fit[0]:g}-{t_fit[1]:g} ns, window +-{half_um:g} um\n' + '\n'.join(lines))
with open(os.path.join(save_folder, 'table_D.md'), 'w', encoding = 'utf8') as fh:
    fh.write('\n'.join(lines) + '\n')

with open(os.path.join(save_folder, 'table_D.csv'), 'w', encoding = 'utf8') as fh:
    fh.write('method,composition,x,D_avg (cm2/s),D_err (cm2/s),tau (cm2/s),N datasets\n')
    for m in METHODS:
        for comp, q in averages[m].items():
            fh.write(f"{m},{comp},{COMPOSITIONS[comp]:.3f},{q['D']:.4f},{q['D_err']:.4f},{q['tau']:.4f},{q['N']}\n")

with open(os.path.join(save_folder, f'datasets{tag}.csv'), 'w', encoding = 'utf8') as fh:
    fh.write('composition,flake,folder,selected,files,' + ','.join(f'D {m},D_err {m}' for m in METHODS) + ',warnings\n')
    for comp, ds in results.items():
        for d in ds:
            v = [f"{f['D']:.4f},{f['D_err']:.4f}" if f else ',' for f in d['fits'].values()]
            fh.write(f"{comp},{FLAKE[comp][d['folder']]},{d['folder']},{d['selected']},\"{d['files']}\",{','.join(v)},\"{'; '.join(warnings_of(d))}\"\n")
print(f'\nSaved in {save_folder}')


#%%
''' example panels for MoSe2: a) images at three delays, b) normalised azimuthal profiles, c) MSD + linear fit.
    Every panel is its own figure (panel_a/b/c.pdf/.png in save_folder) '''
PANEL_COMP = 'pureSe'                 # MoSe2
PANEL_FOLDER = '250624_2'               # one of DATASETS[PANEL_COMP]
PANEL_IMG_T = (0.0, 0.5, 1.0)         # ns, delays of panel a (the closest measured ones are used)
PANEL_PROF_T = (0.0, 0.5, 1.0)        # ns, delays of panel b
PANEL_COLORS = ('k', 'r', 'b')
SCALE_BAR_UM = 2.0
SCALE_BAR_ALPHA = 0.6                 # transparency of the white box behind the scale bar
PANEL_NORM_UM = 0.15                  # um, panel b: each profile divided by its mean inside this radius (centre pixel alone is noisy)
PANEL_MSD_TMAX = 2.5                  # ns, x range of panel c

d = next(q for q in results[PANEL_COMP] if q['folder'] == PANEL_FOLDER)
path = os.path.join(root, PANEL_COMP, *PANEL_FOLDER.split('/'))
raw = sorted(glob.glob(os.path.join(glob.escape(path), '2*.npy')))
px_um = PX_CAMERA_UM/read_magnification(path)
g_files = max(d['groups'], key = lambda g: len(g['files']))['files']        # group with most files
with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
    warnings.simplefilter('ignore')
    merged, var, _, h, kw = merge_group(raw, g_files, px_um, ROI_PIC.get(f'{PANEL_COMP}/{PANEL_FOLDER}'))
    az = get_profile_moments(merged, var, px_um, **kw)
delays = np.array(list(merged))


def closest(t):
    return delays[np.argmin(np.abs(delays - t))]


# a) images, same grey scale for the three (spot dark, as the contrast is negative)
fig, ax = plt.subplots(1, len(PANEL_IMG_T), figsize = (3*len(PANEL_IMG_T), 3))
imgs = [merged[closest(t)] for t in PANEL_IMG_T]
lo, hi = np.percentile(imgs[0], 0.1), np.percentile(np.concatenate([i.ravel() for i in imgs]), 99.9)
e = h*px_um
for a, t, img in zip(ax, PANEL_IMG_T, imgs):
    a.imshow(img, cmap = 'gray',
            extent = (-e, e, -e, e))
    a.text(0.05, 0.93, f'{closest(t):.1f} ns', transform = a.transAxes, va = 'top', fontsize = 16,
           bbox = dict(boxstyle = 'round', fc = 'w', ec = 'gray'))
    a.set_xticks([])
    a.set_yticks([])
ax[0].add_artist(ScaleBar(1, 'um', fixed_value = SCALE_BAR_UM, location = 'lower right', scale_loc = 'bottom',
                          color = 'k', box_color = 'w', box_alpha = SCALE_BAR_ALPHA, frameon = True, border_pad = 0,
                          pad = 0.3, sep = 3, width_fraction = 0.015, font_properties = {'size': 14},
                          scale_formatter = lambda v, u: f'{v:g} {u}'))   # axes in um
fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(save_folder, f'panel_a_images.{ext}'), dpi = 300)
show(fig)

# b) azimuthal profiles, each normalised to its mean value around the centre
fig, a = plt.subplots(figsize = (2.5, 3))
for t, col in zip(PANEL_PROF_T, PANEL_COLORS):
    p = az['profiles'][np.argmin(np.abs(az['time'] - t))]
    a.plot(az['r_profile_um'], p/p[az['r_profile_um'] <= PANEL_NORM_UM].mean(),
            color = col, label = f'{closest(t):.1f} ns')
a.set_xlim(0, az['r_profile_um'].max())
a.set_xlabel('Position (µm)', fontsize = 14)
a.set_ylabel('Intensity (normalized)', fontdict={'fontsize': 14})
a.legend(frameon = False, fontsize = 10)
a.set_xticklabels([0.0, 1.0, 2.0], fontsize = 14)
# set yticks only to 0, 0.5 and 1.0
a.set_yticks([0.0, 0.5, 1.0])
a.set_yticklabels(a.get_yticks(), fontsize = 14)
fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(save_folder, f'panel_b_profiles.{ext}'), dpi = 300)
show(fig)

# c) MSD (method of the table, all the groups of the dataset) + the linear fit up to t_fit[1]
fig, a = plt.subplots(figsize = (2.5, 3))
fit = d['fits'][METHOD]
for i, g in enumerate(d['groups']):
    if i in fit['var0']:
        q = g['msd'][METHOD]
        s = q['t'] <= PANEL_MSD_TMAX
        a.errorbar(q['t'][s], q['var'][s] - fit['var0'][i], np.sqrt(np.diag(q['cov']))[s], fmt = 'o', color = 'k', ms = 4, capsize = 2)
t = np.array(t_fit)
a.plot(t, 2*fit['D']/10*t, 'r--')
a.set_xlim(-0.1, PANEL_MSD_TMAX + 0.1)
a.set_xlabel('Time (ns)', fontsize = 14)
a.set_ylabel(r'MSD ($\mu m^2$)', fontdict={'fontsize': 14})
fig.tight_layout()
a.set_xticks([0.0, 1.0, 2.0])
a.set_xticklabels([0.0, 1.0, 2.0], fontsize = 14)
a.set_yticks([0.0, 0.2, 0.4, 0.6])
a.set_yticklabels(a.get_yticks(), fontsize = 14)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(save_folder, f'panel_c_msd.{ext}'), dpi = 300)
show(fig)
print(f"Panels: {PANEL_COMP}/{PANEL_FOLDER} (files {g_files}), {METHOD}: D = {fit['D']:.2f} +- {fit['D_err']:.2f} cm2/s")



#%%
''' panel d: simulated energy landscapes at three compositions (data/sims/new/landscape/landscape.x_<x>_*.dat,
    columns x (nm), y (nm), E (eV), Fx, Fy on a regular grid, x running fastest). Saved as panel_d_landscape.pdf/.png '''
landscape_folder = os.path.join(sims_folder, 'landscape')
LAND_X = (0.15, 0.5, 0.85)
LAND_A = '0.618_0.528'          # a_Se_a_S (nm) of the run shown: the dashed curve of the D vs x figure
LAND_FILE = 'landscape.x_{x:g}_a_{a}_r_3.5_sigma_25.new.dat'
LAND_CROP_NM = 16.0             # nm, side of the square shown, centred on the simulated box
LAND_CLIM = (0.0, 0.4)          # eV, the same colour scale for the three
LAND_CMAP = 'cividis'
LAND_SCALE_BAR_NM = 5.0


def load_landscape(fname):
    ''' -> x (nm), y (nm), E (ny, nx) in eV '''
    try:
        import pandas as pd            # ~10x faster than np.loadtxt for the 4e6 rows
        a = pd.read_csv(fname, sep = r'\s+', header = None, usecols = [0, 1, 2]).to_numpy()
    except ImportError:
        a = np.loadtxt(fname, usecols = (0, 1, 2))
    x, y = np.unique(a[:, 0]), np.unique(a[:, 1])
    return x, y, a[:, 2].reshape(len(y), len(x))


def plot_landscapes(maps, labels, lx, ly, name):
    ''' maps (ny, nx) in eV on the grid lx, ly (nm), one panel each, common colour scale, colorbar on the right.
        Saved as save_folder/<name>.pdf/.png '''
    lx, ly = lx - lx.mean(), ly - ly.mean()
    sx, sy = np.abs(lx) <= LAND_CROP_NM/2, np.abs(ly) <= LAND_CROP_NM/2
    fig, ax = plt.subplots(1, len(maps) + 1, figsize = (3*len(maps) + 1.0, 3),
                           gridspec_kw = dict(width_ratios = [1]*len(maps) + [0.06], wspace = 0.06,
                                              left = 0.01, right = 0.90, bottom = 0.02, top = 0.98))
    cax, ax = ax[-1], ax[:-1]
    for a, E, lab in zip(ax, maps, labels):
        im = a.imshow(E[np.ix_(sy, sx)], cmap = LAND_CMAP, vmin = LAND_CLIM[0], vmax = LAND_CLIM[1], origin = 'lower',
                      extent = (lx[sx][0], lx[sx][-1], ly[sy][0], ly[sy][-1]), interpolation = 'bilinear')
        a.text(0.05, 0.95, lab, transform = a.transAxes, va = 'top', fontsize = 14, fontweight = 'bold',
               bbox = dict(boxstyle = 'round', fc = 'w', ec = 'gray', alpha = 0.6))
        a.set_xticks([])
        a.set_yticks([])
    ax[0].add_artist(ScaleBar(1, 'nm', fixed_value = LAND_SCALE_BAR_NM, location = 'lower right', scale_loc = 'bottom',
                              color = 'k', box_color = 'w', box_alpha = SCALE_BAR_ALPHA, frameon = True, border_pad = 0,
                              pad = 0.3, sep = 3, width_fraction = 0.015, font_properties = {'size': 16},
                              scale_formatter = lambda v, u: f'{v:g} {u}'))   # axes in nm
    fig.canvas.draw()                                             # apply the equal aspect before reading the positions
    p_img, p_cb = ax[-1].get_position(), cax.get_position()      # colorbar as tall as the (square) images
    cax.set_position([p_cb.x0, p_img.y0, p_cb.width, p_img.height])
    cb = fig.colorbar(im, cax = cax, ticks = np.linspace(*LAND_CLIM, 3))
    cb.set_label('Energy (eV)', fontsize = 16)
    cb.ax.tick_params(labelsize = 14)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(save_folder, f'{name}.{ext}'), dpi = 300)
    show(fig)


land = [load_landscape(os.path.join(landscape_folder, LAND_FILE.format(x = xc, a = LAND_A))) for xc in LAND_X]
plot_landscapes([E for _, _, E in land], [f'x= {xc:g}' for xc in LAND_X], *land[0][:2], 'panel_d_landscape')


#%%
''' the same landscapes blurred by a gaussian of standard deviation BLUR_SD (smoothed_landscape.x_<x>_a_<a>_sd_<sd>.dat,
    E (eV) only, on the grid of the raw landscape of the same x and a). One figure per a: landscape_blur_x_<x>_a_<a> '''
BLUR_X = 0.5
BLUR_A = ('0.515_0.440', '0.618_0.528', '0.824_0.704')
BLUR_SD = (0, 0.3, 1.0)                 # nm, 0 = raw


def smoothed_file(x, a, sd):
    ''' a and sd are written as 0.44 / 0.440, 1 / 1.0 depending on the file: compare them as numbers '''
    a = tuple(float(v) for v in a.split('_'))
    for f in glob.glob(os.path.join(glob.escape(landscape_folder), f'smoothed_landscape.x_{x:g}_a_*_sd_*.dat')):
        fa, fsd = os.path.basename(f)[:-len('.dat')].split('_a_')[1].split('_sd_')
        if tuple(float(v) for v in fa.split('_')) == a and float(fsd) == sd:
            return f
    raise FileNotFoundError(f'no smoothed landscape for x = {x:g}, a = {a}, sd = {sd:g}')


def load_matrix(fname):
    try:
        import pandas as pd
        return pd.read_csv(fname, sep = r'\s+', header = None).to_numpy()
    except ImportError:
        return np.loadtxt(fname)


for a in BLUR_A:
    lx, ly, _ = load_landscape(os.path.join(landscape_folder, LAND_FILE.format(x = BLUR_X, a = a)))
    maps = [load_matrix(smoothed_file(BLUR_X, a, sd)) for sd in BLUR_SD]
    assert all(m.shape == (len(ly), len(lx)) for m in maps), f'smoothed landscapes of {a} not on the raw grid'
    plot_landscapes(maps, [f'σ= {sd:g} nm' if sd else 'raw' for sd in BLUR_SD], lx, ly, f'landscape_blur_x_{BLUR_X:g}_a_{a}')
    print(f"a = {a}: std(V) = {', '.join(f'{m.std()*1e3:.1f}' for m in maps)} meV for sd = {BLUR_SD} nm")

# %%
