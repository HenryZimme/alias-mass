"""Known-answer test of the coarse-to-fine (c2f) argmin in FALC (falc.falc_argmin).

FALC is the two-harmonic least-squares period search (Harris et al. 1989); A_R is
the Monte Carlo alias rate. The reference is the exhaustive argmin of RSS over the
whole fine grid (range_rss on all N_FREQ_FINE frequencies). falc_argmin searches
only fine frequencies within one coarse step of the FALC_N_PEAKS best coarse local
minima, so it can strand the answer when the coarse stage misses the right basin.

Sweep: true frequency f = fc[i] + u * dfc, u in [0, 1) the offset between coarse grid
points, i over 40 coarse cells across the band; truth shapes are the first 12
Fourier models of the fixture corpus with the period replaced; random rotation
phase per trial. Cadences: uniform, chebyshev, log, two random anchored, N = 8 and 12.

Measured per (u, cadence, sigma):
  mismatch      c2f index != exhaustive index
  stranded      mismatch with the exhaustive answer > 1 coarse step from the coarse argmin
  verdict flip  correct(c2f) != correct(exhaustive); only this moves A_R
and the same against coarse-grid density (N_FREQ_GRID 12 to 400, sigma = 0.04) for the margin.

Run:  python tests/kat_refinement.py
Out:  tests/kat_out/refinement_surface.png, refinement_margin.png, refinement_ar.png, refinement.csv
Exit 1 if, at the configured N_FREQ_GRID, the verdict-flip rate over the noisy trials
(sigma > 0) exceeds 1e-3, or the mean |A_R(c2f) - A_R(exhaustive)| over (N, cadence,
sigma, shape), noiseless included, exceeds 1e-3.
"""
import os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault('CADENCE_DATA_DIR', str(ROOT / 'tests' / 'golden' / 'fixture'))
sys.path.insert(0, str(ROOT / 'tests' / 'cpu_shim')); sys.path.insert(0, str(ROOT / 'lib'))
import warnings; warnings.filterwarnings('ignore')
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

import config
import cadences as cad
import falc
import cross_validation as cval
from corpus import load_records

OUT = ROOT / 'tests' / 'kat_out'; OUT.mkdir(exist_ok=True)
TOL, TB, GAP = config.TOL_FRAC, config.T_BLOCK, config.MIN_GAP_HR
NF0 = config.N_FREQ_GRID
SHAPES = [r._model['coeffs'] for r in load_records()][:12]
N_U, N_CELLS, N_TR = 20, 40, 6          # offsets, coarse cells, trials per (cell, u, shape)


def cadences(n):
    r = np.random.default_rng(n)
    return {'uniform': np.linspace(0, TB, n), 'chebyshev': cad.make_chebyshev(n), 'log': cad.make_log(n),
            'rand_a': cad.anchored_mingap_cadences(n, 1, TB, GAP, r)[0],
            'rand_b': cad.anchored_mingap_cadences(n, 1, TB, GAP, r)[0]}


def mags(phi, c):
    out = np.full_like(phi, c[0])
    for k in range(1, (len(c) - 1) // 2 + 1):
        out += c[2 * k - 1] * np.cos(2 * np.pi * k * phi) + c[2 * k] * np.sin(2 * np.pi * k * phi)
    return out


def run(t_hr, sigma, nf, seed):
    """return one row per (cell, u, shape, trial) for cadence t_hr at noise sigma and nf coarse points."""
    config.N_FREQ_GRID = nf                                  # freq_grid() reads it at call time
    fc, ff = falc.freq_grid(), falc.freq_grid(config.N_FREQ_FINE)
    dfc, dff = fc[1] - fc[0], ff[1] - ff[0]
    cells = np.unique(np.linspace(1, len(fc) - 3, N_CELLS).astype(int))
    u = (np.arange(N_U) + 0.5) / N_U
    rng = np.random.default_rng(seed)
    ftrue = (fc[cells][:, None] + u[None] * dfc).ravel()                 # (cells*U,)
    S, T = len(SHAPES), N_TR
    jd = t_hr / 24.0
    f_ = np.repeat(ftrue, S * T); P = 24.0 / f_
    shp = np.tile(np.repeat(np.arange(S), T), len(ftrue))
    off = rng.uniform(0, 1, len(f_))
    phi = ((jd[None] * f_[:, None]) + off[:, None]) % 1.0
    C = np.stack(SHAPES)[shp]
    Y = np.empty_like(phi)
    for i in range(len(f_)):
        Y[i] = mags(phi[i], C[i])
    Y += rng.normal(0, sigma, Y.shape) if sigma > 0 else 0
    _, c2f = falc.falc_argmin(Y[None], jd[None]); c2f = c2f[0]
    full = np.argmin(falc.range_rss(falc.range_operator(jd, ff), Y), axis=1)
    # coarse argmin, independently, to classify stranding
    ic = np.argmin(falc.range_rss(falc.range_operator(jd, fc), Y), axis=1)
    ok = lambda j: np.abs(24 / ff[j] - P) / P < TOL
    return pd.DataFrame(dict(
        u=np.repeat(np.tile(u, len(cells)), S * T), f_true=f_, shape=shp,
        mismatch=c2f != full, stranded=(c2f != full) & (np.abs(ff[full] - fc[ic]) > dfc + 1e-12),
        flip=ok(c2f) != ok(full), ok_c2f=ok(c2f), ok_full=ok(full),
        err_fine=np.abs(ff[c2f] - f_) / dff, dfc_over_dff=dfc / dff))


rows = []
for n in (8, 12):
    for name, t in cadences(n).items():
        for sigma in (0.0, 0.04, 0.1):
            for nf in (12, 25, 50, 100, NF0, 400):
                if nf != NF0 and sigma != 0.04:
                    continue
                d = run(t, sigma, nf, seed=cval._stable_hash((n, name, sigma)))
                d['n_obs'], d['cadence'], d['sigma'], d['n_coarse'] = n, name, sigma, nf
                rows.append(d)
                print(f'N={n:2d} {name:9s} sigma={sigma:<4} Fc={nf:3d}  mismatch={d.mismatch.mean():.4f} '
                      f'stranded={d.stranded.mean():.4f} flip={d.flip.mean():.4f}')
config.N_FREQ_GRID = NF0
df = pd.concat(rows, ignore_index=True)
df.drop(columns=[]).groupby(['n_obs', 'cadence', 'sigma', 'n_coarse']).agg(
    rows=('mismatch', 'size'), mismatch=('mismatch', 'mean'), stranded=('stranded', 'mean'),
    flip=('flip', 'mean'), ar_c2f=('ok_c2f', lambda x: 1 - x.mean()),
    ar_full=('ok_full', lambda x: 1 - x.mean())).to_csv(OUT / 'refinement.csv')


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# figure 1: failure surface against offset, configured grid
base = df[df.n_coarse == NF0]
fig, axs = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
for j, sigma in enumerate((0.0, 0.04, 0.1)):
    for i, met in enumerate(('mismatch', 'flip')):
        ax = axs[i, j]
        for k, ((n, cadence), g) in enumerate(base[base.sigma == sigma].groupby(['n_obs', 'cadence'])):
            s = g.groupby('u')[met].agg(['sum', 'size'])
            lo, hi = wilson(s['sum'], s['size'])
            ax.plot(s.index, s['sum'] / s['size'], '-o', ms=2, lw=1, color=f'C{k}', label=f'N={n} {cadence}')
            ax.fill_between(s.index, lo, hi, color=f'C{k}', alpha=.08, lw=0)
        ax.axhline(0, color='k', lw=.5)
        ax.set_title(f"{'index mismatch (c2f vs exhaustive)' if met == 'mismatch' else 'correct/alias verdict flip'}, sigma={sigma}", fontsize=8)
        ax.set_ylabel('rate'); ax.set_xlabel('true-frequency offset u between coarse points')
axs[0, 0].legend(fontsize=6, ncol=2)
fig.suptitle(f'coarse-to-fine failure surface, N_FREQ_GRID={NF0} (band = 95% Wilson)')
fig.tight_layout(); fig.savefig(OUT / 'refinement_surface.png', dpi=130)

# figure 2: margin against coarse-grid density, sigma = 0.04
m = df[df.sigma == 0.04].groupby(['n_coarse']).agg(mismatch=('mismatch', 'mean'), stranded=('stranded', 'mean'),
                                                   flip=('flip', 'mean'), n=('flip', 'size'))
mm = df[df.sigma == 0.04].groupby(['n_coarse', 'u']).flip.mean().unstack(0)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for met in ('mismatch', 'stranded', 'flip'):
    axs[0].plot(m.index, m[met].clip(lower=1e-6), '-o', label=met)
axs[0].axvline(NF0, color='k', ls='--', lw=1); axs[0].text(NF0, 1.5e-6, ' configured', fontsize=7)
axs[0].axhline(1 / m.n.iloc[0], color='grey', ls=':', lw=1); axs[0].text(12, 1.2 / m.n.iloc[0], 'one event', fontsize=7)
axs[0].set_xscale('log'); axs[0].set_yscale('log'); axs[0].set_xlabel('N_FREQ_GRID (coarse points)')
axs[0].set_ylabel('rate over all rows (0 drawn at 1e-6)'); axs[0].legend(fontsize=7)
for nf in mm.columns:
    axs[1].plot(mm.index, mm[nf], '-o', ms=2, label=f'Fc={nf}')
axs[1].set_xlabel('offset u'); axs[1].set_ylabel('verdict-flip rate'); axs[1].legend(fontsize=7)
fig.suptitle('margin: refinement failure vs coarse-grid density, sigma = 0.04, all cadences pooled')
fig.tight_layout(); fig.savefig(OUT / 'refinement_margin.png', dpi=130)

# figure 3: A_R per (cadence, shape), c2f against exhaustive; noiseless frequency accuracy
a = base.groupby(['n_obs', 'cadence', 'sigma', 'shape']).agg(c=('ok_c2f', 'mean'), f=('ok_full', 'mean'))
fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
for k, s in enumerate((0.0, 0.04, 0.1)):
    g = a.xs(s, level='sigma')
    axs[0].plot(1 - g.f, 1 - g.c, '.', color=f'C{k}', label=f'sigma={s}')
axs[0].plot([0, 1], [0, 1], 'k--', lw=1); axs[0].set_xlabel('A_R, exhaustive fine argmin')
axs[0].set_ylabel('A_R, falc_argmin (coarse-to-fine)'); axs[0].legend(fontsize=7)
dAR = float(np.abs(a.c - a.f).mean())
axs[0].set_title(f'per (cadence, asteroid shape): mean |dA_R| = {dAR:.2e}', fontsize=8)
z = base[base.sigma == 0]
e = z.groupby('u').err_fine.agg(['mean', 'max'])
axs[1].plot(e.index, e['max'], '-o', ms=3, label='max'); axs[1].plot(e.index, e['mean'], '-o', ms=3, label='mean')
axs[1].axhline(.5, color='k', ls='--', lw=1); axs[1].text(0, .52, 'half a fine step', fontsize=7)
axs[1].set_xlabel('offset u'); axs[1].set_ylabel('|f_rec - f_true| / fine step'); axs[1].legend(fontsize=7)
axs[1].set_title('noiseless: recovered frequency accuracy', fontsize=8)
fig.tight_layout(); fig.savefig(OUT / 'refinement_ar.png', dpi=130)

flip0 = base[base.sigma > 0].flip.mean()
print(f'\nconfigured Fc={NF0}: rows={len(base):,}  mismatch={base.mismatch.mean():.2e}  '
      f'stranded={base.stranded.mean():.2e}  flip={base.flip.mean():.2e}  mean|dA_R|={dAR:.2e}  '
      f'noiseless max err={z.err_fine.max():.2f} fine steps')
print(m.to_string())
sys.exit(1 if (flip0 > 1e-3 or dAR > 1e-3) else 0)
