"""Tabulates the held-out results of the cross-validation from its rows, without the GPU stack.

The rows are 07_crossfit_{bin}.parquet. The module holds the replicate winners, the
two-level bootstrap, the sub-band rates of the random-cadence population and its
Pareto front, with NumPy and pandas only, so reporting can use it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import cfg, DATA_DIR
from corpus import P_SPLIT_HR


def fold_winners(period_bin='short', data_dir=None):
    """{n_obs: [(fold, rep, times in h)]}: every replicate winner of the cross-validation.

    A replicate winner is the run with the lowest training A_R (Monte Carlo alias
    rate) among one replicate's CMA-ES (covariance matrix adaptation evolution strategy)
    runs within a fold."""
    d  = Path(data_dir or DATA_DIR)
    cf = pd.read_parquet(d / f'07_crossfit_{period_bin}.parquet')
    w  = cf[(cf.split == 'heldout') & (cf.role == 'run') & cf.winner.fillna(False).astype(bool)]
    w  = w.drop_duplicates(['n_obs', 'fold', 'rep'])
    return {int(n): [(int(r.fold), int(r.rep), np.array([float(x) for x in r.obs_times.split(',')]))
                     for r in g.itertuples(index=False)] for n, g in w.groupby('n_obs')}


def design_matrix(df):
    """held-out A_R of each replicate's winner, (n_ast, n_rep) per N.

    Returns {n: DataFrame indexed by object_id with columns fold, period_hr and one
    per rep}."""
    h = df[(df.split == 'heldout') & (df.role == 'run') & df.winner.fillna(False).astype(bool)]
    out = {}
    for n, g in h.groupby('n_obs'):
        w = g.pivot_table(index='object_id', columns='rep', values='alias_rate')
        meta = g.drop_duplicates('object_id').set_index('object_id')[['fold', 'period_hr']]
        out[n] = meta.join(w)
    return out


def heldout_table(df):
    """one row per (N, asteroid) of held-out A_R: baselines, random cadences and the
    replicate-averaged design (column design)."""
    h = df[df.split == 'heldout']
    base = h[h.rep == -1].pivot_table(index=['n_obs', 'object_id'], columns='role',
                                      values='alias_rate')
    dm = design_matrix(df)
    des = pd.concat({n: m.drop(columns=['fold', 'period_hr']).mean(axis=1) for n, m in dm.items()},
                    names=['n_obs', 'object_id']).rename('design')
    meta = h.drop_duplicates(['n_obs', 'object_id']).set_index(['n_obs', 'object_id'])[['fold', 'period_hr']]
    return meta.join(base).join(des).reset_index()


# summary bands: all asteroids, and the sub-bands below and above P_SPLIT_HR
BANDS = ('all', f'P<{P_SPLIT_HR}', f'P>={P_SPLIT_HR}')


def _band(g, band):
    if band == 'all':
        return g
    return g[g.period_hr < P_SPLIT_HR] if band.startswith('P<') else g[g.period_hr >= P_SPLIT_HR]


def two_level_draws(W, fold, n_boot, rng):
    """bootstrap of the mean replicate-averaged design A_R over two levels.

    Asteroids are resampled with replacement, and in every fold the replicates are
    resampled with replacement. W is (n_ast, n_rep), fold (n_ast,). Returns the
    (n_boot,) means and the (n_boot, n_ast) asteroid index of each draw, so a paired
    difference can reuse the same asteroids."""
    A, R = W.shape
    folds = np.unique(fold)
    means = np.empty(n_boot)
    idx   = rng.integers(0, A, (n_boot, A))
    for b in range(n_boot):
        pick = {f: rng.integers(0, R, R) for f in folds}
        per  = np.empty(A)
        for f in folds:
            m = fold == f
            per[m] = W[m][:, pick[f]].mean(1)
        means[b] = per[idx[b]].mean()
    return means, idx


def summarize(df, n_boot=None, seed=0):
    """held-out summary per N and band, saved by the notebook as 07_crossfit_summary_{bin}.csv.

    Columns: mean A_R of uniform, log and the replicate-averaged design (AR_*);
    uniform - design and log - design with 95% intervals from a paired asteroid
    bootstrap (_lo, _hi) and from the two-level bootstrap of two_level_draws (_lo2,
    _hi2); the spread of the difference over replicates (_rep_sd, _rep_min,
    _rep_max); and, when random cadences are present, the design against them.
    n_boot defaults to cfg.N_BOOT."""
    n_boot = n_boot or cfg.N_BOOT
    rng  = np.random.default_rng(seed)
    tab  = heldout_table(df)
    dm   = design_matrix(df)
    rand = sorted(c for c in tab.columns if str(c).startswith('random'))
    out  = []
    for band in BANDS:
        for n, g in tab.groupby('n_obs'):
            g = _band(g, band)
            W = dm[n].loc[g.object_id].drop(columns=['fold', 'period_hr']).to_numpy(float)
            fold = dm[n].loc[g.object_id].fold.to_numpy()
            reps = list(dm[n].drop(columns=['fold', 'period_hr']).columns)
            row = {'band': band, 'n_obs': n, 'n_ast': len(g), 'n_reps': len(reps),
                   **{f'AR_{r}': g[r].mean() for r in ('uniform', 'log')},
                   'AR_design': g.design.mean()}
            d_means, idx = two_level_draws(W, fold, n_boot, rng)
            for ref in ('uniform', 'log'):
                b   = g[ref].to_numpy()
                dlt = b - g.design.to_numpy()
                bs  = dlt[rng.integers(0, len(dlt), (n_boot, len(dlt)))].mean(1)
                tl  = b[idx].mean(1) - d_means
                per_rep = b.mean() - W.mean(0)
                row.update({f'{ref}_minus_design': dlt.mean(),
                            f'{ref}_minus_design_lo': np.percentile(bs, 2.5),
                            f'{ref}_minus_design_hi': np.percentile(bs, 97.5),
                            f'{ref}_minus_design_lo2': np.percentile(tl, 2.5),
                            f'{ref}_minus_design_hi2': np.percentile(tl, 97.5),
                            f'{ref}_minus_design_rep_sd': float(np.std(per_rep, ddof=1)) if len(reps) > 1 else np.nan,
                            f'{ref}_minus_design_rep_min': float(per_rep.min()),
                            f'{ref}_minus_design_rep_max': float(per_rep.max())})
            if rand:
                ra = g[rand].mean().to_numpy()
                row['AR_random_median'] = float(np.median(ra))
                row['AR_random_best']   = float(ra.min())
                row['design_beats_random_frac'] = float(np.mean(ra > row['AR_design']))
                per_rep = np.array([np.mean(ra > W[:, j].mean()) for j in range(W.shape[1])])
                row['design_beats_random_frac_rep_min'] = float(per_rep.min())
                row['design_beats_random_frac_rep_max'] = float(per_rep.max())
                best = g[rand[int(np.argmin(ra))]].to_numpy()
                dlt  = best - g.design.to_numpy()
                bs   = dlt[rng.integers(0, len(dlt), (n_boot, len(dlt)))].mean(1)
                row.update({'best_random_minus_design': dlt.mean(),
                            'best_random_minus_design_lo': np.percentile(bs, 2.5),
                            'best_random_minus_design_hi': np.percentile(bs, 97.5)})
            out.append(row)
    return pd.DataFrame(out)


def band_rates(per, period):
    """mean A_R per (N, random cadence) below and above P_SPLIT_HR.

    per holds the 05_cloud.parquet rows, period is {object_id: period_hr}. Returns
    columns n_obs, cadence, ar_lo (P < P_SPLIT_HR) and ar_hi."""
    x = per.assign(ar=1.0 - per.correct / per.n_trials,
                   low=per.object_id.map(period) < P_SPLIT_HR)
    g = x.groupby(['n_obs', 'cadence', 'low']).ar.mean().unstack('low')
    return g.rename(columns={True: 'ar_lo', False: 'ar_hi'}).reset_index()


def pareto_front(x, y):
    """indices of the non-dominated points (lower is better in both), sorted by x.

    The lower envelope of many noisy points sits below the true front, because it
    collects the luckiest draws, so comparing a design against it is conservative."""
    o = np.lexsort((y, x))
    keep, best = [], np.inf
    for i in o:
        if y[i] < best:
            keep.append(i); best = y[i]
    return np.array(keep, int)


def dominating(x, y, x0, y0):
    """boolean mask: points no worse than (x0, y0) in both coordinates and better in one."""
    x, y = np.asarray(x), np.asarray(y)
    return (x <= x0) & (y <= y0) & ((x < x0) | (y < y0))
