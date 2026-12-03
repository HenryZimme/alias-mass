"""Measures losing one exposure: the change in A_R of each cross-validated design when one exposure is dropped.

A_R is the Monte Carlo alias rate of FALC, the least-squares Fourier period search
of Harris et al. (1989). Every cadence is scored on its design's held-out fold.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import falc
import folds as fo
from config import NOISE_SIGMA, N_TRIALS, DATA_DIR, SEED_ASTEROID_STRIDE
from console import bar, postfix
from corpus import bin_records
from heldout import fold_winners


def dropout_curve(period_bin='short', n_trials=None, sigma=None, seed=0,
                  data_dir=None, verbose=True):
    """A_R of every cross-validated design with each of its exposures dropped in turn.

    The designs are the selected cadence of each replicate CMA-ES (covariance matrix
    adaptation evolution strategy) run (rep) in each fold (heldout.fold_winners).
    The full and every dropped cadence are scored on that design's held-out fold.
    Asteroid j of the bin is seeded seed + 1000 j, so the full and dropped cadences
    see the same noise and phases and the difference is paired by asteroid.

    Returns one row per (design, dropped exposure, asteroid) with columns fold, rep,
    n_obs, drop_pos, drop_time_hr, object_id, period_hr, ar_full, ar_drop, n_trials
    and seed. summarize_dropout pools it.
    """
    d        = Path(data_dir or DATA_DIR)
    n_trials = int(n_trials or N_TRIALS)
    sigma    = float(NOISE_SIGMA if sigma is None else sigma)
    recs     = bin_records(period_bin, d)
    pos      = {r.object_id: j for j, r in enumerate(recs)}
    fl       = fo.load(recs, d)
    wins     = fold_winners(period_bin, d)
    rows     = []
    pb       = bar(total=sum(len(v) for v in wins.values()), desc='dropout', unit='cad',
                   disable=not verbose)
    for n, ws in wins.items():
        for f, rep, obs in ws:
            postfix(pb, f'n={n} fold {f} rep {rep}')
            test  = fl[f]
            seeds = [seed + SEED_ASTEROID_STRIDE * pos[r.object_id] for r in test]
            mods, per = [r._model for r in test], [r.period for r in test]
            full = falc.alias_rate_matrix(mods, per, obs[None], n_trials, sigma, seeds)['alias_rate'][0]
            drop = falc.alias_rate_matrix(mods, per, np.stack([np.delete(obs, k) for k in range(len(obs))]),
                                          n_trials, sigma, seeds)['alias_rate']
            for k in range(len(obs)):
                rows.append(pd.DataFrame({
                    'fold': f, 'rep': rep, 'n_obs': n, 'drop_pos': k, 'drop_time_hr': float(obs[k]),
                    'object_id': [str(r.object_id) for r in test], 'period_hr': per,
                    'ar_full': full, 'ar_drop': drop[k], 'n_trials': n_trials, 'seed': seeds}))
            pb.update(1)
        falc.falc_clear_draw_cache()   # cached noise draws and device memory are per n_obs
    pb.close()
    return pd.concat(rows, ignore_index=True)


def summarize_dropout(per):
    """pool dropout_curve output into one row per (n_obs, drop_pos).

    Each asteroid's ar_drop - ar_full is first averaged over replicates.
    Columns: n_obs, drop_pos (index into the design's times), drop_time_hr_mean,
    baseline_ar (mean ar_full), delta_ar (mean change over asteroids), mean_ar
    (baseline_ar + delta_ar), delta_se (paired standard error, NaN for one
    asteroid) and n_asteroids.
    """
    x = per.assign(delta=per.ar_drop - per.ar_full)
    a = x.groupby(['n_obs', 'drop_pos', 'object_id']).agg(
        delta=('delta', 'mean'), ar_full=('ar_full', 'mean'), drop_time_hr=('drop_time_hr', 'mean'))
    out = []
    for (n, k), g in a.groupby(level=['n_obs', 'drop_pos']):
        out.append({'n_obs': n, 'drop_pos': k, 'drop_time_hr_mean': float(g.drop_time_hr.mean()),
                    'baseline_ar': float(g.ar_full.mean()), 'delta_ar': float(g.delta.mean()),
                    'mean_ar': float(g.ar_full.mean() + g.delta.mean()),
                    'delta_se': float(g.delta.std(ddof=1) / np.sqrt(len(g))) if len(g) > 1 else np.nan,
                    'n_asteroids': len(g)})
    return pd.DataFrame(out)
