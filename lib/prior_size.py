"""Sweeps the prior size: the held-out cost of ranking cadences by alias mass on a subsampled population prior.

The subsamples are drawn from the training set of each cross-validation fold and
compared with the pick made on the whole training set.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import folds as fo
from benchmark import load_corpus, ar_corpus, proxy_matrix, stratified_cadence_pool
from config import cfg, DATA_DIR as _DATA_DIR, BASE_SEED
from corpus import load_records, P_SPLIT_HR
from console import bar, postfix

DATA_DIR = Path(_DATA_DIR)


# prior-size sweep
def prior_draws(rng, n_pop, n_full, lo_idx, hi_idx, f_lo, reps, stratify=True):
    """(reps, n_pop) subsample indices into a training corpus of n_full asteroids.

    With stratify, each draw takes round(n_pop * f_lo) indices from lo_idx (P <
    P_SPLIT_HR) and the rest from hi_idx. The rng calls are the same, in the same order,
    as one draw at a time. run_prior_sweep shares one rng across the sizes
    of a unit, so a row's draw is regenerated from its rng_seed by replaying the sizes
    in sorted order up to its own."""
    idx = []
    for _ in range(reps):
        if n_pop == n_full:
            idx.append(np.arange(n_full))
        elif stratify:
            k_lo = int(np.clip(round(n_pop * f_lo), 0, len(lo_idx)))
            idx.append(np.r_[rng.choice(lo_idx, k_lo, replace=False),
                             rng.choice(hi_idx, n_pop - k_lo, replace=False)])
        else:
            idx.append(rng.choice(n_full, size=n_pop, replace=False))
    return np.stack(idx)


def run_prior_sweep(period_bin='short', n_obs_list=(8, 12),
                             sizes=None, n_boot=None, n_cad=None, ref_trials=None, n_pools=None,
                             temperature=None, seed=BASE_SEED, stratify=True,
                             out_path=None, out_refs=None, verbose=True):
    """held-out cost of ranking cadences by alias mass with a subsampled population prior.

    For each fold, (N, pool) and n_pop: `n_boot` subsamples of the fold's training
    asteroids. Each ranks the pool of `n_cad` cadences by mean alias mass over the
    subsample, and its top-1 pick is scored on the held-out fold (ref_h, `ref_trials`
    FALC trials per asteroid). The reference is the pick made on the fold's whole
    training set, so

    excess_pp = 100 * (ref_h[top-1 of the subsample] - ref_h[top-1 of the training set])

    is what the smaller prior costs out of sample. rho_raw is the Spearman between the
    subsample's alias mass and ref_h over the pool. Folds pool in the summary.

    Composition: with `stratify`, every draw holds round(n_pop * f_lo) asteroids with
    P < P_SPLIT_HR, f_lo being the training set's fraction; the realised fraction is
    recorded either way.

    Defaults other than n_obs_list read config (PRIOR_SWEEP_SIZES, PRIOR_SWEEP_BOOT,
    BENCH_N_CAD, PRIOR_SWEEP_REF_TRIALS, PRIOR_SWEEP_POOLS). Writes
    06_prior_sweep_{bin}.parquet (one row per draw; out_path) and
    06_prior_refs_{bin}.parquet (ref_h and the training alias mass per fold, pool and
    cadence; out_refs), under DATA_DIR unless a path is given. Returns the draw rows.
    """
    sizes      = tuple(cfg.PRIOR_SWEEP_SIZES if sizes is None else sizes)
    n_boot     = cfg.PRIOR_SWEEP_BOOT if n_boot is None else n_boot
    n_cad      = cfg.BENCH_N_CAD if n_cad is None else n_cad
    ref_trials = cfg.PRIOR_SWEEP_REF_TRIALS if ref_trials is None else ref_trials
    n_pools    = cfg.PRIOR_SWEEP_POOLS if n_pools is None else n_pools
    recs  = load_records(DATA_DIR, period_bin)
    fl    = fo.load(recs, DATA_DIR)
    rows, refs = [], []
    units = [(f, n, q) for f in range(len(fl)) for n in n_obs_list for q in range(n_pools)]
    pb    = bar(total=len(units), desc='prior sweep', unit='pool', disable=not verbose)
    for f, n_obs, pool in units:
        postfix(pb, f'fold {f} n={n_obs} pool {pool}')
        train  = [str(r.object_id) for j, g in enumerate(fl) if j != f for r in g]
        corpus = load_corpus(period_bin, train)
        held   = load_corpus(period_bin, [str(r.object_id) for r in fl[f]])
        n_full = len(corpus['oids'])
        lo_idx = np.where(corpus['periods'] < P_SPLIT_HR)[0]
        hi_idx = np.where(corpus['periods'] >= P_SPLIT_HR)[0]
        f_lo   = len(lo_idx) / n_full
        # prime and decimal offsets give each (pool, fold, N) its own RNG streams
        ps     = seed + 104_729 * pool
        obs_all, _ = stratified_cadence_pool(n_obs, corpus, n_cad, seed=ps + 13 * f)
        ref_h  = ar_corpus(obs_all, held, ref_trials, seed=ps + 15_485_863 + 1000 * f)
        Hm     = proxy_matrix(obs_all, corpus, 'am', temperature)
        full   = int(np.argmin(Hm.mean(1)))
        refs.append(pd.DataFrame({'fold': f, 'n_obs': n_obs, 'pool': pool,
                                  'cadence': np.arange(len(obs_all)), 'ref_h': ref_h,
                                  'am_train': Hm.mean(1),
                                  'obs_times': [','.join(f'{x:.17g}' for x in t) for t in obs_all]}))
        rng_seed = ps + 1000 * n_obs + 7 * f
        rng    = np.random.default_rng(rng_seed)
        rank_h = rankdata(ref_h)
        for n_pop in sorted({int(min(s_, n_full)) for s_ in sizes} | {n_full}):
            reps = 1 if n_pop == n_full else n_boot
            idx  = prior_draws(rng, n_pop, n_full, lo_idx, hi_idx, f_lo, reps, stratify)
            H    = Hm[:, idx].mean(axis=-1)
            top1 = np.argmin(H, axis=0)
            rows.append(pd.DataFrame({
                'period_bin': period_bin, 'fold': f, 'n_obs': n_obs, 'pool': pool, 'n_pop': n_pop,
                'n_train': n_full, 'draw': np.arange(reps), 'rng_seed': rng_seed,
                'frac_lo': np.mean(corpus['periods'][idx] < P_SPLIT_HR, axis=1),
                'top1': top1, 'ref_top1': full, 'top1_ar_heldout': ref_h[top1], 'ref_ar_heldout': ref_h[full],
                'excess_pp': 100.0 * (ref_h[top1] - ref_h[full]),
                'rho_raw': _spearman_cols(H, rank_h), 'stratified': bool(stratify)}))
        pb.update(1)
    pb.close()

    df = pd.concat(rows, ignore_index=True)
    df.to_parquet(Path(out_path) if out_path else DATA_DIR / f'06_prior_sweep_{period_bin}.parquet',
               index=False, compression='zstd')
    pd.concat(refs, ignore_index=True).to_parquet(
        Path(out_refs) if out_refs else DATA_DIR / f'06_prior_refs_{period_bin}.parquet', index=False)
    return df


def _spearman_cols(H, rank_b):
    """spearmanr(H[:, j], b) for every column j, b given as its ranks."""
    rh = rankdata(H, axis=0)
    x  = rh - rh.mean(axis=0)
    y  = rank_b - rank_b.mean()
    r  = (x * y[:, None]).sum(0) / np.sqrt((x * x).sum(0) * (y * y).sum())
    return np.clip(r, -1.0, 1.0)


def summarize_prior_sweep(df):
    """per (N, n_pop), pooled over folds, pools and draws: the held-out cost of
    ranking on a smaller prior.

    excess_* are in percentage points of A_R; p_excess_le_0_5 is the fraction of
    draws within 0.5 pp of the whole-training-set pick."""
    d = df.assign(same_pick=lambda x: x.top1 == x.ref_top1)
    g = d.groupby(['n_obs', 'n_pop'])
    return pd.DataFrame({
        'n_draws': g.size(),
        'heldout_ar_mean': g.top1_ar_heldout.mean(),
        'excess_mean': g.excess_pp.mean(),
        'excess_median': g.excess_pp.median(),
        'excess_lo': g.excess_pp.quantile(0.025),
        'excess_hi': g.excess_pp.quantile(0.975),
        'p_excess_le_0_5': g.excess_pp.apply(lambda x: float((x <= 0.5).mean())),
        'p_same_pick': g.same_pick.mean(),
        'rho_median': g.rho_raw.median(),
        'frac_lo_mean': g.frac_lo.mean()}).reset_index()
