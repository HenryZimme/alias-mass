"""Scores one shared set of random cadences per N on every short-bin asteroid: the reference alias rates the calibration and the proxy benchmark read.

A_R is the Monte Carlo alias rate of FALC, the two-harmonic least-squares period
search of Harris et al. (1989), with the production settings (FALC_N_PEAKS
refinement, FALC_DTYPE, the fused kernels where they pass their check). Asteroid a
gets the noise and phase seed noise_seed() + SEED_ASTEROID_STRIDE * a for every
cadence and every N, so cadences are compared on common random numbers.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import falc
import stages
from cadences import anchored_mingap_cadences
from config import (cfg, DATA_DIR, N_OBS_VALUES, T_BLOCK, MIN_GAP_HR, NOISE_SIGMA, BASE_SEED,
                    SEED_ASTEROID_STRIDE, SEED_SHARED_CADENCES, SEED_SHARED_NOISE)
from console import bar, item, postfix
from corpus import bin_records

CADENCES = '03_shared_cadences.parquet'
COUNTS   = '03_shared_ar.parquet'
BLOCK    = 500     # cadences per resume file, the unit a resumed run skips
# checkpoint column of each falc.alias_rate_matrix failure class
CLASSES  = (('correct', 'correct'), ('oneday', '1day'), ('halfperiod', 'halfperiod'), ('other', 'other'))


def cadences(n, n_cad=None, seed=BASE_SEED):
    """(n_cad, n) anchored min-gap cadences in h (t_1 = 0, t_n = T_BLOCK, every gap >= MIN_GAP_HR).

    n_cad defaults to cfg.SHARED_N_CAD; offset SEED_SHARED_CADENCES is a stream no other draw uses."""
    n_cad = int(cfg.SHARED_N_CAD if n_cad is None else n_cad)
    return anchored_mingap_cadences(n, n_cad, T_BLOCK, MIN_GAP_HR,
                                    np.random.default_rng(seed + SEED_SHARED_CADENCES + n))


def noise_seed(seed=BASE_SEED):
    """base of the per-asteroid noise and phase seeds of the shared set."""
    return seed + SEED_SHARED_NOISE


def counts(obs_all, recs, n_trials, seed, progress=None):
    """FALC results of every cadence in obs_all (n_cad, N) h on `recs`, asteroid a seeded seed + SEED_ASTEROID_STRIDE * a.

    Returns {alias_rate, correct, oneday, halfperiod, other}, each (n_cad, n_ast);
    progress is a bar label."""
    seeds = [seed + SEED_ASTEROID_STRIDE * a for a in range(len(recs))]
    m     = falc.alias_rate_matrix([r._model for r in recs], [float(r.period) for r in recs],
                                   obs_all, n_trials, NOISE_SIGMA, seeds, progress=progress)
    # drop cached draws and free the device pool before the next, differently sized matrix
    falc.falc_clear_draw_cache()
    return {'alias_rate': m['alias_rate'], **{c: m[k] for c, k in CLASSES}}


def _block_dir(d, key, verbose):
    bd = d / '03_shared'
    sf = bd / 'stamp.json'
    if bd.exists() and (not sf.exists() or json.loads(sf.read_text())['stamp'] != key):
        shutil.rmtree(bd)
        if verbose:
            item('removed stale shared-set blocks (code or config changed)', progress=True)
    bd.mkdir(parents=True, exist_ok=True)
    sf.write_text(json.dumps({'stamp': key}))
    return bd


def run_shared(period_bin='short', n_obs_values=None, n_cad=None, n_trials=None, seed=BASE_SEED,
               data_dir=None, verbose=True):
    """score n_cad random cadences per N (default cfg.SHARED_N_CAD for every N in N_OBS_VALUES)
    with n_trials trials (default cfg.SHARED_N_TRIALS) on every asteroid of the bin.

    Blocks of BLOCK cadences are checkpointed under <data_dir>/03_shared/ with a stamp
    of the code, config and arguments, so an interrupted run resumes and a changed one
    starts over. Writes 03_shared_cadences.parquet (n_obs, cadence, obs_times) and
    03_shared_ar.parquet (n_obs, cadence, object_id, the failure-class counts correct,
    oneday, halfperiod, other and n_trials; counts and cadence are int16, so n_cad and
    n_trials must stay below 32768). Returns the counts table."""
    d            = Path(data_dir or DATA_DIR)
    n_obs_values = tuple(N_OBS_VALUES if n_obs_values is None else n_obs_values)
    n_cad        = int(cfg.SHARED_N_CAD if n_cad is None else n_cad)
    n_trials     = int(cfg.SHARED_N_TRIALS if n_trials is None else n_trials)
    top          = np.iinfo(np.int16).max
    if n_cad > top or n_trials > top:
        raise ValueError(f'n_cad = {n_cad}, n_trials = {n_trials}: cadence indices and counts are '
                         f'stored as int16; use at most {top} of each')
    recs = bin_records(period_bin, d)
    ids  = [str(r.object_id) for r in recs]
    key  = hashlib.md5(json.dumps([stages.fingerprint(COUNTS), period_bin, n_obs_values, n_cad,
                                   n_trials, seed, ids]).encode()).hexdigest()[:16]
    bd    = _block_dir(d, key, verbose)
    units = [(n, b) for n in n_obs_values for b in range(0, n_cad, BLOCK)]
    if verbose:
        item(f'{n_cad:,} cadences per n in {n_obs_values} x {len(recs)} asteroids, {n_trials:,} trials',
             progress=True)
    pb    = bar(total=len(units), desc='shared set', unit='block', disable=not verbose)
    times = []
    for n in n_obs_values:
        cads = cadences(n, n_cad, seed)
        times.append(pd.DataFrame({'n_obs': np.int8(n), 'cadence': np.arange(n_cad, dtype=np.int16),
                                   'obs_times': [','.join(f'{x:.17g}' for x in t) for t in cads]}))
        for b in range(0, n_cad, BLOCK):
            f = bd / f'N{n}_{b:05d}.parquet'
            if not f.exists():
                postfix(pb, f'n={n} cadences {b}-{min(b + BLOCK, n_cad) - 1}')
                m = counts(cads[b:b + BLOCK], recs, n_trials, noise_seed(seed))
                C = len(m['correct'])
                pd.DataFrame({'n_obs': np.int8(n),
                              'cadence': np.repeat(np.arange(b, b + C), len(ids)).astype(np.int16),
                              'object_id': np.tile(ids, C),
                              **{c: m[c].ravel().astype(np.int16) for c, _ in CLASSES},
                              'n_trials': np.int16(n_trials)}).to_parquet(f, index=False)
            pb.update(1)
    pb.close()
    per = pd.concat([pd.read_parquet(bd / f'N{n}_{b:05d}.parquet') for n, b in units], ignore_index=True)
    per.to_parquet(d / COUNTS, index=False, compression='zstd')
    pd.concat(times, ignore_index=True).to_parquet(d / CADENCES, index=False, compression='zstd')
    return per


def times(n, data_dir=None):
    """(n_cad, n) shared cadences in h at N = n, in cadence order."""
    t = pd.read_parquet(Path(data_dir or DATA_DIR) / CADENCES, filters=[('n_obs', '==', int(n))])
    t = t.sort_values('cadence')
    return np.array([[float(x) for x in s.split(',')] for s in t.obs_times], dtype=float).reshape(len(t), int(n))


def matrix(n, oids, data_dir=None):
    """the shared set at N = n on the asteroids `oids`, in that column order.

    Returns {obs (n_cad, n) h, n_trials, alias_rate and the counts correct, oneday,
    halfperiod, other, each (n_cad, len(oids))}."""
    d    = Path(data_dir or DATA_DIR)
    g    = pd.read_parquet(d / COUNTS, filters=[('n_obs', '==', int(n))])
    oids = [str(o) for o in oids]
    col  = pd.Index(oids).get_indexer(g.object_id.astype(str))
    have = set(g.object_id.astype(str))
    lost = [o for o in oids if o not in have]
    if lost:
        raise RuntimeError(f'{len(lost)} asteroids (first {lost[0]}) are not in {COUNTS} at n={n}; '
                           'rerun the shared reference stage on this corpus')
    obs  = times(n, d)
    keep = col >= 0
    ci   = g.cadence.to_numpy()[keep]
    out  = {'obs': obs, 'n_trials': int(g.n_trials.iloc[0])}
    for c, _ in CLASSES:
        a = np.zeros((len(obs), len(oids)), dtype=np.int64)
        a[ci, col[keep]] = g[c].to_numpy()[keep]
        out[c] = a
    out['alias_rate'] = (out['n_trials'] - out['correct']) / out['n_trials']
    return out
