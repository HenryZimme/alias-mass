"""Scores many random cadences on the short bin, the population the Pareto figure compares the design against.

Every random cadence is scored with the cross-validation held-out seeds, so it
shares noise and phases with the held-out rows of the cross-validated design.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import cross_validation as cv
import stages
from cadences import anchored_mingap_cadences
from corpus import bin_records
from config import cfg, DATA_DIR, T_BLOCK, MIN_GAP_HR, N_TRIALS, BASE_SEED
from console import bar, item, postfix
from config import SEED_CLOUD

BLOCK = 1000      # cadences per checkpoint file, the unit a resumed run skips


def cadences(n, n_cloud, seed=BASE_SEED):
    """(n_cloud, n) anchored min-gap cadences in h (t_1 = 0, t_n = T_BLOCK, every gap
    >= MIN_GAP_HR); offset SEED_CLOUD is a stream no other draw uses."""
    return anchored_mingap_cadences(n, n_cloud, T_BLOCK, MIN_GAP_HR,
                                    np.random.default_rng(seed + SEED_CLOUD + n))


def _block_dir(d, key, verbose):
    bd = d / '05_cloud'
    sf = bd / 'stamp.json'
    if bd.exists() and (not sf.exists() or json.loads(sf.read_text())['stamp'] != key):
        shutil.rmtree(bd)
        if verbose:
            item('removed stale cloud blocks (code or config changed)', progress=True)
    bd.mkdir(parents=True, exist_ok=True)
    sf.write_text(json.dumps({'stamp': key}))
    return bd


def score_block(recs, pos, cads, n, n_trials, seed=BASE_SEED):
    """FALC failure-class counts of `cads` ({label: times in h}) on every asteroid.

    FALC is the two-harmonic least-squares period search (Harris et al. 1989). Each
    asteroid gets its cross-validation held-out seed (cross_validation.heldout_base), so a
    cadence scored here matches its held-out rows in 07_crossfit_{bin}.parquet."""
    rows, _ = cv.score(recs, cads, n_trials, cv.heldout_base(n, seed), pos)
    return pd.DataFrame(rows)


def run_cloud(period_bin='short', n_obs_values=None, n_cloud=None, n_trials=None,
              seed=BASE_SEED, data_dir=None, verbose=True):
    """score cfg.CLOUD_N random cadences per N in cfg.CLOUD_N_OBS on every asteroid of the bin.

    No random cadence is chosen on data, so every asteroid is out of sample for it.
    Each asteroid gets its cross-validation held-out seed and trial count, so the
    random cadences, uniform, log and the design's held-out rows share noise and
    phases. Blocks of BLOCK cadences are checkpointed under DATA_DIR/05_cloud/ with a
    stamp of the code, config and arguments, so an interrupted run resumes and a
    changed one starts over.

    Writes 05_cloud.parquet (failure-class counts per (N, cadence, asteroid); cadence
    is int16, so n_cloud must stay below 32768) and 05_cloud_cadences.parquet (the
    times); returns the first."""
    d        = Path(data_dir or DATA_DIR)
    n_obs_values = tuple(n_obs_values or cfg.CLOUD_N_OBS)
    n_cloud  = int(n_cloud or cfg.CLOUD_N)
    if n_cloud >= np.iinfo(np.int16).max + 1:
        raise ValueError(f'n_cloud = {n_cloud}: cadence indices are stored as int16; use fewer than 32768')
    n_trials = int(n_trials or N_TRIALS)
    recs     = bin_records(period_bin, d)
    pos      = {r.object_id: j for j, r in enumerate(recs)}
    key      = hashlib.md5(json.dumps([stages.fingerprint('05_cloud.parquet'), period_bin,
                                       n_obs_values, n_cloud, n_trials, seed,
                                       sorted(map(str, pos))]).encode()).hexdigest()[:16]
    bd       = _block_dir(d, key, verbose)
    units    = [(n, b) for n in n_obs_values for b in range(0, n_cloud, BLOCK)]
    pb       = bar(total=len(units), desc='cloud', unit='block', disable=not verbose)
    times    = []
    for n in n_obs_values:
        cads = cadences(n, n_cloud, seed)
        times.append(pd.DataFrame({'n_obs': n, 'cadence': np.arange(n_cloud),
                                   'obs_times': [','.join(f'{x:.17g}' for x in t) for t in cads]}))
        for b in range(0, n_cloud, BLOCK):
            f = bd / f'N{n}_{b:05d}.parquet'
            if not f.exists():
                postfix(pb, f'n={n} cadences {b}-{min(b + BLOCK, n_cloud) - 1}')
                block = {b + i: t for i, t in enumerate(cads[b:b + BLOCK])}
                x = score_block(recs, pos, block, n, n_trials, seed)
                pd.DataFrame({'n_obs': np.int8(n), 'cadence': x.label.astype(np.int16),
                              'object_id': x.object_id.astype(str),
                              **{c: x[c].astype(np.int16) for c in ('correct', 'oneday',
                                                                    'halfperiod', 'other')},
                              'n_trials': np.int16(n_trials)}).to_parquet(f, index=False)
            pb.update(1)
    pb.close()
    per = pd.concat([pd.read_parquet(bd / f'N{n}_{b:05d}.parquet') for n, b in units],
                    ignore_index=True)
    per.to_parquet(d / '05_cloud.parquet', index=False)
    pd.concat(times, ignore_index=True).to_parquet(d / '05_cloud_cadences.parquet', index=False)
    return per
