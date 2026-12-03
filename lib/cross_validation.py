"""Designs cadences by k-fold cross-validation on the short bin and scores them on the held-out folds.

Each fold's design is chosen on the training folds and scored out of sample on
shared noise draws; design_bin trains the same procedure on every asteroid of a
bin, in sample.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from config import (cfg, DATA_DIR, T_BLOCK, MIN_GAP_HR, N_OBS_VALUES, N_TRIALS,
                    NOISE_SIGMA, BASE_SEED)
import falc
import cmaes
from alias_mass import make_alias_mass_loss_fn
from cadences import make_log, anchored_mingap_cadences, get_archetype_inits
from corpus import bin_records
from console import item, bar, postfix, timer
import stages
from config import SEED_ASTEROID_STRIDE, SEED_FOLD_STRIDE, SEED_DESIGN_STARTS, SEED_HELDOUT, SEED_TRAIN, SEED_BASELINE_RANDOM

# lib modules whose code (stages.code_text: no comments or docstrings) is hashed into the resume stamp
STAMP_MODULES = ('config.py', 'falc.py', 'alias_mass.py', 'cadences.py', 'cmaes.py', 'alcdef.py',
                 'corpus.py', 'cross_validation.py', 'folds.py', 'cuda_preload.py')


# Seed streams: each draw adds a fixed offset to BASE_SEED (selection 0, held-out
# scoring 1_000_000 + n, training scoring 2_000_000 + n, baseline random cadences
# 77_000 + n, fold starts 1000 * fold + n), and a scored asteroid i adds 1000 * i. The
# stride 1000 exceeds every offset in n, so streams that differ only in N stay distinct.
def heldout_base(n, seed=BASE_SEED):
    """base seed of the held-out scoring stream for N = n."""
    return seed + SEED_HELDOUT + n


def train_base(n, seed=BASE_SEED):
    """base seed of the training scoring stream for N = n."""
    return seed + SEED_TRAIN + n


def score(recs, cads, n_trials, base, pos=None, keep_best=False):
    """FALC results of every cadence in `cads` ({label: times in h}) on `recs`.

    FALC is the two-harmonic least-squares period search (Harris et al. 1989).
    Asteroid i is seeded base + 1000 * pos[object_id] (its index in `recs` when pos
    is None), so every cadence sees the same noise and phases.

    Returns (rows, best): one row per (cadence, asteroid) with alias_rate and the
    failure-class counts correct, oneday (1-day alias), halfperiod and other; and,
    with keep_best, the recovered fine-grid index per trial, (n_cad, n_ast, n_trials)
    int16, else None."""
    live = [r for r in recs if r._model is not None]
    if not live or not cads:
        return [], None
    key  = (lambda i, r: i) if pos is None else (lambda i, r: pos[r.object_id])
    seeds = [base + SEED_ASTEROID_STRIDE * key(i, r) for i, r in enumerate(live)]
    labels = list(cads)
    m = falc.alias_rate_matrix([r._model for r in live], [r.period for r in live],
                               np.stack([np.asarray(cads[l], float) for l in labels]),
                               n_trials, NOISE_SIGMA, seeds, keep_best=keep_best)
    rows = []
    for c, lbl in enumerate(labels):
        for a, r in enumerate(live):
            rows.append({'label': lbl, 'object_id': r.object_id, 'period_hr': r.period,
                         'seed': seeds[a], 'alias_rate': float(m['alias_rate'][c, a]),
                         'correct': int(m['correct'][c, a]), 'oneday': int(m['1day'][c, a]),  # column name 'oneday', not '1day'
                         'halfperiod': int(m['halfperiod'][c, a]), 'other': int(m['other'][c, a])})
    return rows, m.get('best')


def _ar_per_asteroid(recs, obs, n_trials, base_seed, pos=None):
    """per-asteroid FALC results of one cadence, asteroid i seeded base_seed + 1000 * i.

    pos: {object_id: index in the whole bin}. With it an asteroid's seed does not
    depend on which fold or position it is scored in, so no two asteroids share
    noise. Used by tests to check score's seeding."""
    key = (lambda i: i) if pos is None else (lambda i: pos[recs[i].object_id])
    return falc.alias_rates_for_cadence(recs, np.asarray(obs, dtype=float), n_trials,
                                        NOISE_SIGMA, lambda i: base_seed + SEED_ASTEROID_STRIDE * key(i))


def _stable_hash(s) -> int:
    """32-bit hash of repr(s), the same in every process.

    The builtin hash() is salted per interpreter via PYTHONHASHSEED."""
    return int(hashlib.md5(repr(s).encode()).hexdigest()[:8], 16)


def cma_seed(n_obs, init, fold, rep):
    """deterministic CMA-ES seed in [0, 2**30) from (N, start name, fold, replicate)."""
    return _stable_hash((int(n_obs), str(init), str(fold), int(rep))) % (2 ** 30)


def design_runs(train, n_obs, inits, temperature, fold, rep, max_fevals=None, on_phase=None):
    """CMA-ES on the training alias mass from every start in `inits`, seeds from
    (N, start, fold, rep).

    temperature is T in mag^2. max_fevals overrides CMA_MAX_FEVALS for this call.
    Returns {start: dict(times, am, fevals, n_gen, stop, seed)}."""
    phase  = on_phase or (lambda text: None)
    fn     = make_alias_mass_loss_fn([r._model for r in train], [r.period for r in train],
                                     temperature=temperature)
    obj, bobj = cmaes.make_cma_objective(fn), cmaes.make_batch_objective(fn)
    seeds  = {name: cma_seed(n_obs, name, fold, rep) for name in inits}
    hist   = {name: [] for name in inits}
    # cma_run_many reads the module global, so override it for this call and restore
    # it afterwards (not thread-safe)
    saved  = cmaes.CMA_MAX_FEVALS
    if max_fevals is not None:
        cmaes.CMA_MAX_FEVALS = max_fevals
    phase('cma-es')
    try:
        res = cmaes.cma_run_many({name: (t0, seeds[name], hist[name]) for name, t0 in inits.items()},
                                 obj, n_obs, batch_objective=bobj,
                                 on_gen=lambda g, live, done: phase(f'cma-es gen {g}, {live} live'))
    finally:
        cmaes.CMA_MAX_FEVALS = saved
    return {name: {'times': np.asarray(bt, float), 'am': float(bl), 'fevals': int(fe),
                   'n_gen': len(hist[name]), 'stop': str(why), 'seed': seeds[name]}
            for name, (bt, bl, fe, why) in res.items()}


def select(train, runs, n_trials, seed=BASE_SEED):
    """training A_R of every run on common noise (asteroid i seeded seed + 1000 i).

    The winner has the lowest mean. Returns (winner name, score rows)."""
    rows, _ = score(train, {name: r['times'] for name, r in runs.items()}, n_trials, seed)
    ar = pd.DataFrame(rows).groupby('label').alias_rate.mean()
    return str(ar.idxmin()), rows


def _times_str(t):
    return ','.join(f'{x:.17g}' for x in t)  # full precision: scores can be recomputed exactly


def _run_cols(name, r, win):
    return {'run': name, 'winner': name == win, 'am_train': r['am'], 'fevals': r['fevals'],
            'n_gen': r['n_gen'], 'stop_reason': r['stop'], 'cma_seed': r['seed'],
            'obs_times': _times_str(r['times'])}


def _stamp(recs, folds_assignment, **run):
    """16-hex digest of the code of STAMP_MODULES (stages.code_text), the config values
    in cfg_keys, the run arguments, the fold assignment and the truth coefficients."""
    lib = Path(__file__).parent
    h   = hashlib.md5()
    for f in STAMP_MODULES:
        h.update(f.encode()); h.update(stages.code_text(lib / f))
    # effective values, since CADENCE_CONFIG_OVERRIDES changes them without changing config.py
    cfg_keys = ('N_TRIALS', 'NOISE_SIGMA', 'TOL_FRAC', 'BASE_SEED', 'CMA_SIGMA0', 'CMA_MAX_FEVALS',
                'CMA_MAX_FEVALS_TOTAL', 'CMA_N_RANDOM',
                'CMA_EARLY_STOP_WINDOW', 'CMA_EARLY_STOP_DELTA', 'CMA_EXTRA_BUDGET',
                'RANDOM_PHASE', 'N_PHI', 'N_FREQ_GRID', 'N_FREQ_FINE', 'FALC_N_PEAKS', 'LSQ_RCOND', 'FALC_N_HARMONICS', 'PROXY_PHASE_SHIFT', 'PROXY_PHASE_SEED',
                'T_BLOCK', 'MIN_GAP_HR',
                'p_min_hr', 'p_max_hr', 'CV_N_RANDOM')
    h.update(json.dumps({**{k: getattr(cfg, k) for k in cfg_keys}, **run,
                         'folds': folds_assignment,
                         'truth': [list(map(float, r._model['coeffs'])) for r in
                                   sorted(recs, key=lambda r: str(r.object_id))]},
                        sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def _fold_dir(d, stamp, verbose, name='07_crossfit'):
    out_dir = d / name
    sf = out_dir / 'stamp.json'
    if out_dir.exists() and (not sf.exists() or json.loads(sf.read_text())['stamp'] != stamp):
        old = out_dir.with_name(f"{name}_stale_{time.strftime('%Y%m%dT%H%M%S')}")
        out_dir.rename(old)
        if verbose:
            item(f'checkpoints from other code/config moved to {old.name}/', progress=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    sf.write_text(json.dumps({'stamp': stamp}))
    return out_dir


def baselines(n, n_random, seed=BASE_SEED):
    """{label: times in h}: uniform, log and n_random anchored min-gap random cadences."""
    cads = {'uniform': np.linspace(0.0, T_BLOCK, n), 'log': make_log(n)}
    rr   = np.random.default_rng(seed + SEED_BASELINE_RANDOM + n)   # same random set in every fold
    for i, t in enumerate(anchored_mingap_cadences(n, n_random, T_BLOCK, MIN_GAP_HR, rr)):
        cads[f'random{i:02d}'] = t
    return cads


def _save_best(path, best, labels, recs, n_trials, base):
    np.savez_compressed(path, best=best, labels=np.array(labels),
                        object_id=np.array([str(r.object_id) for r in recs]),
                        n_trials=n_trials, base_seed=base)


def run_cross_validation(period_bin='short', n_obs_values=None, seed=BASE_SEED, data_dir=None,
                 verbose=True, max_fevals=None, n_trials=None, n_random=None, n_reps=None):
    """cross-validated design of `period_bin`; writes and returns 07_crossfit_{bin}.parquet.

    Folds come from 07_folds.json (folds.py), stratified on P < P_SPLIT_HR (2 x p_min_hr,
    twice the period search floor) so the sub-band where the floor excludes the
    half-period alias and the sub-band where it does not are balanced across folds.
    The numeric file prefixes are the pipeline stages in stages.STAGES.

    For each (fold, N) the starting cadences are fixed: the 8 archetypes and
    CMA_N_RANDOM random draws of cadences.get_archetype_inits. Each of `n_reps`
    replicates runs CMA-ES (covariance matrix adaptation evolution strategy) on the
    alias mass of the training folds from those starts with its own seeds, and picks
    its winner by training A_R (Monte Carlo alias rate), every run scored on the same
    noise draws. Every run of every replicate is then scored on the held-out fold
    with the noise and phase draws the baselines and random cadences get, so all
    held-out comparisons share random numbers. The design's held-out A_R for an
    asteroid is the mean over replicate winners (heldout.design_matrix).

    Defaults read config: N_OBS_VALUES, N_TRIALS, CV_N_RANDOM random baseline
    cadences and CV_N_SEEDS replicates. Each (fold, N, replicate) and each
    (fold, N) baseline set is checkpointed under DATA_DIR/07_crossfit/ (.parquet rows,
    and .npz with the per-trial recovered fine-grid index of the held-out rows), so an
    interrupted run resumes. The directory holds a stamp of the code, config values
    and inputs (_stamp); a directory with another stamp is moved aside, not reused.
    The returned rows have split in (heldout, train, select) and rep = -1 for
    baselines."""
    import folds as fo
    d            = Path(data_dir or DATA_DIR)
    n_obs_values = tuple(n_obs_values or N_OBS_VALUES)
    n_trials     = n_trials or N_TRIALS
    n_random     = cfg.CV_N_RANDOM if n_random is None else n_random
    n_reps       = cfg.CV_N_SEEDS if n_reps is None else n_reps
    temperature  = 2.0 * NOISE_SIGMA ** 2     # T* = 2 sigma^2 (mag^2), the analytic temperature
    recs         = bin_records(period_bin, d)
    folds        = fo.load(recs, d)
    assignment   = {str(r.object_id): fi for fi, f in enumerate(folds) for r in f}
    stamp   = _stamp(recs, assignment, period_bin=period_bin, seed=seed, n_trials=n_trials,
                     max_fevals=max_fevals, n_random=n_random)
    out_dir = _fold_dir(d, stamp, verbose)
    pos     = {r.object_id: j for j, r in enumerate(recs)}
    units   = [(fi, n, r) for fi in range(len(folds)) for n in n_obs_values
               for r in ['base', *range(n_reps)]]
    ck      = lambda fi, n, r: out_dir / f'{period_bin}_fold{fi}_N{n}_{r if r == "base" else f"rep{r}"}'
    todo    = [u for u in units if not ck(*u).with_suffix('.parquet').exists()]
    if verbose:
        item(f'{len(recs)} {period_bin}-bin asteroids, {len(folds)} folds, {n_reps} replicates '
             f'per (fold, N)', progress=True)
        if len(todo) < len(units):
            item(f'{len(units) - len(todo)} of {len(units)} fold fits already on disk, reused',
                 progress=True)
    pb = bar(total=len(todo), desc='cross-validation', unit='fit', disable=not verbose)
    for fi, test in enumerate(folds):
        train = [r for j, f in enumerate(folds) if j != fi for r in f]
        assert not ({r.object_id for r in train} & {r.object_id for r in test})
        for n in n_obs_values:
            inits = None
            for rep in ['base', *range(n_reps)]:
                path = ck(fi, n, rep)
                if path.with_suffix('.parquet').exists():
                    continue
                clock = timer()
                phase = lambda text, fi=fi, n=n, rep=rep: postfix(pb, f'fold {fi} n={n} {rep}: {text}')
                rows  = []
                common = {'fold': fi, 'n_obs': n, 'n_trials': n_trials}
                if rep == 'base':
                    cads = baselines(n, n_random, seed)
                    phase('scoring')
                    for split, recs_, base, keep in (('heldout', test, heldout_base(n, seed), True),
                                                     ('train', train, train_base(n, seed), False)):
                        rr, best = score(recs_, cads, n_trials, base, pos, keep_best=keep)
                        rows += [{**common, 'rep': -1, 'split': split, 'role': x['label'],
                                  'obs_times': _times_str(cads[x['label']]), **x} for x in rr]
                        if keep:
                            _save_best(path.with_suffix('.npz'), best, list(cads), test,
                                       n_trials, base)
                else:
                    if inits is None:
                        inits = get_archetype_inits(n, np.random.default_rng(seed + SEED_FOLD_STRIDE * fi + n))
                    runs = design_runs(train, n, inits, temperature, fi, rep, max_fevals, phase)
                    phase('selection')
                    win, sel = select(train, runs, n_trials, seed)
                    rows += [{**common, 'rep': rep, 'split': 'select', 'role': 'run',
                              **_run_cols(x['label'], runs[x['label']], win), **x} for x in sel]
                    phase('scoring')
                    rr, best = score(test, {k: v['times'] for k, v in runs.items()}, n_trials,
                                     heldout_base(n, seed), pos, keep_best=True)
                    rows += [{**common, 'rep': rep, 'split': 'heldout', 'role': 'run',
                              **_run_cols(x['label'], runs[x['label']], win), **x} for x in rr]
                    _save_best(path.with_suffix('.npz'), best, list(runs), test, n_trials,
                               heldout_base(n, seed))
                    rr, _ = score(train, {'winner': runs[win]['times']}, n_trials,
                                  train_base(n, seed), pos)
                    rows += [{**common, 'rep': rep, 'split': 'train', 'role': 'run',
                              **_run_cols(win, runs[win], win), **x} for x in rr]
                df = pd.DataFrame(rows).drop(columns='label')
                df.to_parquet(path.with_suffix('.parquet'), index=False)
                pb.update(1)
                if verbose and rep != 'base':
                    item(f"fold {fi} n={n} rep {rep}: winner from '{win}', "
                         f"{sum(r['fevals'] for r in runs.values()):,} fevals ({clock})",
                         progress=True)
    pb.close()
    df = pd.concat([pd.read_parquet(ck(*u).with_suffix('.parquet')) for u in units],
                   ignore_index=True)
    df['object_id'] = df.object_id.astype(str)
    df.to_parquet(d / f'07_crossfit_{period_bin}.parquet', index=False)
    return df


# designs trained on a whole bin

def design_bin(period_bin, n_obs_values=None, n_reps=None, seed=BASE_SEED, data_dir=None,
               verbose=True, max_fevals=None, n_trials=None):
    """the cross-validation training on every asteroid of the bin, with `n_reps` replicates.

    The final cadence per N is the replicate winner with the lowest training A_R
    (not the replicate mean the cross-validation reports). Its scores are in-sample.
    Each (N, replicate) is kept under DATA_DIR/10_design_{bin}/, so an interrupted
    run resumes. Returns (runs, final): every run's selection row, and one row per N
    with the final cadence and the training A_R of it and of uniform."""
    d            = Path(data_dir or DATA_DIR)
    n_obs_values = tuple(n_obs_values or N_OBS_VALUES)
    n_trials     = n_trials or N_TRIALS
    n_reps       = cfg.CV_N_SEEDS if n_reps is None else n_reps
    recs         = bin_records(period_bin, d)
    temperature  = 2.0 * NOISE_SIGMA ** 2     # T* = 2 sigma^2 (mag^2)
    out_dir      = _fold_dir(d, _stamp(recs, {}, period_bin=period_bin, seed=seed, n_trials=n_trials,
                                       max_fevals=max_fevals, design='whole bin'),
                             verbose, f'10_design_{period_bin}')
    rows, final  = [], []
    pb = bar(total=len(n_obs_values) * n_reps, desc=f'{period_bin} design', unit='fit',
             disable=not verbose)
    for n in n_obs_values:
        inits = get_archetype_inits(n, np.random.default_rng(seed + SEED_FOLD_STRIDE * SEED_DESIGN_STARTS + n))
        best  = None
        for rep in range(n_reps):
            path = out_dir / f'N{n}_rep{rep}.parquet'
            if not path.exists():
                phase = lambda text, n=n, rep=rep: postfix(pb, f'n={n} rep {rep}: {text}')
                runs  = design_runs(recs, n, inits, temperature, 'all', rep, max_fevals, phase)
                win, sel = select(recs, runs, n_trials, seed)
                pd.DataFrame([{'period_bin': period_bin, 'n_obs': n, 'rep': rep, 'n_trials': n_trials,
                               **_run_cols(x['label'], runs[x['label']], win),
                               **{k: v for k, v in x.items() if k != 'label'}} for x in sel]).to_parquet(
                    path, index=False)
            sel = pd.read_parquet(path)
            rows.append(sel)
            w = sel[sel.winner]
            ar = float(w.alias_rate.mean())
            if best is None or ar < best[0]:
                best = (ar, rep, str(w.run.iloc[0]), str(w.obs_times.iloc[0]))
            pb.update(1)
        ar, rep, win, times = best
        uni, _ = score(recs, {'uniform': np.linspace(0.0, T_BLOCK, n)}, n_trials, seed)
        final.append({'period_bin': period_bin, 'n_obs': n, 'rep': rep, 'init': win,
                      'mean_ar_train': ar, 'uniform_ar_train': float(np.mean([x['alias_rate'] for x in uni])),
                      'n_ast': len(recs), 'obs_times': times})
    pb.close()
    return pd.concat(rows, ignore_index=True), pd.DataFrame(final)
