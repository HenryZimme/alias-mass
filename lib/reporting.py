"""Reported quantities: one function per group of registry keys, computed on CPU from checkpoints.

Each function, registered with @quantity, reads the checkpoints in its `needs`, writes
every number through results.report with those checkpoints as sources, and never
imports the GPU stack (GPU_MODULES), so any reported number can be recomputed without
rerunning a stage. Two exceptions: excluded_alias also reads exclusions.csv and
corpus_readout reads lcdb_family.csv; each records the file's md5 in `how` only. No
stage lists this module, so editing it makes nothing stale.

Keys are dot-separated: the analysis first, then band or scope and n<N> where they
apply; bands are all, lo (P < P_SPLIT_HR) and hi (P >= P_SPLIT_HR).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

import results
import stages
from config import cfg, N_OBS_VALUES, NOISE_SIGMA, T_BLOCK
from corpus import P_SPLIT_HR

# registered quantity functions by name, in definition order
FUNCS: dict = {}

# modules a quantity function must not import (checked by tests/test_results.py)
GPU_MODULES = ('cupy', 'cupyx', 'jax', 'jaxlib', 'cma', 'cuda_preload', 'cmaes', 'calibration',
               'cross_validation', 'benchmark', 'prior_size', 'signal_limit', 'cloud', 'dropout')

BAND = {'all': 'all', 'lo': f'P<{P_SPLIT_HR}', 'hi': f'P>={P_SPLIT_HR}'}
NS   = tuple(N_OBS_VALUES)
CV   = '07_crossfit_short.parquet'
CVS  = '07_crossfit_summary_short.csv'


def quantity(needs, keys):
    """decorator: register a function in FUNCS with the checkpoints it reads and the keys it reports.

    Each checkpoint in `needs` also lists `keys` in stages.KEYS, so stages.missing_keys can
    tell which reporting functions to rerun."""
    def wrap(f):
        f.needs, f.keys = tuple(needs), tuple(keys)
        FUNCS[f.__name__] = f
        for n in f.needs:
            stages.KEYS[n] = tuple(dict.fromkeys(stages.KEYS.get(n, ()) + f.keys))
        return f
    return wrap


def _data_dir(data_dir):
    return results._data_dir(data_dir)


def run(names=None, data_dir=None):
    """run the named quantity functions (default: all whose inputs are current) and return their keys.

    RuntimeError if a function does not report every key it declares."""
    d = _data_dir(data_dir)
    todo = [FUNCS[n] for n in names] if names else list(FUNCS.values())
    done = []
    for f in todo:
        if names is None:
            try:
                stages.require(list(f.needs), d)
            except RuntimeError:
                continue
        f(d)
        have = results.latest(d)
        lost = [k for k in f.keys if k not in have]
        if lost:
            raise RuntimeError(f'{f.__name__} did not report {lost}')
        done += f.keys
    return done


def _csv(path):
    # object ids are asteroid numbers or designations; read as text so they join with the parquet checkpoints
    return pd.read_csv(path, dtype={'object_id': str})


def _put(d, needs, key, value, lo=None, hi=None, **kw):
    return results.report(key, value, lo, hi, sources=needs, data_dir=d, **kw)


def _boot_ci(x, stat, n_boot, seed):
    """percentile 95% interval of stat over rows of x resampled with replacement."""
    rng = np.random.default_rng(seed)
    n = len(x)
    v = np.array([stat(x[rng.integers(0, n, n)]) for _ in range(n_boot)])
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def _boot_spearman_ci(x, n_boot, seed, chunk=250):
    """_boot_ci of the Spearman rho of the two columns of x, with the same resamples.

    Ranks every resample at once (average ranks for ties, as spearmanr) and takes the
    Pearson correlation of the ranks, `chunk` resamples at a time."""
    rng = np.random.default_rng(seed)
    n   = len(x)
    idx = np.stack([rng.integers(0, n, n) for _ in range(n_boot)])
    v   = []
    for b in range(0, n_boot, chunk):
        r = rankdata(x[idx[b:b + chunk]], axis=1)          # (chunk, n, 2)
        r = r - r.mean(axis=1, keepdims=True)
        v.append((r[..., 0] * r[..., 1]).sum(1) / np.sqrt((r[..., 0] ** 2).sum(1) * (r[..., 1] ** 2).sum(1)))
    v = np.concatenate(v)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


# corpus and folds

FUNNEL_STAGES = ('0_raw_sessions', '1_after_merge', '2_after_coarse_sel', '3_after_prog_gates', '4_final')


@quantity(needs=['00_pipeline_funnel.csv'], keys=[f'funnel.{s}' for s in FUNNEL_STAGES])
def funnel(d):
    """corpus size after each selection step, and each rejection reason."""
    need = ['00_pipeline_funnel.csv']
    f = _csv(d / need[0])
    for r in f.itertuples(index=False):
        s = r.stage.strip()
        key = f'funnel.{s}' if s in FUNNEL_STAGES else f'funnel.{s}.{r.detail}'
        _put(d, need, key, int(r.n), how=str(r.detail))


@quantity(needs=['02_filtered_meta.parquet', '02_fourier_models.parquet'],
          keys=['corpus.n_asteroids', 'corpus.n_models', 'corpus.short_lo',
                'corpus.short_a2_largest', 'corpus.short_near_earth',
                'corpus.a21_median', 'corpus.a21_p25', 'corpus.a21_p75']
          + [f'corpus.bin.{b}' for b, *_ in cfg.PERIOD_BINS])
def corpus_readout(d):
    """corpus size per period bin and sub-band, and the A2/A1 quantiles of the truth models.

    Also counts the short-bin asteroids whose largest harmonic amplitude is A2, and the
    near-Earth ones (LCDB family code 9101 in lcdb_family.csv)."""
    need = ['02_filtered_meta.parquet', '02_fourier_models.parquet']
    meta = pd.read_parquet(d / need[0]); coef = pd.read_parquet(d / need[1])
    p, a21 = meta.period_hr, coef.A2_over_A1.dropna()
    _put(d, need, 'corpus.n_asteroids', len(meta), how='analysis pool')
    _put(d, need, 'corpus.n_models', len(coef), how='four-harmonic truth models')
    for b, lo, hi in cfg.PERIOD_BINS:
        _put(d, need, f'corpus.bin.{b}', int(((p >= lo) & (p < hi)).sum()), how=f'{lo:g} <= P < {hi:g} h')
    _put(d, need, 'corpus.short_lo', int(((p >= cfg.p_min_hr) & (p < 2 * cfg.p_min_hr)).sum()),
         how=f'P_min <= P < P_split = 2P_min = {2 * cfg.p_min_hr:g} h')
    for q, v in (('median', 0.5), ('p25', 0.25), ('p75', 0.75)):
        _put(d, need, f'corpus.a21_{q}', float(a21.quantile(v)), n=len(a21), how='A2/A1 of the truth models')
    short = meta.object_id[(p >= cfg.p_min_hr) & (p < cfg.PERIOD_BINS[0][2])].astype(str)
    amp   = coef.set_index(coef.object_id.astype(str)).loc[short, ['A1', 'A2', 'A3', 'A4']]
    _put(d, need, 'corpus.short_a2_largest', int((amp.idxmax(axis=1) == 'A2').sum()), n=len(short),
         how='truth models whose largest harmonic amplitude is A2')
    root = Path(__file__).resolve().parents[1]
    fam  = pd.read_csv(root / 'lcdb_family.csv', dtype=str).set_index('object_id').family
    md5  = hashlib.md5((root / 'lcdb_family.csv').read_bytes()).hexdigest()[:12]
    _put(d, need, 'corpus.short_near_earth', int((short.map(fam) == '9101').sum()), n=len(short),
         how=f'LCDB family 9101, near-Earth, q < 1.3 au (lcdb_family.csv md5 {md5})')


@quantity(needs=['07_folds.json', '07_fold_balance.csv'],
          keys=['folds.attempts', 'folds.F', 'folds.p', 'folds.balance_min_p_holm'])
def fold_acceptance(d):
    """fold rerandomisation: attempts, accepted DISCO (k-sample energy test) F and p, fold balance."""
    need = ['07_folds.json', '07_fold_balance.csv']
    j = json.loads((d / need[0]).read_text())
    a = j['attempts'][-1]
    how = (f"DISCO over {j['k']} folds of z-scored {', '.join(j['features'])}; labels permuted "
           f"within the {j['split_hr']:g} h strata, {j['n_perm']} permutations; accepted at the first "
           f"p > {j['alpha']} (rerandomisation)")
    _put(d, need, 'folds.attempts', len(j['attempts']), how=how)
    _put(d, need, 'folds.F', a['F'], how=how)
    _put(d, need, 'folds.p', a['p'], how=how)
    b = _csv(d / need[1])
    _put(d, need, 'folds.balance_min_p_holm', float(b.ks_p_holm.min()),
         how='two-sample KS per feature, each fold against the rest, Holm over all pairs')


# proxy calibration

SCOPES = ('short', 'short_lo', 'short_hi')

# window-function criteria scored against A_R, and how each is worded in `how`
WINDOW_Q = {
    'rho_w':  'highest sidelobe of the spectral window |W(f)|^2 on the trial-frequency grid from '
              f'{24.0 / T_BLOCK:g} c/d',
    'rho_w2': 'highest sidelobe of |W(f)|^2 on the trial-frequency grid continued to twice its maximum, from '
              f'{24.0 / T_BLOCK:g} c/d',
    'rho_wp': 'mean of |W(f - f0)|^2 over the trial frequencies outside the period tolerance, over the short-bin '
              'asteroids at their true f0'}


def _highest_sidelobe(cads, harmonic=1):
    """largest |W(f)|^2 of each cadence (h) on the trial-frequency grid from f = 1 / T_BLOCK, past the central peak.

    This is 1 minus the spectral-window purity of Lund et al. (2016). harmonic=2 continues
    the grid, at its own spacing, to twice its maximum."""
    from falc import freq_grid
    from paper_figures import _window
    f = freq_grid()
    f = np.arange(f[0], harmonic * f[-1] + 1e-9, f[1] - f[0])
    f = f[f >= 24.0 / T_BLOCK]
    return np.array([_window(t, f).max() for t in cads])


def _window_at_aliases(cads, periods):
    """mean of |W(f - f0)|^2 over the trial frequencies f that count as aliases, as a (cadence, asteroid) array.

    f0 is the true frequency, and f is an alias when its period is TOL_FRAC or more from
    the true one. This treats the light curve as a single sinusoid."""
    from falc import freq_grid
    f, p  = freq_grid(), np.asarray(periods, float)
    wrong = np.abs(24.0 / f[:, None] - p) / p >= cfg.TOL_FRAC
    out   = []
    for t in np.asarray(cads, float):
        w = np.exp(2j * np.pi * f[:, None] * t / 24.0) @ np.exp(-2j * np.pi * t[:, None] / p) / len(t)
        out.append((np.abs(w) ** 2 * wrong).sum(0) / wrong.sum(0))
    return np.array(out)


@quantity(needs=[f'03_calib_summary_{s}.csv' for s in SCOPES] + [f'03_calib_scatter_{s}.parquet' for s in SCOPES]
          + ['03_shared_cadences.parquet', '02_filtered_meta.parquet'],
          keys=[f'calib.{s}.n{n}.{q}' for s in SCOPES for n in NS
                for q in ('rho_am_tstar', 'rho_h_tstar', 'rho_w', 'tau_star')]
          + [f'calib.short.n{n}.{q}' for n in NS for q in ('rho_w2', 'rho_wp')])
def calibration(d):
    """Spearman rho of alias mass, entropy and the window criteria against A_R (Monte Carlo alias rate).

    Reported per scope and N. Alias mass and entropy are evaluated at T*, the analytic
    temperature 2 sigma^2; A_R is that of the shared reference set (03_shared_ar.parquet).
    WINDOW_Q lists the window criteria: rho_w is reported in every scope, the other two in
    the short bin only."""
    cad_f, meta_f = '03_shared_cadences.parquet', '02_filtered_meta.parquet'
    p = pd.read_parquet(d / meta_f).period_hr
    p = p[(p >= cfg.p_min_hr) & (p < cfg.PERIOD_BINS[0][2])].to_numpy()
    window = {}
    for n, g in pd.read_parquet(d / cad_f).groupby('n_obs'):
        t = [np.array(x.split(','), float) for x in g.obs_times]
        window[n] = pd.DataFrame({'rho_w': _highest_sidelobe(t), 'rho_w2': _highest_sidelobe(t, harmonic=2),
                                  'rho_wp': _window_at_aliases(t, p).mean(1)}, index=g.cadence)
    for s in SCOPES:
        need = [f'03_calib_summary_{s}.csv', f'03_calib_scatter_{s}.parquet']
        sm = _csv(d / need[0])
        sc = pd.read_parquet(d / need[1])
        sc = sc[sc.kind == 'random']
        for r in sm.itertuples(index=False):
            g = sc[sc.n_obs == r.n_obs][['AM', 'ar']].to_numpy()
            lo, hi = _boot_spearman_ci(g, 2000, 11)
            _put(d, need, f'calib.{s}.n{r.n_obs}.rho_am_tstar', float(r.rho_am_tstar), lo, hi,
                 n=int(r.n_cadences), how=f'Spearman over the shared random cadences at T*, A_R from '
                 f'{int(r.n_trials)} trials per asteroid; cadence bootstrap, 2000 draws, 95% percentile', seed=11)
            g = sc[sc.n_obs == r.n_obs][['H', 'ar']].to_numpy()
            lo, hi = _boot_spearman_ci(g, 2000, 12)
            _put(d, need, f'calib.{s}.n{r.n_obs}.rho_h_tstar', float(r.rho_h_tstar), lo, hi,
                 n=int(r.n_cadences), how=f'Spearman, entropy, over the shared random cadences at T*, A_R '
                 f'from {int(r.n_trials)} trials per asteroid; cadence bootstrap, 2000 draws, 95% percentile',
                 seed=12)
            g = sc[sc.n_obs == r.n_obs]
            w = window[r.n_obs].loc[g.label.str[5:].astype(int)]          # label rand_<cadence>
            for q in WINDOW_Q if s == 'short' else ('rho_w',):
                v = np.column_stack([w[q], g.ar])
                lo, hi = _boot_spearman_ci(v, 2000, 13)
                src = need + [cad_f] + ([meta_f] if q == 'rho_wp' else [])
                _put(d, src, f'calib.{s}.n{r.n_obs}.{q}', float(spearmanr(v)[0]), lo, hi, n=len(v),
                     how=f'Spearman, {WINDOW_Q[q]}, over the shared random cadences, A_R from '
                     f'{int(r.n_trials)} trials per asteroid; cadence bootstrap, 2000 draws, 95% percentile', seed=13)
            # N - 5: the two-harmonic recovery fit has 5 parameters (calibration.tau_star)
            _put(d, need, f'calib.{s}.n{r.n_obs}.tau_star', float(r.tau_star), n=int(r.n_ast),
                 how='tau* = 2 / (N - 5)')


# cross-validation

CV_Q = ('AR_uniform', 'AR_log', 'AR_design', 'uniform_minus_design', 'log_minus_design',
        'uniform_minus_design_tl', 'log_minus_design_tl', 'uniform_minus_design_rep_sd',
        'log_minus_design_rep_sd', 'uniform_minus_design_rep_range', 'log_minus_design_rep_range',
        'design_beats_random_frac', 'design_beats_random_frac_rep_range', 'best_random_minus_design')


@quantity(needs=[CVS], keys=[f'cv.{b}.n{n}.{q}' for b in BAND for n in NS for q in CV_Q])
def cv_headline(d):
    """held-out A_R of uniform, log and the design, their differences and intervals, per band and N."""
    need = [CVS]
    s = _csv(d / CVS)
    for b, band in BAND.items():
        for r in s[s.band == band].itertuples(index=False):
            k = f'cv.{b}.n{r.n_obs}.'
            nb = cfg.N_BOOT
            for c in ('AR_uniform', 'AR_log'):
                _put(d, need, k + c, getattr(r, c), n=int(r.n_ast), how='held-out mean')
            _put(d, need, k + 'AR_design', r.AR_design, n=int(r.n_ast),
                 how=f'held-out mean over asteroids of the mean over {r.n_reps} replicate winners')
            for ref in ('uniform', 'log'):
                _put(d, need, k + f'{ref}_minus_design', getattr(r, f'{ref}_minus_design'),
                     getattr(r, f'{ref}_minus_design_lo'), getattr(r, f'{ref}_minus_design_hi'),
                     n=int(r.n_ast), how=f'paired asteroid bootstrap, {nb} draws, 95% percentile',
                     seed=0)
                _put(d, need, k + f'{ref}_minus_design_tl', getattr(r, f'{ref}_minus_design'),
                     getattr(r, f'{ref}_minus_design_lo2'), getattr(r, f'{ref}_minus_design_hi2'),
                     n=int(r.n_ast), how=f'two-level bootstrap: asteroids, and replicates within '
                     f'folds, {nb} draws, 95% percentile', seed=0)
                _put(d, need, k + f'{ref}_minus_design_rep_sd', getattr(r, f'{ref}_minus_design_rep_sd'),
                     n=int(r.n_reps), how='SD over replicates of the pooled difference')
                _put(d, need, k + f'{ref}_minus_design_rep_range', getattr(r, f'{ref}_minus_design_rep_min'),
                     getattr(r, f'{ref}_minus_design_rep_min'), getattr(r, f'{ref}_minus_design_rep_max'),
                     n=int(r.n_reps), how='min and max over replicates of the pooled difference')
            _put(d, need, k + 'design_beats_random_frac', r.design_beats_random_frac,
                 n=int(cfg.CV_N_RANDOM), how='share of the random cadences with a higher '
                 'held-out mean than the seed-averaged design')
            _put(d, need, k + 'design_beats_random_frac_rep_range', r.design_beats_random_frac_rep_min,
                 r.design_beats_random_frac_rep_min, r.design_beats_random_frac_rep_max,
                 n=int(r.n_reps), how='min and max over replicates')
            _put(d, need, k + 'best_random_minus_design', r.best_random_minus_design,
                 r.best_random_minus_design_lo, r.best_random_minus_design_hi, n=int(r.n_ast),
                 how=f'best random cadence chosen on the same held-out asteroids (favours it); '
                 f'paired asteroid bootstrap, {nb} draws, 95% percentile', seed=0)


def _cv(d):
    df = pd.read_parquet(d / CV)
    df['winner'] = df.winner.fillna(False).astype(bool)
    return df


@quantity(needs=[CV], keys=[f'cv.{q}.n{n}.{r}' for q in ('gap', 'half_correct') for n in NS
                            for r in ('design', 'uniform', 'log')]
          + [f'cv.clusters3.n{n}' for n in NS])
def cv_structure(d):
    """held-out minus training A_R per fold, held-out recovery at P or P/2, and winners that form three clusters."""
    need = [CV]
    df = _cv(d)
    for n in NS:
        g = df[df.n_obs == n]
        for role in ('design', 'uniform', 'log'):
            if role == 'design':
                x = g[(g.role == 'run') & g.winner & g.split.isin(['heldout', 'train'])]
            else:
                x = g[(g.role == role) & g.split.isin(['heldout', 'train'])]
            per = x.groupby(['fold', 'split']).alias_rate.mean().unstack('split')
            gap = per.heldout - per.train
            _put(d, need, f'cv.gap.n{n}.{role}', float(gap.mean()), float(gap.min()), float(gap.max()),
                 n=len(gap), how='held-out minus training mean A_R per fold (training rows on their '
                 'own noise); mean, and min and max over folds')
            h  = x[x.split == 'heldout']
            ok = ((h.correct + h.halfperiod) / h.n_trials).groupby(h.object_id).mean()
            _put(d, need, f'cv.half_correct.n{n}.{role}', float(ok.mean()), n=len(ok),
                 how='held-out share of trials recovered at P or P/2, each within the tolerance')
        w = g[(g.split == 'heldout') & (g.role == 'run') & g.winner].drop_duplicates(['fold', 'rep'])
        k = [1 + int(np.sum(np.diff([float(t) for t in s.split(',')]) > 1.0)) for s in w.obs_times]
        _put(d, need, f'cv.clusters3.n{n}', int(np.sum(np.array(k) == 3)), n=len(k),
             how='replicate winners with three clusters, a cluster ending at a gap > 1 h; '
             f'distribution {dict(sorted(pd.Series(k).value_counts().items()))}')


# CMA-ES starts: archetypes against random starts

RAND_PREFIX = 'rand'   # cadences.get_archetype_inits names its random starts rand00, rand01, ...
STARTS_SCOPES = tuple(f'n{n}' for n in NS) + ('pooled',)
STARTS_DIFF = ('heldout_best_diff', 'heldout_best4_diff', 'train_best_diff', 'train_best4_diff')


def _start_weights(sel, is_arch, k_arch):
    """weights over runs of one replicate that give the archetype pick and the random pick.

    sel is the (n_run,) training A_R, is_arch marks archetype starts. Returns (w_arch,
    w_rand), each (n_run,) and summing to 1: w_rand selects the random start with the
    lowest training A_R; w_arch does the same among the archetypes if k_arch is None,
    else averages that pick over every k_arch-subset of the archetypes."""
    from itertools import combinations
    arch, rand = np.flatnonzero(is_arch), np.flatnonzero(~is_arch)
    w_rand = np.zeros(len(sel)); w_rand[rand[np.argmin(sel[rand])]] = 1.0
    w_arch = np.zeros(len(sel))
    subsets = [arch] if k_arch is None else [np.array(c) for c in combinations(arch, k_arch)]
    for s in subsets:
        w_arch[s[np.argmin(sel[s])]] += 1.0 / len(subsets)
    return w_arch, w_rand


def start_diffs(df):
    """archetype-start pick minus random-start pick, per asteroid and replicate.

    Within each (fold, N, replicate) each group's pick is its run with the lowest
    training A_R (Monte Carlo alias rate, split select), as the replicate winner is
    chosen. best: the pick among all archetype starts; best4: the pick averaged over
    every subset of as many archetypes as there are random starts, so both groups
    choose among equally many runs. Returns {(split, kind): {n: DataFrame}} for split
    in (heldout, train) and kind in (best, best4); each frame is indexed by
    (fold, object_id), has one column per rep and holds the A_R difference, scored on
    the held-out fold (heldout) or on the training asteroids with the selection noise
    (train)."""
    r = df[(df.role == 'run') & df.split.isin(['select', 'heldout'])]
    rows = {(s, k): [] for s in ('heldout', 'train') for k in ('best', 'best4')}
    for (n, fold, rep), g in r.groupby(['n_obs', 'fold', 'rep']):
        sel = g[g.split == 'select'].pivot_table(index='run', columns='object_id', values='alias_rate')
        hel = g[g.split == 'heldout'].pivot_table(index='run', columns='object_id', values='alias_rate')
        hel = hel.loc[sel.index]
        is_arch = ~sel.index.str.startswith(RAND_PREFIX)
        a = sel.to_numpy().mean(1)
        for kind, k_arch in (('best', None), ('best4', int((~is_arch).sum()))):
            wa, wr = _start_weights(a, is_arch, k_arch)
            for split, m in (('heldout', hel), ('train', sel)):
                rows[(split, kind)].append(pd.DataFrame({'n_obs': n, 'fold': fold, 'rep': rep,
                                                         'object_id': m.columns,
                                                         'd': (wa - wr) @ m.to_numpy()}))
    return {key: {n: g.pivot_table(index=['fold', 'object_id'], columns='rep', values='d')
                  for n, g in pd.concat(v).groupby('n_obs')} for key, v in rows.items()}


@quantity(needs=[CV], keys=[f'starts.{s}.{q}' for s in STARTS_SCOPES
                            for q in ('arch_win_frac', 'arch_win_p') + STARTS_DIFF]
          + ['starts.pooled.top_archetype', 'starts.pooled.top_archetype_wins'])
def cma_starts(d):
    """archetype against random CMA-ES starts: share of replicate winners, A_R differences, per N and pooled.

    CMA-ES (covariance matrix adaptation evolution strategy) starts every replicate from
    the archetypes and CMA_N_RANDOM random cadences (cadences.get_archetype_inits)."""
    from scipy.stats import binomtest
    import heldout as ho
    need = [CV]
    df = _cv(d)
    runs = df[(df.role == 'run') & (df.split == 'select')].groupby(['n_obs', 'fold', 'rep']).run.unique()
    n_start = int(runs.map(len).iloc[0])
    n_rand = int(runs.map(lambda x: sum(str(r).startswith(RAND_PREFIX) for r in x)).iloc[0])
    p0 = (n_start - n_rand) / n_start
    win = df[(df.split == 'select') & (df.role == 'run') & df.winner].drop_duplicates(['n_obs', 'fold', 'rep'])
    win = win.assign(arch=~win.run.str.startswith(RAND_PREFIX))
    diffs = start_diffs(df)
    rng = np.random.default_rng(6)
    nb = cfg.N_BOOT
    for s in STARTS_SCOPES:
        w = win if s == 'pooled' else win[win.n_obs == int(s[1:])]
        k, m = int(w.arch.sum()), len(w)
        _put(d, need, f'starts.{s}.arch_win_frac', k / m, n=m,
             how=f'share of replicate winners started from an archetype; {n_start - n_rand} of '
             f'{n_start} starts are archetypes, expected {p0:.4g} if the start did not matter')
        _put(d, need, f'starts.{s}.arch_win_p', float(binomtest(k, m, p0).pvalue), n=m,
             how=f'two-sided exact binomial test of the share against {p0:.4g}, replicates as '
             'independent draws')
        for split, kind in (('heldout', 'best'), ('heldout', 'best4'), ('train', 'best'), ('train', 'best4')):
            per_n = diffs[(split, kind)]
            if s == 'pooled':
                # replicate j at every N forms one column, so replicates resample jointly over N
                rows = per_n[NS[0]].index
                W = sum(per_n[n].reindex(rows).to_numpy() for n in NS) / len(NS)
            else:
                rows = per_n[int(s[1:])].index
                W = per_n[int(s[1:])].to_numpy()
            fold = rows.get_level_values('fold').to_numpy()
            means, _ = ho.two_level_draws(W, fold, nb, rng)
            unit = 'held-out asteroids' if split == 'heldout' else '(fold, training asteroid) rows'
            pick = ('lowest training A_R among all archetype starts' if kind == 'best' else
                    f'lowest training A_R among {n_rand} archetype starts, averaged over every '
                    f'subset of {n_rand}')
            note = ('' if split == 'heldout' else
                    '; scored on the selection noise, so each pick is optimistic, the more so the '
                    'more runs it chose from')
            _put(d, need, f'starts.{s}.{split}_{kind}_diff', float(W.mean()),
                 float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), n=len(W),
                 seed=6, how=f'{split} A_R of the archetype pick ({pick}) minus that of the random '
                 f'pick (lowest training A_R among {n_rand} random starts), per (fold, N, replicate); '
                 f'mean over {unit} of the replicate mean{" and over N" if s == "pooled" else ""}'
                 f'{note}; two-level bootstrap: {unit}, and replicates within folds, {nb} draws, '
                 '95% percentile')
    c = win[win.arch].run.value_counts()
    _put(d, need, 'starts.pooled.top_archetype', str(c.index[0]), n=len(win),
         how=f'archetype start of the most replicate winners; counts {dict(c)}')
    _put(d, need, 'starts.pooled.top_archetype_wins', int(c.iloc[0]), n=len(win),
         how=f'replicate winners from that archetype; {len(win) / n_start:.4g} expected per start '
         'if the start did not matter')


# random-cadence population (Pareto figure)

@quantity(needs=['05_cloud.parquet', CV], keys=[f'cloud.n{n}.{q}' for n in cfg.CLOUD_N_OBS
                                                for q in ('n_dominating', 'design_ar_lo', 'design_ar_hi',
                                                          'front_size')])
def cloud_front(d):
    """random cadences that dominate the held-out design in both sub-bands, and the Pareto front size."""
    import heldout as ho
    need = ['05_cloud.parquet', CV]
    per = pd.read_parquet(d / need[0])
    tab = ho.heldout_table(_cv(d))
    period = tab.drop_duplicates('object_id').set_index('object_id').period_hr
    br = ho.band_rates(per, period).set_index(['n_obs', 'cadence'])
    for n in cfg.CLOUD_N_OBS:
        b = br.loc[n]
        t = tab[tab.n_obs == n]
        x0 = float(t[t.period_hr < P_SPLIT_HR].design.mean()); y0 = float(t[t.period_hr >= P_SPLIT_HR].design.mean())
        lo, hi = b.ar_lo.to_numpy(), b.ar_hi.to_numpy()
        dom = ho.dominating(lo, hi, x0, y0)
        _put(d, need, f'cloud.n{n}.n_dominating', int(dom.sum()), n=len(b),
             how=f'random cadences at least as good below and above P_split = {P_SPLIT_HR:g} h and better in one, held out')
        _put(d, need, f'cloud.n{n}.design_ar_lo', x0, n=int((t.period_hr < P_SPLIT_HR).sum()),
             how=f'seed-averaged held-out design, mean over P < P_split = {P_SPLIT_HR:g} h')
        _put(d, need, f'cloud.n{n}.design_ar_hi', y0, n=int((t.period_hr >= P_SPLIT_HR).sum()),
             how=f'seed-averaged held-out design, mean over P >= P_split = {P_SPLIT_HR:g} h')
        m = len(ho.pareto_front(lo, hi))
        _put(d, need, f'cloud.n{n}.front_size', m, n=len(b), how='non-dominated random cadences')


# ranking cost (proxy benchmark) and population-prior size

B6 = '06_proxy_vs_mc_scores_N12_short.parquet'


@quantity(needs=['06_proxy_vs_mc_parity_N12_short.csv', '06_proxy_vs_mc_curves_N12_short.csv', B6],
          keys=['bench.parity_ratio', 'bench.parity_censored_frac', 'bench.rho_am', 'bench.rho_ref'] +
          [f'bench.recall_top{k}' for k in cfg.BENCH_N_TOP] + [f'bench.regret_top{k}' for k in cfg.BENCH_N_TOP])
def bench(d):
    """proxy benchmark at N_phi = N_PHI: Monte Carlo trials at parity, rho, recall, regret.

    References A and B are independent Monte Carlo A_R estimates: A (the shared reference
    set) picks, B scores."""
    need = ['06_proxy_vs_mc_parity_N12_short.csv', '06_proxy_vs_mc_curves_N12_short.csv', B6]
    par = _csv(d / need[0]); cv = _csv(d / need[1]); sc = pd.read_parquet(d / need[2])
    m = int(cfg.N_PHI)
    if not (par.phases == m).any():
        raise RuntimeError(f'the proxy benchmark has no row at N_phi = N_PHI = {m}; add it to BENCH_AM_PHASES')
    p = par[(par.what == 'phases') & (par.phases == m)].iloc[0]
    _put(d, need, 'bench.parity_ratio', float(p.ratio), float(p.ratio_lo), float(p.ratio_hi),
         how=f'Monte Carlo trials matching alias mass at N_phi = {m}, over N_phi; cadence bootstrap, '
         f'{cfg.BENCH_N_BOOT} draws, 95% percentile; inf where no Monte Carlo budget matched')
    _put(d, need, 'bench.parity_censored_frac', float(p.censored_frac),
         how='share of bootstrap draws in which no Monte Carlo budget matched alias mass')
    c = cv[(cv.method == 'alias_mass') & (cv.budget == m)].iloc[0]
    _put(d, need, 'bench.rho_am', float(c.rho), float(c.rho_lo), float(c.rho_hi), n=int(cfg.BENCH_N_CAD),
         how=f'Spearman of alias mass at N_phi = {m} against reference B over the first '
         f'{int(cfg.BENCH_N_CAD)} shared cadences at N = 12; cadence bootstrap, 95%')
    a = sc[sc.method == 'ref_a'].sort_values('cadence').score.to_numpy()
    b = sc[sc.method == 'ref_b'].sort_values('cadence').score.to_numpy()
    _put(d, need, 'bench.rho_ref', float(spearmanr(a, b).statistic), n=len(a),
         how='Spearman between reference A (the shared set) and the independent reference B')
    am = sc[(sc.method == 'alias_mass') & (sc.budget == m)].sort_values('cadence').score.to_numpy()
    for k in cfg.BENCH_N_TOP:
        rec = len(set(np.argsort(am)[:k]) & set(np.argsort(b)[:k])) / k
        _put(d, need, f'bench.recall_top{k}', rec, n=len(am),
             how=f'|top-{k} by alias mass at N_phi = {m} ∩ top-{k} by reference B| / {k}')
        _put(d, need, f'bench.regret_top{k}', float(c[f'regret_top{k}']), float(c[f'regret_top{k}_lo']),
             float(c[f'regret_top{k}_hi']), how='mean B-score A_R of the top-K minus that of '
             'reference A\'s (the shared set\'s) top-K; cadence bootstrap, 95%')


PRIOR = '06_prior_sweep_summary_short.csv'


@quantity(needs=[PRIOR], keys=[f'prior.n{n}.pop{p}.excess' for n in (8, 12)
                               for p in sorted(set(cfg.PRIOR_SWEEP_SIZES))])
def prior_size(d):
    """held-out excess A_R of ranking on a population-prior subsample, per N and subsample size."""
    need = [PRIOR]
    s = _csv(d / PRIOR)
    for r in s.itertuples(index=False):
        _put(d, need, f'prior.n{r.n_obs}.pop{r.n_pop}.excess', float(r.excess_mean),
             float(r.excess_lo), float(r.excess_hi), n=int(r.n_draws), unit='pp',
             how=f'held-out A_R ({int(cfg.PRIOR_SWEEP_REF_TRIALS)} trials per held-out asteroid) of the '
             'subsample pick minus the full-training pick, mean over folds, pools and draws; 2.5 and '
             '97.5 percentiles of the draws')


# recovery limits

NS7 = (8, 12)


@quantity(needs=['08_signal_limit_sweep.parquet', '08_signal_limit_fits.csv'],
          keys=[f'noise.{b}.n{n}.{c}.{q}' for b in ('lo', 'hi') for n in NS7
                for c in ('design', 'uniform', 'log') for q in ('ar_at_sigma', 'floor')])
def noise_floor(d):
    """A_R at NOISE_SIGMA and the fitted noise floor, per sub-band, N and cadence."""
    need = ['08_signal_limit_sweep.parquet', '08_signal_limit_fits.csv']
    sw = pd.read_parquet(d / need[0]); ft = _csv(d / need[1])
    for b, band in (('lo', BAND['lo']), ('hi', BAND['hi'])):
        for n in NS7:
            for c in ('design', 'uniform', 'log'):
                r = sw[(sw.n_obs == n) & (sw.cadence == c) & (sw.band == band) & sw.random_phase
                       & np.isclose(sw.sigma, NOISE_SIGMA)].iloc[0]
                _put(d, need, f'noise.{b}.n{n}.{c}.ar_at_sigma', float(r.alias_rate), float(r.alias_lo),
                     float(r.alias_hi), n=int(r.n_ast), how=f'sigma = {NOISE_SIGMA}; asteroid bootstrap, '
                     '1000 draws, 95%' + ('; design held out per fold, replicate mean' if c == 'design' else ''))
                f = ft[(ft.n_obs == n) & (ft.cadence == c) & (ft.band == band)].iloc[0]
                _put(d, need, f'noise.{b}.n{n}.{c}.floor', float(f.floor),
                     how=f'logistic fit in log2 sigma, fit_ok {bool(f.fit_ok)}')


HT, A4 = '08_harmonic_test.csv', '08_a4_significance.csv'


@quantity(needs=[HT, CV], keys=['half.rho', 'half.rate_a4_gt_a1', 'half.rate_a1_ge_a4']
          + [f'half.n{n}.rho' for n in NS])
def half_period(d):
    """Spearman rho between the P/2 rate under uniform and A1^2 - A4^2, and P/2 rates by A4 vs A1."""
    need = [HT, CV]
    ht = _csv(d / HT)
    x = ht[['p2_rate_uniform', 'A1sq_minus_A4sq']].to_numpy()
    rho = spearmanr(x[:, 0], x[:, 1]).statistic
    lo, hi = _boot_spearman_ci(x, 5000, 3)
    _put(d, need, 'half.rho', float(rho), lo, hi, n=len(ht), seed=3,
         how=f'Spearman(P/2 rate under uniform, mean over N, held out; A1^2 - A4^2), P >= P_split = {P_SPLIT_HR:g} h; '
         'asteroid bootstrap, 5000 draws, 95%')
    _put(d, need, 'half.rate_a4_gt_a1', float(ht[ht.A4 > ht.A1].p2_rate_uniform.mean()),
         n=int((ht.A4 > ht.A1).sum()), how='mean P/2 rate under uniform')
    _put(d, need, 'half.rate_a1_ge_a4', float(ht[ht.A1 >= ht.A4].p2_rate_uniform.mean()),
         n=int((ht.A1 >= ht.A4).sum()), how='mean P/2 rate under uniform')
    cv = _cv(d)
    u = cv[(cv.split == 'heldout') & (cv.role == 'uniform') & (cv.period_hr >= P_SPLIT_HR)]
    a = ht.set_index('object_id').A1sq_minus_A4sq
    for n in NS:
        g = u[u.n_obs == n].assign(p2=lambda t: t.halfperiod / t.n_trials).set_index('object_id')
        g = g.join(a, how='inner')
        _put(d, need, f'half.n{n}.rho', float(spearmanr(g.p2, g.A1sq_minus_A4sq).statistic), n=len(g),
             how='Spearman at one N, uniform, held out')


def _a4_class(row):
    # row is the z value (A4 - A1) / hypot(errors); beyond +-2 the order is called
    return 'a4_gt_a1' if row > 2 else ('a1_gt_a4' if row < -2 else 'undetermined')


@quantity(needs=[A4, HT], keys=['a4.detected_frac', 'a4.median_A1', 'a4.A1_below_sigma_frac']
          + [f'a4.{c}.{q}' for c in ('a4_gt_a1', 'a1_gt_a4', 'undetermined')
             for q in ('n', 'truth_a4_gt_a1', 'p2_rate')])
def a4_detection(d):
    """A4 detection rate in the photometry, A1 statistics, and P/2 rate per A4-vs-A1 class."""
    need = [A4, HT]
    a = _csv(d / A4); ht = _csv(d / HT)
    # 0.0027: the two-sided 3 sigma tail
    _put(d, need, 'a4.detected_frac', float((a.p_A4 < 0.0027).mean()), n=len(a),
         how='p_A4 < 0.0027 (chi2, 2 dof, A4 = 0), white-noise error model')
    _put(d, need, 'a4.median_A1', float(a.A1.median()), n=len(a), unit='mag', how='median')
    _put(d, need, 'a4.A1_below_sigma_frac', float((a.A1 < NOISE_SIGMA).mean()), n=len(a),
         how=f'A1 < sigma = {NOISE_SIGMA}')
    m = a.assign(cls=a.z_A4_minus_A1.map(_a4_class)).merge(ht[['object_id', 'p2_rate_uniform']], on='object_id')
    for c in ('a4_gt_a1', 'a1_gt_a4', 'undetermined'):
        g = m[m.cls == c]
        _put(d, need, f'a4.{c}.n', len(g), how='(A4 - A1) / hypot(err) beyond +-2')
        _put(d, need, f'a4.{c}.truth_a4_gt_a1', int((g.A4 > g.A1).sum()), n=len(g), how='truth-model A4 > A1')
        _put(d, need, f'a4.{c}.p2_rate', float(g.p2_rate_uniform.mean()) if len(g) else float('nan'),
             n=len(g), how='mean P/2 rate under uniform')


P6_CADS = ('design', 'uniform', 'log', 'random')


@quantity(needs=[CV, HT], keys=[f'p6.{s}.n{n}.{c}.{q}' for s in ('a4_gt_a1', 'a4_le_a1') for n in NS
                                for c in P6_CADS for q in ('p2', 'other', 'total')]
          + [f'spread.n{n}.{st}' for n in NS for st in ('set3', 'set3_noise', 'set23', 'set23_noise')]
          + [f'doubling.n{n}.{c}' for n in NS for c in ('design', 'uniform', 'log')])
def p6_tables(d):
    """held out, P >= P_SPLIT_HR: P/2 share, other failures and A_R by truth A4 > A1 or not.

    Also the per-asteroid spread of the P/2 rate over the three named cadences (set3) and
    over every cadence (set23: named plus CV_N_RANDOM random ones), each with its
    binomial-noise reference; and A_R if P/2 counted as correct (doubling.*)."""
    need = [CV, HT]
    cv = _cv(d)
    ht = _csv(d / HT).set_index('object_id')
    h = cv[(cv.split == 'heldout') & (cv.period_hr >= P_SPLIT_HR)].copy()
    h['cad'] = np.where(h.role == 'run', 'design', h.role)
    h = h[(h.role != 'run') | h.winner]
    h = h.assign(p2=h.halfperiod / h.n_trials, tot=h.alias_rate, ok2=(h.correct + h.halfperiod) / h.n_trials)
    per = h.groupby(['n_obs', 'cad', 'object_id'])[['p2', 'tot', 'ok2']].mean().reset_index()
    per['a4gt'] = per.object_id.map(ht.A4 > ht.A1)
    rng = np.random.default_rng(5)
    for n in NS:
        g = per[per.n_obs == n]
        for s, mask in (('a4_gt_a1', g.a4gt == True), ('a4_le_a1', g.a4gt == False)):  # noqa: E712
            for c in P6_CADS:
                x = g[mask & (g.cad.str.startswith('random') if c == 'random' else g.cad == c)]
                if c == 'random':
                    x = x.groupby('object_id')[['p2', 'tot']].mean()
                _put(d, need, f'p6.{s}.n{n}.{c}.p2', float(x.p2.mean()), n=len(x), how='mean P/2 share')
                _put(d, need, f'p6.{s}.n{n}.{c}.other', float((x.tot - x.p2).mean()), n=len(x),
                     how='mean A_R minus P/2 share')
                _put(d, need, f'p6.{s}.n{n}.{c}.total', float(x.tot.mean()), n=len(x), how='mean A_R')
        w = g.pivot_table(index='object_id', columns='cad', values='p2')
        nt = int(h.n_trials.iloc[0])
        for st, cols in (('set3', ['design', 'uniform', 'log']), ('set23', list(w.columns))):
            sp = (w[cols].max(axis=1) - w[cols].min(axis=1)).to_numpy()
            lo, hi = _boot_ci(sp, np.mean, 5000, 5)
            _put(d, need, f'spread.n{n}.{st}', float(sp.mean()), lo, hi, n=len(sp), seed=5,
                 how=f'per asteroid max - min P/2 rate over {len(cols)} cadences, mean; asteroid '
                 'bootstrap, 5000 draws, 95%')
            mu = w[cols].mean(axis=1).to_numpy()
            sim = rng.binomial(nt, np.clip(mu, 0, 1)[None, :, None], (200, len(mu), len(cols))) / nt
            _put(d, need, f'spread.n{n}.{st}_noise', float((sim.max(2) - sim.min(2)).mean()), n=200,
                 how='same spread if each cadence had the asteroid mean rate and only binomial noise '
                 f'on {nt} trials varied; 200 simulations', seed=5)
        for c in ('design', 'uniform', 'log'):
            x = g[g.cad == c]
            _put(d, need, f'doubling.n{n}.{c}', float(1 - x.ok2.mean()), n=len(x),
                 how=f'A_R with a P/2 recovery counted correct (P >= P_split = {P_SPLIT_HR:g} h)')


# dropout of one exposure (appendix)

@quantity(needs=['09_degradation_curve.parquet'],
          keys=[f'dropout.n{n}.{q}' for n in NS for q in ('max_delta', 'min_delta', 'baseline')])
def dropout(d):
    """largest and smallest held-out A_R increase from losing one exposure, and the full A_R, per N."""
    need = ['09_degradation_curve.parquet']
    g = pd.read_parquet(d / need[0])
    for n in NS:
        x = g[g.n_obs == n]
        i, j = x.delta_ar.idxmax(), x.delta_ar.idxmin()
        _put(d, need, f'dropout.n{n}.max_delta', float(x.delta_ar[i]),
             float(x.delta_ar[i] - 1.96 * x.delta_se[i]), float(x.delta_ar[i] + 1.96 * x.delta_se[i]),
             n=int(x.n_asteroids[i]), how=f'largest mean increase, exposure {int(x.drop_pos[i])} in time '
             'order; held out, replicate mean; ±1.96 paired SE')
        _put(d, need, f'dropout.n{n}.min_delta', float(x.delta_ar[j]),
             float(x.delta_ar[j] - 1.96 * x.delta_se[j]), float(x.delta_ar[j] + 1.96 * x.delta_se[j]),
             n=int(x.n_asteroids[j]), how=f'smallest mean increase, exposure {int(x.drop_pos[j])}; ±1.96 SE')
        _put(d, need, f'dropout.n{n}.baseline', float(x.baseline_ar.iloc[0]), n=int(x.n_asteroids.iloc[0]),
             how='held-out A_R of the replicate winners with every exposure')


# recommended cadence and medium- and long-bin designs (in-sample)

BINS = ('short', 'medium', 'long')


@quantity(needs=[f'10_design_{b}.csv' for b in BINS],
          keys=[f'design.{b}.n{n}.{q}' for b in BINS for n in NS
                for q in ('ar_train', 'uniform_ar_train', 'gain_train')] + [f'design.short.n{n}.times' for n in NS])
def bin_designs(d):
    """in-sample A_R of each bin's design and of uniform, and the recommended exposure times."""
    for b in BINS:
        need = [f'10_design_{b}.csv']
        f = _csv(d / need[0])
        for r in f.itertuples(index=False):
            k = f'design.{b}.n{r.n_obs}.'
            how = 'in-sample: scored on the asteroids it was designed on'
            _put(d, need, k + 'ar_train', float(r.mean_ar_train), n=int(r.n_ast), how=how)
            _put(d, need, k + 'uniform_ar_train', float(r.uniform_ar_train), n=int(r.n_ast), how=how)
            _put(d, need, k + 'gain_train', float(r.uniform_ar_train - r.mean_ar_train), n=int(r.n_ast),
                 how=how + '; an upper bound on the gain')
            if b == 'short':
                _put(d, need, k + 'times', str(r.obs_times), unit='h',
                     how=f'recommended cadence: replicate {r.rep}, start {r.init}')


@quantity(needs=['10_design_runs_short.parquet', '02_fourier_models.parquet', '02_filtered_meta.parquet'],
          keys=['methods.loss_vs_am_max'])
def loss_precision(d):
    """the CMA-ES loss (float32, complement form) of every recommended-design run
    against the float64 alias mass of the same times (alias_mass.posterior_proxies)."""
    from alias_mass import posterior_proxies
    from corpus import load_records
    need = ['10_design_runs_short.parquet', '02_fourier_models.parquet', '02_filtered_meta.parquet']
    runs = pd.read_parquet(d / need[0])
    recs = load_records(d, 'short')
    C = np.stack([r._model['coeffs'] for r in recs]); P = np.array([r.period for r in recs])
    T = 2.0 * NOISE_SIGMA ** 2
    u = runs.drop_duplicates(['n_obs', 'rep', 'run'])
    # the loss sees float32 times; give the float64 alias mass the same times, so the
    # difference is arithmetic precision and not a 1e-7 h shift of the cadence
    times = [np.array([float(x) for x in r.obs_times.split(',')], np.float32).astype(float)
             for r in u.itertuples(index=False)]
    diff = [abs(posterior_proxies(t[None], C, P, [T])[0][0, 0].mean() - r.am_train)
            for t, r in zip(times, u.itertuples(index=False))]
    _put(d, need, 'methods.loss_vs_am_max', float(max(diff)), n=len(diff),
         how='max over every run of |CMA-ES loss (float32) - alias mass (float64)| at the same float32 times')


@quantity(needs=['01_gated_meta.parquet'], keys=['excluded.alias.n', 'excluded.alias.short_hi'])
def excluded_alias(d):
    """objects excluded by eye as aliased (exclusions.csv), in total and with P_split <= P < 8 h."""
    need = ['01_gated_meta.parquet']
    root = Path(__file__).resolve().parents[1]
    ex = pd.read_csv(root / 'exclusions.csv', dtype=str)
    md5 = hashlib.md5((root / 'exclusions.csv').read_bytes()).hexdigest()[:12]
    meta = pd.read_parquet(d / need[0]).assign(object_id=lambda m: m.object_id.astype(str))
    a = ex[ex.reason == 'alias'].merge(meta[['object_id', 'period_hr']], on='object_id', how='left')
    _put(d, need, 'excluded.alias.n', len(a), how=f'visual exclusions with reason alias (exclusions.csv md5 {md5})')
    _put(d, need, 'excluded.alias.short_hi', int(a.period_hr.between(P_SPLIT_HR, 8.0, inclusive='left').sum()),
         n=len(a), how=f'of those, P_split = {P_SPLIT_HR:g} h <= P < 8 h')


MECH_N = (min(NS), max(NS))


def _window_at_fs(cads):
    """largest |W(f_s)|^2 over cadences (h), at uniform spacing's sampling frequency f_s = (N - 1) / T_BLOCK."""
    from paper_figures import _window
    return max(float(_window(t, [24.0 * (len(t) - 1) / T_BLOCK])[0]) for t in cads)


@quantity(needs=['02_fourier_models.parquet', CV],
          keys=[f'mech.{k}.n{n}.{c}' for k in ('uniform', 'log', 'design') for n in MECH_N
                for c in ('true', 'half', 'reflected', 'elsewhere')]
          + ['mech.log.window_fs_max', 'mech.design.window_fs_max'])
def mechanism(d):
    """posterior mass per class (true, P/2, reflected, elsewhere), as drawn in fig_mechanism.

    Also reports the largest |W(f_s)|^2 of the log and designed cadences (_window_at_fs)."""
    from cadences import make_log
    from falc import freq_grid
    from heldout import fold_winners
    from paper_figures import mechanism_stacks, mechanism_budget
    need, grid = ['02_fourier_models.parquet', CV], freq_grid()
    for n in MECH_N:
        b = mechanism_budget(mechanism_stacks(d, n, grid), n, grid)
        for k, cls in b.items():
            for c, v in cls.items():
                lo, hi = _boot_ci(v, np.mean, 5000, 4)
                _put(d, need, f'mech.{k}.n{n}.{c}', float(v.mean()), lo, hi, n=len(v), seed=4,
                     how=f'mean posterior mass at T = 2 sigma^2 in class {c}, N = {n}, held out; '
                         'asteroid bootstrap, 5000 draws, 95%')
    designs = [t for w in fold_winners('short', d).values() for *_, t in w]
    for k, cads in (('log', [make_log(n) for n in NS]), ('design', designs)):
        _put(d, need, f'mech.{k}.window_fs_max', _window_at_fs(cads), n=len(cads),
             how=f'largest |W(f_s)|^2 over cadences, f_s = (N - 1) / {T_BLOCK:g} h, N = {min(NS)} to {max(NS)}')
