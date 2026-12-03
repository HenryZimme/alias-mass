"""Benchmarks the alias-mass proxy against the Monte Carlo alias rate A_R, cost against ranking quality.

The cadences are the first shared random cadences (shared_ar.py) at one N. Alias rates
come from falc.alias_rate_matrix (FALC, the least-squares Fourier period search of
Harris et al. 1989); alias mass and entropy from alias_mass.posterior_proxies (the
batched NumPy/CuPy equivalent of the JAX loss), on the device FALC uses, so proxy
and Monte Carlo are timed on the same hardware.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata

import falc
import shared_ar
from alias_mass import posterior_proxies, PROXY_MEM_BUDGET
from cadences import anchored_mingap_cadences
from falc import freq_grid
from config import (cfg, DATA_DIR as _DATA_DIR, T_BLOCK, MIN_GAP_HR, NOISE_SIGMA, BASE_SEED, PERIOD_BINS,
                    N_PHI)
from console import item, bar, postfix

DATA_DIR = Path(_DATA_DIR)


# corpus loading
def _bin_bounds(period_bin):
    if period_bin == 'global':
        return -np.inf, np.inf
    for b, lo, hi in PERIOD_BINS:
        if b == period_bin:
            return lo, hi
    raise ValueError(f"unknown period_bin {period_bin!r}. use 'global' or a name in PERIOD_BINS")


def load_corpus(period_bin='short', oids=None):
    """truth models of the bin's asteroids (or only those in `oids`), in the row order of
    02_filtered_meta.parquet.

    Returns a dict: coeffs (n, 2K+1) truth Fourier coefficients with K =
    cfg.fourier_n_terms harmonics, periods (n,) in h, oids (list of str), a2a1 (n,)
    the A2/A1 harmonic amplitude ratio, and n_terms = K. FALC recovery fits K = 2."""
    meta = pd.read_parquet(DATA_DIR / '02_filtered_meta.parquet')
    coef = pd.read_parquet(DATA_DIR / '02_fourier_models.parquet')
    meta['object_id'] = meta['object_id'].astype(str)
    coef['object_id'] = coef['object_id'].astype(str)
    if oids is not None:
        meta = meta[meta['object_id'].isin({str(o) for o in oids})]

    lo, hi = _bin_bounds(period_bin)
    meta   = meta[(meta['period_hr'] >= lo) & (meta['period_hr'] < hi)]

    cby = {r.object_id: r for r in coef.itertuples(index=False)}
    coeffs, periods, oids, a2a1 = [], [], [], []
    for row in meta.itertuples(index=False):
        fm = cby.get(row.object_id)
        if fm is None:
            continue
        coeffs.append([float(c) for c in fm.coeffs.split(',')])
        periods.append(float(row.period_hr))
        oids.append(row.object_id)
        a2a1.append(float(fm.A2_over_A1))
    if not oids:
        raise RuntimeError(f"empty corpus for bin={period_bin!r}")
    return {
        'coeffs': np.array(coeffs, dtype=np.float64),
        'periods': np.array(periods, dtype=np.float64),
        'oids': oids,
        'a2a1': np.array(a2a1, dtype=np.float32),
        'n_terms': int((np.array(coeffs).shape[1] - 1) // 2),
    }


def _models(corpus):
    return [{'coeffs': corpus['coeffs'][i].astype(np.float64),
             'n_terms': corpus['n_terms']}
            for i in range(len(corpus['oids']))]


# alias rate and proxies per cadence
def ar_per_object(obs_times_hr, corpus, n_trials, sigma=NOISE_SIGMA, seed=0):
    """(n_ast,) alias rate of every asteroid in `corpus` on one cadence.

    Asteroid i is seeded seed + i; streams in this module are kept apart by prime
    offsets on `seed` rather than by cross_validation's stride of 1000."""
    mods = _models(corpus)
    if not mods:
        return np.empty(0, dtype=np.float64)
    res = falc.alias_rate_corpus(
        mods, [float(p) for p in corpus['periods']],
        np.asarray(obs_times_hr, float), n_trials, sigma,
        [seed + i for i in range(len(mods))])
    return np.array([r['alias_rate'] for r in res], dtype=np.float64)


def ar_corpus(obs_all, corpus, n_trials, sigma=NOISE_SIGMA, seed=0, fused=True, progress=None,
              per_asteroid=False, refine=True):
    """(n_cad,) mean alias rate over the corpus per cadence, or (n_cad, n_ast) with per_asteroid.

    Asteroid i is seeded seed + i for every cadence. fused selects the fused GPU
    kernel of alias_rate_matrix; refine=False recovers the period on the coarse
    grid only (the benchmark's Monte Carlo arm); progress is a bar label."""
    mods = _models(corpus)
    with _falc_budget():
        out = falc.alias_rate_matrix(mods, [float(p) for p in corpus['periods']], obs_all, n_trials,
                                     sigma, [seed + i for i in range(len(mods))],
                                     fused=fused, progress=progress, refine=refine)['alias_rate']
    falc.falc_clear_draw_cache()
    return out if per_asteroid else out.mean(1)


@contextmanager
def _falc_budget():
    """FALC_MEM_BUDGET capped at a third of free device memory, since JAX may hold the
    rest; floor 64 MiB so blocks stay large enough to be efficient."""
    free, keep = _device_free_bytes(), falc.FALC_MEM_BUDGET
    if free is not None:
        falc.FALC_MEM_BUDGET = max(64 << 20, min(keep, free // 3))
    try:
        yield
    finally:
        falc.FALC_MEM_BUDGET = keep


def _coarse_chunk(n_cad, rows, n_obs):
    """cadences per call of the Monte Carlo arm (refine=False) that fit FALC_MEM_BUDGET.

    Per (cadence, row): the float64 magnitudes and three temporaries of their size, and
    the coarse-grid RSS of range_rss in float64 with its accumulator, product and
    square, four arrays of N_FREQ_GRID values. alias_rate_matrix sizes its chunks for
    the magnitudes only, which is enough for the fused kernel but not for this path."""
    from config import N_FREQ_GRID
    per_cad = rows * (8 * 4 * int(n_obs) + 4 * 8 * int(N_FREQ_GRID))
    return int(max(1, min(n_cad, falc.FALC_MEM_BUDGET // per_cad)))


def _sync():
    """wait for the queued device work; nothing to wait for without a GPU."""
    xp = falc.xp
    if xp is not np and not getattr(xp, 'SHIM', False):
        xp.cuda.Device().synchronize()


def linear_cost_fit(budgets, ms):
    """(overhead, slope) of the least-squares line ms = overhead + slope * budget.

    With fewer than two distinct budgets the line goes through the origin."""
    x, y = np.asarray(budgets, float), np.asarray(ms, float)
    if len(np.unique(x)) < 2:
        return 0.0, float(np.mean(y / x))
    slope, overhead = np.polyfit(x, y, 1)
    return float(overhead), float(slope)


# posterior_proxies holds about six (cadences, phases, asteroids, frequencies) float64
# arrays at its peak: RSS, the two projection temporaries, and exp, p and p W
PROXY_PEAK_BLOCKS = 6


def _device_free_bytes():
    """bytes CuPy can still get: free on the device plus free in its own pool.
    None without a GPU."""
    xp = falc.xp
    if xp is np or getattr(xp, 'SHIM', False):
        return None
    return int(xp.cuda.Device().mem_info[0]) + int(xp.get_default_memory_pool().free_bytes())


def proxy_cad_chunk(n_cad, n_ast, n_phi, n_freq, free_bytes, budget=PROXY_MEM_BUDGET):
    """cadences per posterior_proxies block.

    budget // (4 x block) matches posterior_proxies' own default; it is lowered when
    the device has less free memory than PROXY_PEAK_BLOCKS blocks need (JAX may
    still hold memory from earlier work in the process)."""
    block = int(n_phi) * int(n_ast) * int(n_freq) * 8
    c     = max(1, min(int(n_cad), budget // (4 * block)))
    if free_bytes is not None:
        c = max(1, min(c, int(free_bytes) // (PROXY_PEAK_BLOCKS * block)))
    return c


def proxy_matrix(obs_all, corpus, kind='am', temperature=None, sigma=NOISE_SIGMA, n_phi=None,
                 per_phase=False):
    """(n_cad, n_ast) float64 alias mass ("am") or entropy ("h") per (cadence, asteroid).

    temperature is T in mag^2 (default T* = 2 sigma^2, the analytic temperature,
    sigma in mag); n_phi rotation phases (default N_PHI); per_phase=True keeps
    each phase, (n_cad, n_phi, n_ast) (posterior_proxies)."""
    T = float(temperature) if temperature is not None else 2.0 * sigma ** 2
    C = proxy_cad_chunk(len(np.atleast_2d(obs_all)), len(corpus['oids']), n_phi or N_PHI,
                        len(freq_grid()), _device_free_bytes())
    AM, H = posterior_proxies(obs_all, corpus['coeffs'].astype(np.float64),
                              corpus['periods'].astype(np.float64), [T], falc.xp, n_phi=n_phi,
                              entropy=kind == 'h', cad_chunk=C, per_phase=per_phase)
    # free the CuPy pool so the next call's differently sized blocks fit
    falc.falc_clear_draw_cache()
    return {'am': AM, 'h': H}[kind][0]


# candidate pool
def stratified_cadence_pool(n_obs, corpus, n_cad=60, oversample=8,
                            screen_trials=25, seed=BASE_SEED, fused=True, progress=None):
    """draw a cadence pool spanning the achievable A_R range.

    Samples `n_cad * oversample` anchored min-gap cadences, scores them with
    `screen_trials` trials, and keeps the cadences at n_cad evenly spaced ranks of
    the screened A_R, best and worst included, so the pool spans the range and
    follows the screened distribution. Returns (obs_all (n_cad, n_obs) in h,
    screen_ar (n_cad,)); fewer than n_cad when ranks coincide."""
    rng   = np.random.default_rng(seed)
    pool  = anchored_mingap_cadences(n_obs, n_cad * oversample, T_BLOCK, MIN_GAP_HR, rng)
    ar    = ar_corpus(pool, corpus, screen_trials, seed=seed, fused=fused, progress=progress)
    order = np.argsort(ar)
    pick  = np.unique(np.linspace(0, len(order) - 1, n_cad).astype(int))
    sel   = order[pick]
    return pool[sel], ar[sel]


def mc_budget_grid(per_octave, k_max):
    """trial budgets: per_octave geometric steps per doubling, from 1 to k_max."""
    n = int(np.floor(per_octave * np.log2(k_max) + 1e-9)) + 1    # 1e-9: keep k_max when it is on the grid
    return sorted({int(round(2.0 ** (i / per_octave))) for i in range(n)})


def regret_top(scores, ref_pick, ref_score, n_top):
    """mean ref_score A_R of the n_top cadences `scores` ranks best, minus that of the
    n_top cadences ref_pick ranks best. ref_pick and ref_score are independent
    references, so the noise that picks is not the noise that scores; the regret
    is in A_R units and can fall below 0."""
    a = np.argsort(scores, kind='stable')[:n_top]
    b = np.argsort(ref_pick, kind='stable')[:n_top]
    return float(ref_score[a].mean() - ref_score[b].mean())


def benchmark_proxy_vs_mc(n_obs=12, period_bin='short', n_cad=None, am_phases=None, mc_per_octave=None,
                          mc_max=None, n_rep=None, gt_trials=None, n_top=None, stop_top=None,
                          temperature=None, seed=BASE_SEED, out_csv=None, out_scores=None,
                          out_refs=None, verbose=True):
    """cost against ranking quality on the first `n_cad` shared random cadences at N =
    n_obs (03_shared_cadences.parquet; no screening, so the pool is what a scheduler
    would face) over every asteroid of the bin.

    Alias mass uses N_phi rotation phases (deterministic) and Monte Carlo N_trial
    noise trials (`n_rep` replicates). The Monte Carlo arm recovers each
    trial's period as the RSS argmin on the coarse grid alone (alias_rate_matrix with
    refine=False), the grid alias mass uses, so both project every row onto the same
    fit basis at the same frequencies and cost = rows = N_phi n_ast or N_trial n_ast.
    The timed alias-mass path is proxy_matrix (posterior_proxies, as the prior sweep
    calls it). References A and B are the production A_R (coarse-to-fine FALC with
    FALC_N_PEAKS refinement): A is the shared alias rate of these cadences
    (03_shared_ar.parquet, cfg.SHARED_N_TRIALS trials), B a separate `gt_trials`-trial
    run on its own seeds (seed + 19937 + asteroid), so the two are independent.

    Budgets are nested. Replicate r is one Monte Carlo pass over the trials of a
    mc_max-trial draw (seeds seed + 1 + 7919 r + asteroid), run in blocks from one
    grid budget to the next (alias_rate_matrix trial_range); the score at budget b is
    the A_R of the pass's first b trials, the same as a separate b-trial run. The
    replicates' draws are generated before the timing and held on the device
    together. The alias-mass phase grids of every N_phi dividing max(am_phases) are
    every k-th phase of the largest grid, so one per-phase posterior gives them all;
    the other N_phi are separate runs.

    Timing: ms_per_cadence_raw is the time of a Monte Carlo pass up to each budget
    (summed over its blocks, device synchronized) or of an alias-mass run (NaN for
    N_phi read off the largest grid); ms_per_cadence is the least-squares line
    fit_overhead_ms + fit_slope_ms * budget through each method's raw times
    (linear_cost_fit), used for the cost at any budget.

    Reference A picks; reference B (independent noise) scores:
      rho = Spearman(score, B); regret_top{K} = regret_top(score, A, B, K)
    Monte Carlo budgets run on a geometric grid until the mean regret_top{stop_top}
    is <= 0 and the mean rho reaches alias mass's best, then one octave more so that
    bootstrap draws needing a few more trials still reach parity; or to mc_max.

    Writes, under DATA_DIR unless a path is given: the per-(method, budget,
    replicate) table (out_csv, 06_proxy_vs_mc_benchmark_N{n}_{bin}.csv), every
    per-cadence score with both references (out_scores, 06_proxy_vs_mc_scores_...
    .parquet) for summarize_proxy_benchmark, and both references per (cadence,
    asteroid) (out_refs, 06_proxy_vs_mc_refs_....parquet). Returns (table, scores)."""
    corpus  = load_corpus(period_bin)
    n_ast   = len(corpus['oids'])
    am_phases     = list(am_phases or cfg.BENCH_AM_PHASES)
    n_cad         = cfg.BENCH_N_CAD if n_cad is None else n_cad
    mc_per_octave = cfg.BENCH_MC_PER_OCTAVE if mc_per_octave is None else mc_per_octave
    mc_max        = cfg.BENCH_MC_MAX if mc_max is None else mc_max
    n_rep         = cfg.BENCH_N_REP if n_rep is None else n_rep
    gt_trials     = cfg.BENCH_GT_TRIALS if gt_trials is None else gt_trials
    n_top         = tuple(cfg.BENCH_N_TOP if n_top is None else n_top)
    stop_top      = cfg.BENCH_STOP_TOP if stop_top is None else stop_top
    shared  = shared_ar.matrix(n_obs, corpus['oids'], DATA_DIR)
    if n_cad > len(shared['obs']):
        raise ValueError(f'n_cad = {n_cad} exceeds the {len(shared["obs"])} shared cadences at n={n_obs}; '
                         'raise SHARED_N_CAD or lower BENCH_N_CAD')
    obs_all = shared['obs'][:n_cad]
    if verbose:
        item(f'n={n_obs} {period_bin} bin: {n_cad} shared cadences, {n_ast} asteroids, reference a '
             f'at {shared["n_trials"]} trials, reference b at {gt_trials} trials', progress=True)
    # distinct prime offsets keep the RNG streams of reference B and the Monte Carlo
    # replicates disjoint; the shared set has its own stream (shared_ar.noise_seed)
    gt_a_m = shared['alias_rate'][:n_cad]
    gt_b_m = ar_corpus(obs_all, corpus, gt_trials, seed=seed + 19937, progress=verbose and 'reference b',
                       per_asteroid=True)
    gt_a, gt_b = gt_a_m.mean(1), gt_b_m.mean(1)
    C, A = gt_a_m.shape
    pd.DataFrame({'cadence': np.repeat(np.arange(C), A), 'object_id': np.tile(corpus['oids'], C),
                  'ref_a': gt_a_m.ravel(), 'ref_b': gt_b_m.ravel(), 'n_trials_a': shared['n_trials'],
                  'n_trials_b': gt_trials}).to_parquet(
        Path(out_refs) if out_refs else DATA_DIR / f'06_proxy_vs_mc_refs_N{n_obs}_{period_bin}.parquet',
        index=False)
    rows, sc_rows = [], []

    def _score(method, budget, rep, s, raw_ms):
        s = np.asarray(s, float)
        rows.append({'method': method, 'budget': int(budget), 'rep': rep, 'n_obs': n_obs,
                     'period_bin': period_bin, 'n_cad': n_cad, 'n_ast': n_ast,
                     'rows': int(budget) * n_ast, 'ms_per_cadence': np.nan, 'ms_per_cadence_raw': raw_ms,
                     'rho': float(spearmanr(s, gt_b).statistic),
                     **{f'regret_top{k}': regret_top(s, gt_a, gt_b, k) for k in n_top}})
        sc_rows.append(pd.DataFrame({'method': method, 'budget': int(budget), 'rep': rep,
                                     'cadence': np.arange(n_cad), 'score': s}))

    for name, ref, k in (('ref_a', gt_a, shared['n_trials']), ('ref_b', gt_b, gt_trials)):
        sc_rows.append(pd.DataFrame({'method': name, 'budget': k, 'rep': 0,
                                     'cadence': np.arange(n_cad), 'score': ref}))
    grid   = mc_budget_grid(mc_per_octave, mc_max)
    m_max  = max(am_phases)
    nested = [m for m in am_phases if m_max % m == 0]
    pb     = bar(total=1 + len(am_phases) - len(nested) + len(grid) * n_rep, desc='budgets', unit='run',
                 disable=not verbose)
    proxy_matrix(obs_all[:2], corpus, 'am', temperature)            # warm-up: keep compilation out of the timing
    postfix(pb, f'alias mass, {m_max} phases')
    t0 = time.perf_counter()
    pp = proxy_matrix(obs_all, corpus, 'am', temperature, n_phi=m_max, per_phase=True)   # (n_cad, M, n_ast)
    am = {m: (pp[:, ::m_max // m].mean(1).mean(1), np.nan) for m in nested}
    am[m_max] = (am[m_max][0], 1e3 * (time.perf_counter() - t0) / n_cad)
    pb.update(1)
    for m in am_phases:
        if m in am:
            continue
        postfix(pb, f'alias mass, {m} phases')
        t0    = time.perf_counter()
        am[m] = (proxy_matrix(obs_all, corpus, 'am', temperature, n_phi=int(m)).mean(1),
                 1e3 * (time.perf_counter() - t0) / n_cad)
        pb.update(1)
    for m in am_phases:
        _score('alias_mass', m, 0, *am[m])
    best_am = max(r['rho'] for r in rows)
    ar_corpus(obs_all[:2], corpus, 4, seed=seed, refine=False)        # warm-up
    mods, per = _models(corpus), [float(p) for p in corpus['periods']]
    seeds     = [[seed + 1 + 7919 * r + i for i in range(n_ast)] for r in range(n_rep)]
    correct   = np.zeros((n_rep, n_cad, n_ast))
    spent     = np.zeros(n_rep)
    keep      = falc._DRAW_CACHE_SIZE
    falc._DRAW_CACHE_SIZE = max(keep, n_rep)
    stop_at, prev = None, 0
    try:
        with _falc_budget():
            if verbose:
                steps = np.diff([0, *grid])
                free  = _device_free_bytes()
                item(f'monte carlo memory: budget {falc.FALC_MEM_BUDGET / 2 ** 30:.2f} GiB'
                     + (f' (free {free / 2 ** 30:.2f} GiB)' if free is not None else '')
                     + f', {_coarse_chunk(n_cad, n_ast * int(steps.min()), n_obs)} to '
                     f'{_coarse_chunk(n_cad, n_ast * int(steps.max()), n_obs)} cadences per call',
                     progress=True)
            for sd in seeds:
                falc._falc_draws(mods, per, mc_max, n_obs, NOISE_SIGMA, sd)
            for i_k, k in enumerate(grid):
                if stop_at is not None and i_k > stop_at:
                    break
                postfix(pb, f'monte carlo, {k} trials')
                for r in range(n_rep):
                    _sync()
                    t0 = time.perf_counter()
                    correct[r] += falc.alias_rate_matrix(mods, per, obs_all, mc_max, NOISE_SIGMA, seeds[r],
                                                         refine=False, trial_range=(prev, k),
                                                         cad_chunk=_coarse_chunk(n_cad, n_ast * (k - prev), n_obs)
                                                         )['correct']
                    _sync()
                    spent[r] += time.perf_counter() - t0
                    _score('MC', k, r, ((k - correct[r]) / k).mean(1), 1e3 * spent[r] / n_cad)
                    pb.update(1)
                prev = k
                g = [x for x in rows if x['method'] == 'MC' and x['budget'] == k]
                if (stop_at is None and np.mean([x[f'regret_top{stop_top}'] for x in g]) <= 0
                        and np.mean([x['rho'] for x in g]) >= best_am):
                    stop_at = i_k + mc_per_octave
    finally:
        falc._DRAW_CACHE_SIZE = keep
        falc.falc_clear_draw_cache()
    pb.close()
    df = pd.DataFrame(rows)
    for meth, g in df.groupby('method'):
        t = g.dropna(subset=['ms_per_cadence_raw'])
        overhead, slope = linear_cost_fit(t.budget, t.ms_per_cadence_raw)
        df.loc[g.index, 'fit_overhead_ms'], df.loc[g.index, 'fit_slope_ms'] = overhead, slope
        df.loc[g.index, 'ms_per_cadence'] = overhead + slope * g.budget
    df.to_csv(Path(out_csv) if out_csv else DATA_DIR / f'06_proxy_vs_mc_benchmark_N{n_obs}_{period_bin}.csv',
              index=False)
    sc = pd.concat(sc_rows, ignore_index=True)
    sc.to_parquet(Path(out_scores) if out_scores else DATA_DIR / f'06_proxy_vs_mc_scores_N{n_obs}_{period_bin}.parquet',
                  index=False)
    return df, sc


def _isotonic(y, increasing=True):
    """least-squares monotone fit by pool-adjacent-violators, equal weights."""
    y = np.asarray(y, float)
    if not increasing:
        return -_isotonic(-y)
    v, w = [], []
    for yi in y:
        v.append(yi); w.append(1)
        while len(v) > 1 and v[-2] > v[-1]:
            t = w[-2] + w[-1]
            v[-2] = (v[-2] * w[-2] + v[-1] * w[-1]) / t; w[-2] = t
            v.pop(); w.pop()
    return np.repeat(v, w)


def _parity(k, fit_mc, target):
    """trial budget at which the fitted Monte Carlo curve first reaches `target`,
    linear in log k between grid budgets; nan when it never does."""
    j = int(np.searchsorted(fit_mc, target - 1e-12))   # a fit equal to target up to rounding reaches it
    if j >= len(k):
        return np.nan
    if j == 0 or fit_mc[j] == fit_mc[j - 1]:
        return float(k[j])
    u = (target - fit_mc[j - 1]) / (fit_mc[j] - fit_mc[j - 1])
    return float(np.exp(np.log(k[j - 1]) + u * (np.log(k[j]) - np.log(k[j - 1]))))


def summarize_proxy_benchmark(sc, n_ast, n_top=None, n_boot=None, seed=0, table=None):
    """curves and cost parity from the per-cadence scores of benchmark_proxy_vs_mc.
    Each bootstrap draw resamples the cadences with replacement; Monte Carlo rho and
    regret at a budget are the mean over its replicates on that draw. Each curve is
    fitted monotone in budget (rho rising, regret falling). Parity: for each N_phi,
    N_trial* is where the fitted Monte Carlo rho reaches alias mass's fitted rho,
    and ratio = N_trial* / N_phi (the row ratio).

    Returns (curves, parity) DataFrames. curves: one row per (method, budget) with
    rho and regret_top{k}, their monotone fits (_fit) and 95% bootstrap intervals
    (_lo, _hi). parity: one row per N_phi (what = 'phases') with rho_am_fit, ratio and
    its interval, and censored_frac, the fraction of draws whose Monte Carlo curve
    never reaches parity (ratio +inf). With table, the per-run table of
    benchmark_proxy_vs_mc, parity also gets the fitted cost per cadence (ms) of alias
    mass at N_phi (ms_am) and of Monte Carlo at the parity budget ratio * N_phi
    (ms_mc, +inf when censored), from each method's linear cost fit."""
    n_top  = tuple(cfg.BENCH_N_TOP if n_top is None else n_top)
    n_boot = cfg.BENCH_N_BOOT if n_boot is None else n_boot
    ref = {m: sc[sc.method == m].sort_values('cadence').score.to_numpy() for m in ('ref_a', 'ref_b')}
    n_cad = len(ref['ref_a'])

    def block(method):
        g = sc[sc.method == method]
        ks = np.sort(g.budget.unique())
        reps = int(g.rep.max()) + 1
        arr = np.full((len(ks), reps, n_cad), np.nan)
        for i, kk in enumerate(ks):
            for r, gg in g[g.budget == kk].groupby('rep'):
                arr[i, int(r)] = gg.sort_values('cadence').score.to_numpy()
        return ks, arr

    blocks = {m: block(m) for m in ('alias_mass', 'MC')}

    def stats(idx):
        a, b = ref['ref_a'][idx], ref['ref_b'][idx]
        rb   = rankdata(b); rb = rb - rb.mean()
        best = {k: b[np.argsort(a, kind='stable')[:k]].mean() for k in n_top}
        out  = {}
        for m, (ks, arr) in blocks.items():
            s   = arr[:, :, idx]                                          # (budgets, reps, cadences)
            rs  = rankdata(s, axis=2); rs = rs - rs.mean(2, keepdims=True)
            rho = (rs @ rb) / np.sqrt((rs * rs).sum(2) * (rb @ rb))
            top = np.argsort(s, axis=2, kind='stable')
            reg = {k: b[top[:, :, :k]].mean(2) - best[k] for k in n_top}
            out[m] = (rho.mean(1), {k: v.mean(1) for k, v in reg.items()})
        return out

    def fits(st):
        f = {}
        for m, (rho, reg) in st.items():
            f[m] = (_isotonic(rho), {k: _isotonic(v, increasing=False) for k, v in reg.items()})
        k_mc = blocks['MC'][0]
        ratio = np.array([_parity(k_mc, f['MC'][0], t) for t in f['alias_mass'][0]]) / blocks['alias_mass'][0]
        return f, ratio

    point = stats(np.arange(n_cad)); f0, r0 = fits(point)
    rng = np.random.default_rng(seed)
    boot_f, boot_r = [], []
    for _ in range(n_boot):
        fb, rb_ = fits(stats(rng.integers(0, n_cad, n_cad)))
        boot_f.append(fb); boot_r.append(rb_)
    # curves: linear interpolation, NaN ignored. Ratios: inverted_cdf returns an
    # observed value, so +inf draws give an open bound instead of NaN from interpolation
    q = lambda x: np.nanpercentile(np.asarray(x), [2.5, 97.5], axis=0)
    # a draw whose Monte Carlo curve never reaches parity within its trial cap has a ratio
    # above cap / N_phi: count it as +inf, so the interval opens upward instead of
    # silently dropping the draw
    qr = lambda x: np.quantile(np.where(np.isnan(x), np.inf, x), [0.025, 0.975], axis=0,
                               method='inverted_cdf')
    rows = []
    for m, (ks, _) in blocks.items():
        lo_rho, hi_rho = q([fb[m][0] for fb in boot_f])
        reg_ci = {k: q([fb[m][1][k] for fb in boot_f]) for k in n_top}
        for i, kk in enumerate(ks):
            rows.append({'method': m, 'budget': int(kk), 'rows': int(kk) * n_ast,
                         'rho': point[m][0][i], 'rho_fit': f0[m][0][i], 'rho_lo': lo_rho[i], 'rho_hi': hi_rho[i],
                         **{f'regret_top{k}': point[m][1][k][i] for k in n_top},
                         **{f'regret_top{k}_fit': f0[m][1][k][i] for k in n_top},
                         **{f'regret_top{k}_lo': reg_ci[k][0][i] for k in n_top},
                         **{f'regret_top{k}_hi': reg_ci[k][1][i] for k in n_top}})
    curves = pd.DataFrame(rows)
    br = np.asarray(boot_r)
    lo, hi = qr(br)
    par = pd.DataFrame({'what': 'phases', 'phases': blocks['alias_mass'][0], 'rho_am_fit': f0['alias_mass'][0],
                        'ratio': np.where(np.isnan(r0), np.inf, r0), 'ratio_lo': lo, 'ratio_hi': hi,
                        'censored_frac': np.isnan(br).mean(0)})
    if table is not None:
        fit = {m: table[table.method == m][['fit_overhead_ms', 'fit_slope_ms']].iloc[0] for m in ('alias_mass', 'MC')}
        cost = lambda m, b: fit[m].fit_overhead_ms + fit[m].fit_slope_ms * b
        par['ms_am'] = cost('alias_mass', par.phases)
        par['ms_mc'] = np.where(np.isfinite(par.ratio), cost('MC', par.ratio * par.phases), np.inf)
    return curves, par
