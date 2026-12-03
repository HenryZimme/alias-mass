"""Calibrates the proxies: how well alias mass and posterior entropy rank cadences by Monte Carlo A_R.

The calibration runs on every short-bin asteroid, across posterior temperatures, on
the shared reference set of random cadences (shared_ar.py). A_R is the Monte Carlo
alias rate of FALC, the least-squares Fourier period search of Harris et al. (1989).
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import cfg, DATA_DIR as _DATA_DIR, N_OBS_VALUES, T_BLOCK, NOISE_SIGMA, BASE_SEED
import falc
import shared_ar
from alias_mass import posterior_proxies
from cadences import (make_clustered, make_fibonacci, make_prime, make_geometric, make_geometric_rev,
                      make_log)
from corpus import bin_records
from console import item, timer

DATA_DIR          = Path(_DATA_DIR)
N_RECOVERY_PARAMS = falc.falc_n_params()   # FALC recovery model: 1 + 2 * FALC_N_HARMONICS columns


def tau_star(n_obs):
    """analytic tau* = 2/(N - p), p = N_RECOVERY_PARAMS; the floor of 1 on N - p keeps
    it finite for N <= p."""
    return 2.0 / max(int(n_obs) - N_RECOVERY_PARAMS, 1)


def tau_grid(n_obs, n_temps=None, n_fine=None):
    """sorted tau values: n_temps log-spaced over cfg.CALIB_TAU_RANGE, n_fine log-spaced
    within a factor cfg.CALIB_FINE_SPAN of tau*(n_obs) on each side, and tau* itself."""
    n_temps = cfg.CALIB_N_TEMPS if n_temps is None else n_temps
    n_fine  = cfg.CALIB_N_FINE if n_fine is None else n_fine
    lo, hi  = (np.log10(x) for x in cfg.CALIB_TAU_RANGE)
    ts, w   = tau_star(n_obs), np.log10(cfg.CALIB_FINE_SPAN)
    fine    = np.logspace(np.log10(ts) - w, np.log10(ts) + w, n_fine) if n_fine else []
    return np.unique(np.r_[np.logspace(lo, hi, n_temps), fine, ts])


def abs_T(tau, n_obs, sigma=NOISE_SIGMA):
    """temperature T = tau (N - p) sigma^2 (mag^2) for dimensionless tau, sigma in mag.

    abs_T(tau_star(N), N) is the analytic T* = 2 sigma^2."""
    return np.asarray(tau, float) * max(int(n_obs) - N_RECOVERY_PARAMS, 1) * float(sigma) ** 2


def proxies(obs_all, recs, T_grid, progress=None):
    """(AM, H), each (n_T, n_cad, n_ast), at temperatures T_grid (mag^2), on the GPU
    when there is one (falc.xp)."""
    coeffs, periods = _arrays(recs)
    return posterior_proxies(obs_all, coeffs, periods, T_grid, falc.xp, progress=progress)


# the short bin, and its sub-bands below and above P_SPLIT_HR (corpus.stratum)
SCOPES = ('short', 'short_lo', 'short_hi')


def _arrays(recs):
    return (np.array([r._model['coeffs'] for r in recs], dtype=float),
            np.array([r.period for r in recs], dtype=float))


def named_cadences(n):
    """{label: times in h}: the deterministic cadences scored next to the random ones
    (a wider set than cross_validation.baselines, which has uniform and log only)."""
    return {'uniform': np.linspace(0.0, T_BLOCK, n), 'clustered': make_clustered(n),
            'fibonacci': make_fibonacci(n), 'prime': make_prime(n),
            'geometric': make_geometric(n), 'geometric_rev': make_geometric_rev(n),
            'log': make_log(n)}


def calibrate(scopes=SCOPES, n_temps=None, n_fine=None, seed=BASE_SEED, data_dir=None, verbose=True):
    """rank correlation of alias mass and entropy with A_R over a temperature grid.

    No asteroid is held out because nothing here is fitted to data: the temperature
    used elsewhere, T* = 2 sigma^2 (mag^2), is analytic, since at T* the profile
    posterior equals the Gaussian likelihood.

    One pass over the short bin. For each N: the shared random cadences
    (03_shared_cadences.parquet) plus named_cadences, scored per asteroid as
      AM   alias mass: 1 - posterior mass in the FALC-correct window (the proxy)
      H    entropy of the same tempered posterior
      A_R  Monte Carlo alias rate from FALC (two-harmonic least-squares period
           search, Harris et al. 1989): the shared counts (03_shared_ar.parquet) for
           the random cadences; the named cadences are scored here with the shared
           trial count and the shared seeds of `seed` (shared_ar.noise_seed), so
           every cadence sees the same noise and phases
    on tau_grid(N, n_temps, n_fine), which contains tau* = 2/(N - p) exactly
    (p = N_RECOVERY_PARAMS recovery-model parameters; abs_T maps tau to T). Each
    scope in `scopes` is the mean over its asteroids of the per-asteroid values. rho
    is the Spearman correlation between a proxy and A_R across the random cadences
    (no bootstrap).

    Writes to data_dir (default DATA_DIR), per scope:
        03_calib_curve_{scope}.csv       n_obs, tau, T, rho_am, rho_h, n_cadences
        03_calib_summary_{scope}.csv     one row per N: rho at tau* and the maximum over tau
        03_calib_scatter_{scope}.parquet n_obs, AM, H, ar, kind, label (at T*)
    and once 03_calib_per_asteroid.parquet: n_obs, label, object_id, AM and H at T*,
    alias_rate and the failure-class counts, per (N, cadence, asteroid).
    Returns the summary rows of all scopes."""
    scopes   = (scopes,) if isinstance(scopes, str) else tuple(scopes)
    d        = Path(data_dir or DATA_DIR)
    recs     = bin_records('short', d)
    ids      = [str(r.object_id) for r in recs]
    members  = {}
    for sc in scopes:
        keep        = {str(r.object_id) for r in bin_records(sc, d)}
        members[sc] = np.array([i for i, o in enumerate(ids) if o in keep])
        if len(members[sc]) < 5:    # a scope this small means the period bins are misconfigured
            raise RuntimeError(f'only {len(members[sc])} asteroids in scope {sc!r}; '
                               'check the period bins in config.py')
    curve = {sc: [] for sc in scopes}; summ = {sc: [] for sc in scopes}; scat = {sc: [] for sc in scopes}
    per = []
    for n in N_OBS_VALUES:
        clock    = timer()
        sh       = shared_ar.matrix(n, ids, d)
        n_rand   = len(sh['obs'])
        n_trials = sh['n_trials']
        named    = named_cadences(n)
        obs      = np.vstack([sh['obs'], np.stack(list(named.values()))])
        taus     = tau_grid(n, n_temps, n_fine)
        T        = abs_T(taus, n)
        ts       = int(np.argmin(np.abs(taus - tau_star(n))))
        assert np.isclose(taus[ts], tau_star(n))
        if verbose:
            item(f'n={n}: {len(obs):,} cadences x {len(recs)} asteroids, {len(taus)} '
                 f'temperatures, {n_trials} trials', progress=True)
        AMa, Ha = proxies(obs, recs, T, progress=verbose and f'n={n} am, h')
        F       = shared_ar.counts(obs[n_rand:], recs, n_trials, shared_ar.noise_seed(seed))
        F       = {k: np.vstack([sh[k], F[k]]) for k in F}
        ARa     = F['alias_rate']
        labels  = [f'rand_{i:04d}' for i in range(n_rand)] + list(named)
        kinds   = ['random'] * n_rand + ['baseline'] * len(named)
        C, A    = ARa.shape
        per.append(pd.DataFrame({
            'n_obs': np.int8(n), 'label': np.repeat(labels, A),
            'object_id': np.tile(ids, C), 'AM': AMa[ts].ravel().astype(np.float32),
            'H': Ha[ts].ravel().astype(np.float32), 'alias_rate': ARa.ravel().astype(np.float32),
            **{k: F[k].ravel().astype(np.int16) for k, _ in shared_ar.CLASSES}}))
        for sc in scopes:
            m     = members[sc]
            am, h = AMa[:, :, m].mean(-1), Ha[:, :, m].mean(-1)
            ar    = ARa[:, m].mean(1)
            arr   = ar[:n_rand]
            r_am  = np.array([spearmanr(am[k, :n_rand], arr)[0] for k in range(len(taus))])
            r_h   = np.array([spearmanr(h[k, :n_rand], arr)[0] for k in range(len(taus))])
            curve[sc] += [{'n_obs': n, 'tau': float(t), 'T': float(tt), 'rho_am': float(a),
                           'rho_h': float(b), 'n_cadences': n_rand}
                          for t, tt, a, b in zip(taus, T, r_am, r_h)]
            ka, kh = int(np.nanargmax(r_am)), int(np.nanargmax(r_h))
            summ[sc].append({'scope': sc, 'n_obs': n, 'tau_star': float(taus[ts]),
                             'T_star': float(T[ts]), 'rho_am_tstar': float(r_am[ts]),
                             'rho_am_max': float(r_am[ka]), 'tau_am_max': float(taus[ka]),
                             'rho_h_tstar': float(r_h[ts]), 'rho_h_max': float(r_h[kh]),
                             'tau_h_max': float(taus[kh]), 'ar_sd': float(arr.std()),
                             'n_cadences': n_rand, 'n_ast': int(len(m)), 'n_trials': n_trials})
            scat[sc] += [{'n_obs': n, 'AM': float(am[ts, i]), 'H': float(h[ts, i]),
                          'ar': float(ar[i]), 'kind': k, 'label': l}
                         for i, (l, k) in enumerate(zip(labels, kinds))]
        if verbose:
            item(f'n={n} done ({clock})', progress=True)
    for sc in scopes:
        pd.DataFrame(curve[sc]).to_csv(d / f'03_calib_curve_{sc}.csv', index=False)
        pd.DataFrame(summ[sc]).to_csv(d / f'03_calib_summary_{sc}.csv', index=False)
        pd.DataFrame(scat[sc]).to_parquet(d / f'03_calib_scatter_{sc}.parquet', index=False)
    pd.concat(per, ignore_index=True).to_parquet(d / '03_calib_per_asteroid.parquet', index=False)
    return pd.concat([pd.DataFrame(summ[sc]) for sc in scopes], ignore_index=True)
