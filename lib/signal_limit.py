"""Diagnoses what limits period recovery when cadence design cannot help: noise, cadence or the truth model.

The noise sweep scores a fixed cadence panel on every asteroid of a bin, and each
cross-validated design on its own held-out fold, at a grid of noise levels sigma
(mag), with a random rotation phase per trial (a fixed phase is available through
random_phases). A cadence-limited alias responds to the panel, a noise-limited one
to sigma, a model-limited one to neither. Recoveries use FALC (two-harmonic
least-squares period search, Harris et al. 1989), classified by
falc.failure_classes. Results are split into the sub-bands P < P_SPLIT_HR and
P >= P_SPLIT_HR: FALC searches down to p_min and P_SPLIT_HR = 2 p_min, so below it the
P/2 answer is outside the search range.

The harmonic test relates the P/2 failure rate of the uniform cadence to
A1^2 - A4^2 of the truth model. FALC fits two harmonics, so a trial at 2f spans
the truth's 2nd and 4th harmonics and one at f spans the 1st and 2nd; P/2 is
favoured, even without noise, when A4 > A1. a4_significance refits the photometry
to check that the 4th harmonic is signal, not fit noise.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import cfg, DATA_DIR, T_BLOCK, MIN_GAP_HR
from fourier import fourier_design, fourier_mags, fit_sigma
from falc import falc_argmin, failure_classes
from cadences import anchored_mingap_cadences, make_log, make_chebyshev
from corpus import bin_records, P_SPLIT_HR
from heldout import fold_winners
from console import item, bar, postfix
from config import SEED_ASTEROID_STRIDE


def _panel(n, rng, extra=None, n_random=20):
    """fixed cadences for n exposures: uniform, log, chebyshev, any extra, and n_random
    anchored min-gap random cadences labelled rand00, rand01, ..."""
    cads = {'uniform': np.linspace(0.0, T_BLOCK, n), 'log': make_log(n),
            'chebyshev': make_chebyshev(n)}
    cads.update(extra or {})
    for i, t in enumerate(anchored_mingap_cadences(n, n_random, T_BLOCK, MIN_GAP_HR, rng)):
        cads[f'rand{i:02d}'] = t
    return cads


def _mags(models, periods, t_hr, n_trials, sigma, random_phase, seeds):
    """synthetic magnitudes, shape (n_asteroids * n_trials, N), from each truth model
    at times t_hr (h) plus Gaussian noise sigma (mag); asteroid a draws from seeds[a].

    random_phase adds a uniform rotation-phase offset per trial; without it every
    trial sees the same phases.
    """
    jd = np.asarray(t_hr, float) / 24.0
    N  = len(jd)
    Y  = np.empty((len(models) * n_trials, N))
    for a, (m, p, sd) in enumerate(zip(models, periods, seeds)):
        r   = np.random.default_rng(sd)
        pd_ = p / 24.0
        if random_phase:
            off   = r.uniform(0.0, pd_, (n_trials, 1))
            phi   = ((jd[None, :] + off) % pd_) / pd_
            clean = fourier_mags(phi, m['coeffs'], m['n_terms'])
        else:
            phi   = (jd % pd_) / pd_
            clean = np.broadcast_to(fourier_mags(phi, m['coeffs'], m['n_terms']), (n_trials, N))
        Y[a * n_trials:(a + 1) * n_trials] = clean + r.normal(0.0, sigma, (n_trials, N))
    return Y


def sigma_grid():
    """noise levels of the sweep in mag: 2**k for k on cfg.SIGNAL_LOG2_SIGMA (start, stop,
    step), plus cfg.NOISE_SIGMA."""
    a, b, s = cfg.SIGNAL_LOG2_SIGMA
    return np.unique(np.r_[2.0 ** np.arange(a, b + 0.5 * s, s), cfg.NOISE_SIGMA])


def _counts(recs, seeds, t, n_trials, sigma, rp):
    """per-asteroid FALC (failures, 1-day failures, P/2 failures) over n_trials at
    cadence t (h) and noise sigma (mag)."""
    models, per = [r._model for r in recs], np.array([r.period for r in recs])
    freqs, best = falc_argmin(_mags(models, per, t, n_trials, sigma, rp, seeds)[None],
                              (np.asarray(t, float) / 24.0)[None])
    prec  = (24.0 / freqs[best[0]]).reshape(len(recs), n_trials)
    ptrue = per[:, None]
    correct, oneday, half = failure_classes(prec, ptrue)
    return (~correct).sum(1), oneday.sum(1), half.sum(1)


def noise_sweep(n_obs_values=(8, 12), sigmas=None, n_trials=None, period_bin='short',
                seed=7000, data_dir=None, random_phases=(True,), verbose=True):
    """per-asteroid FALC failure counts at each noise level.

    The panel cadences are scored on every asteroid of the bin, and each
    cross-validated design (the selected cadence of a replicate run, from
    07_crossfit_{bin}) on its own held-out fold only. Asteroid j of the bin is seeded
    seed + 1000 j for every cadence, so a design and the panel see the same draws on
    an asteroid. sigmas default to sigma_grid(). Returns one row per (cadence, fold,
    rep, sigma, random_phase, asteroid) with counts n_fail, n_oneday and n_half;
    summarize_noise turns it into sub-band means.
    """
    n_trials = cfg.SIGNAL_N_TRIALS if n_trials is None else n_trials
    import folds as fo
    sigmas = sigma_grid() if sigmas is None else sigmas
    d      = Path(data_dir or DATA_DIR)
    recs   = bin_records(period_bin, d)
    pos    = {r.object_id: j for j, r in enumerate(recs)}
    fl     = fo.load(recs, d)
    wins   = fold_winners(period_bin, d) if (d / f'07_crossfit_{period_bin}.parquet').exists() else {}
    panels = {n: _panel(n, np.random.default_rng(100 + n)) for n in n_obs_values}   # same panel every run
    jobs   = [(n, name, -1, -1, t, recs) for n, c in panels.items() for name, t in c.items()]
    jobs  += [(n, 'design', f, rep, t, fl[f]) for n in n_obs_values for f, rep, t in wins.get(n, [])]
    if verbose:
        item(f'{len(recs)} {period_bin}-bin asteroids x {n_trials} trials, {len(sigmas)} noise levels, '
             f'{len(jobs)} cadence-fold jobs', progress=True)
    pb   = bar(total=len(jobs) * len(sigmas) * len(random_phases), desc='noise sweep', unit='pt',
               disable=not verbose)
    rows = []
    for n, name, f, rep, t, rs in jobs:
        postfix(pb, f'n={n} {name}' + (f' fold {f} rep {rep}' if f >= 0 else ''))
        seeds = [seed + SEED_ASTEROID_STRIDE * pos[r.object_id] for r in rs]
        for sigma in sigmas:
            for rp in random_phases:
                nf, n1, nh = _counts(rs, seeds, t, n_trials, sigma, rp)
                rows.append(pd.DataFrame({
                    'n_obs': n, 'cadence': name, 'fold': f, 'rep': rep, 'sigma': sigma,
                    'random_phase': rp, 'object_id': [str(r.object_id) for r in rs],
                    'period_hr': [r.period for r in rs], 'n_fail': nf.astype(np.int16),
                    'n_oneday': n1.astype(np.int16), 'n_half': nh.astype(np.int16),
                    'n_trials': n_trials, 'seed': seeds}))
                pb.update(1)
    pb.close()
    return pd.concat(rows, ignore_index=True)


def summarize_noise(per, seed=7000, n_boot=None):
    """sub-band mean failure rate (alias_rate) per (n_obs, cadence, sigma, random_phase).

    The design's per-asteroid rate is the mean over replicate designs, each scored
    on that asteroid's held-out fold. alias_lo and alias_hi are a 95% interval from
    n_boot asteroid resamples; half_share and oneday_share are the fractions of
    failures in each class.
    """
    n_boot = cfg.SIGNAL_N_BOOT if n_boot is None else n_boot
    per  = per.assign(rate=per.n_fail / per.n_trials)
    keys = ['n_obs', 'cadence', 'sigma', 'random_phase', 'object_id']
    a    = per.groupby(keys).agg(rate=('rate', 'mean'), n_fail=('n_fail', 'sum'),
                                 n_oneday=('n_oneday', 'sum'), n_half=('n_half', 'sum'),
                                 period_hr=('period_hr', 'first')).reset_index()
    rows = []
    for key, g in a.groupby(keys[:-1]):
        for band, m in ((f'P<{P_SPLIT_HR}', g.period_hr < P_SPLIT_HR), (f'P>={P_SPLIT_HR}', g.period_hr >= P_SPLIT_HR)):
            x  = g[m].rate.to_numpy()
            bs = x[np.random.default_rng(seed).integers(0, len(x), (n_boot, len(x)))].mean(1)
            nf = max(int(g[m].n_fail.sum()), 1)
            rows.append({**dict(zip(keys[:-1], key)), 'band': band, 'n_ast': len(x),
                         'alias_rate': float(x.mean()),
                         'alias_lo': float(np.percentile(bs, 2.5)),
                         'alias_hi': float(np.percentile(bs, 97.5)),
                         'half_share': float(g[m].n_half.sum() / nf),
                         'oneday_share': float(g[m].n_oneday.sum() / nf)})
    return pd.DataFrame(rows)


def fit_breakpoint(df):
    """per (n_obs, cadence, band): fit A_R(s) = a + (b - a) / (1 + exp(-(s - s0) / w))
    in s = log2 sigma. a is the alias-limited floor; s0 is where noise takes over
    (half-way to b); sigma_10 = 2**(s0 - w ln 9) is where A_R has risen 10% of the
    way from the floor. Here A_R (Monte Carlo alias rate) is the alias_rate column of
    summarize_noise. If curve_fit does not converge (RuntimeError) the fit is
    reported and kept with fit_ok False; other errors propagate."""
    from scipy.optimize import curve_fit

    def f(s, a, b, s0, w):
        return a + (b - a) / (1.0 + np.exp(-(s - s0) / w))
    out = []
    for key, g in df.groupby(['n_obs', 'cadence', 'band']):
        g    = g.sort_values('sigma')
        s, y = np.log2(g.sigma.to_numpy()), g.alias_rate.to_numpy()
        # a, b are rates in [0, 1]; s0 may lie up to 4 octaves outside the sampled
        # sigma range; w is in log2 sigma units
        try:
            p, cov = curve_fit(f, s, y, p0=[y.min(), max(y.max(), y.min() + 0.05), s.mean(), 0.7],
                               bounds=([0, 0, s.min() - 4, 0.05], [1, 1, s.max() + 4, 5]), maxfev=20000)
            err, ok = np.sqrt(np.diag(cov)), True
        except RuntimeError as e:
            item(f'breakpoint fit failed for n={key[0]} {key[1]} {key[2]}: {e}', progress=True)
            p, err, ok = [np.nan] * 4, [np.nan] * 4, False
        out.append(dict(zip(['n_obs', 'cadence', 'band'], key), floor=p[0], ceiling=p[1],
                        log2_sigma_mid=p[2], log2_sigma_mid_err=err[2], width=p[3],
                        sigma_10=2.0 ** (p[2] - p[3] * np.log(9.0)),
                        rms=float(np.sqrt(np.mean((f(s, *p) - y) ** 2))), fit_ok=ok))
    return pd.DataFrame(out)



def _harmonic_amps(coeffs):
    """harmonic amplitudes A_k, shape (n, K), from coefficient rows [a0, a1, b1, a2, b2, ...]."""
    C = np.asarray(coeffs)
    K = (C.shape[1] - 1) // 2
    return np.stack([np.hypot(C[:, 2 * k - 1], C[:, 2 * k]) for k in range(1, K + 1)], 1)


def harmonic_test(crossfit_path=None, n_obs=None, period_bin='short', data_dir=None):
    """Spearman correlation of the uniform cadence's P/2 failure rate with A1^2 - A4^2.

    Uses the held-out cross-validation rows (every asteroid with P >= P_SPLIT_HR in the
    bin, each scored once out of sample). n_obs: one N, or the mean over all N
    (default). Returns (per-asteroid frame, dict with n, rho, p, rate_A4_gt_A1 and
    rate_A1_gt_A4); p2_rate_uniform is the P/2 failure rate.
    """
    from scipy.stats import spearmanr
    d  = Path(data_dir or DATA_DIR)
    cf = pd.read_parquet(crossfit_path or d / f'07_crossfit_{period_bin}.parquet')
    u  = cf[(cf.split == 'heldout') & (cf.role == 'uniform') & (cf.period_hr >= P_SPLIT_HR)]
    if n_obs is not None:
        u = u[u.n_obs == n_obs]
    rate = (u.halfperiod / u.n_trials).groupby(u.object_id).mean().rename('p2_rate_uniform')
    recs = [r for r in bin_records(period_bin, d) if r.period >= P_SPLIT_HR]
    A    = _harmonic_amps(np.stack([r._model['coeffs'] for r in recs]))
    df = pd.DataFrame({'object_id': [r.object_id for r in recs],
                       'period_hr': [r.period for r in recs],
                       'A1': A[:, 0], 'A2': A[:, 1], 'A3': A[:, 2], 'A4': A[:, 3]})
    df = df.merge(rate, left_on='object_id', right_index=True, how='inner')
    df['A1sq_minus_A4sq'] = df.A1 ** 2 - df.A4 ** 2
    rho, p = spearmanr(df.p2_rate_uniform, df.A1sq_minus_A4sq)
    return df, {'n': len(df), 'rho': float(rho), 'p': float(p),
                'rate_A4_gt_A1': float(df[df.A4 > df.A1].p2_rate_uniform.mean()),
                'rate_A1_gt_A4': float(df[df.A1 >= df.A4].p2_rate_uniform.mean())}


def _a4_fit(jd, y, magerr, period_hr, night_gap_days=None):
    """4-harmonic fit with per-night zero points and 1/sigma weights, with covariance.

    A separate fit from fourier.fit_fourier because that returns no covariance.
    Returns A1, A4 with errors, z_A4, p_A4 (test of (a4, b4) = 0) and z_A4_minus_A1.
    """
    night_gap_days = cfg.night_gap_days if night_gap_days is None else night_gap_days
    s        = fit_sigma(magerr)
    weighted = s is not None
    if not weighted:
        s = np.ones(len(y))
    phi = (jd % (period_hr / 24.0)) / (period_hr / 24.0)
    A   = fourier_design(phi, 4)
    o = np.argsort(jd); nid = np.zeros(len(jd), int)
    for i, b in enumerate(np.where(np.diff(jd[o]) > night_gap_days)[0] + 1):
        nid[o[b:]] = i + 1
    ref = np.bincount(nid).argmax()
    ind = [(nid == n).astype(float) for n in range(nid.max() + 1) if n != ref]
    if ind:
        A = np.column_stack([A] + ind)
    Aw, yw = A / s[:, None], y / s
    c, *_  = np.linalg.lstsq(Aw, yw, rcond=None)
    res    = yw - Aw @ c
    chi2r  = res @ res / (len(y) - A.shape[1])
    # weighted: reduced chi2 floored at 1, so errors never shrink below magerr;
    # unweighted: chi2r is the residual variance in mag^2
    cov    = np.linalg.pinv(Aw.T @ Aw) * (max(chi2r, 1.0) if weighted else chi2r)

    def amp(k):
        i, j = 2 * k - 1, 2 * k
        a    = float(np.hypot(c[i], c[j]))
        gv   = np.array([c[i], c[j]]) / max(a, 1e-12)   # avoids 0/0 at zero amplitude
        return a, float(np.sqrt(gv @ cov[np.ix_([i, j], [i, j])] @ gv))
    (a1, e1), (a4, e4) = amp(1), amp(4)
    # (a4, b4) = 0 is two constraints: q ~ chi2(2) under it, so p = exp(-q/2). z_A4 = A4/sigma
    # is a positive amplitude over its error, biased above 0 when there is no 4th harmonic
    c4 = c[7:9]; q4 = float(c4 @ np.linalg.pinv(cov[7:9, 7:9]) @ c4)
    return {'n_points': len(y), 'weighted': weighted, 'A1': a1, 'A4': a4,
            'A1_err': e1, 'A4_err': e4, 'z_A4': a4 / e4, 'p_A4': float(np.exp(-0.5 * q4)),
            'z_A4_minus_A1': (a4 - a1) / float(np.hypot(e1, e4))}


def a4_significance(period_bin='short', data_dir=None, night_gap_days=None):
    """_a4_fit on the merged photometry of every asteroid with P >= P_SPLIT_HR in the bin.

    Reads 02_filtered_phot.parquet; asteroids with fewer than 50 points are skipped.
    Returns one row per asteroid: object_id, period_hr, n_points, weighted, A1, A4,
    A1_err, A4_err, z_A4, p_A4, z_A4_minus_A1.
    """
    night_gap_days = cfg.night_gap_days if night_gap_days is None else night_gap_days
    d    = Path(data_dir or DATA_DIR)
    ph   = pd.read_parquet(d / '02_filtered_phot.parquet')
    recs = [r for r in bin_records(period_bin, d) if r.period >= P_SPLIT_HR]
    rows = []
    for r in recs:
        g = ph[ph.object_id == r.object_id]
        if len(g) < 50:
            continue
        rows.append({'object_id': r.object_id, 'period_hr': r.period,
                     **_a4_fit(g.jd.to_numpy(), g.mag.to_numpy(), g.magerr.to_numpy(),
                               r.period, night_gap_days)})
    return pd.DataFrame(rows)
