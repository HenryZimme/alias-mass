"""compare FALC with FALC_DTYPE 'float32' against 'float64' on the short-bin corpus.

    python tests/falc_precision.py [--n-cad 24] [--n-trials 100]

FALC is the least-squares Fourier period search (Harris et al. 1989) and A_R its
Monte Carlo alias rate. Random anchored min-gap cadences at N = 8 and 12 exposures,
noise NOISE_SIGMA, the same draws in both precisions (alias_rate_matrix with
keep_best on the CPU GEMM path). Reports per N the fraction of rows (asteroid and
trial) whose recovered fine-grid index differs, the fraction whose failure class
differs, the largest |difference| over cadences of the mean A_R over asteroids,
and for the rows that differ: the float64 energy gap between the two indices
relative to ||y||^2 and how many of them have other float32 coarse peak
candidates. Exit 1 when the class flips exceed CLASS_FLIP_MAX of the rows or the
A_R difference exceeds DAR_MAX.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

CLASS_FLIP_MAX = 1e-4   # of rows
# per cadence; two orders below the binomial standard error of A_R at N_TRIALS trials
DAR_MAX        = 2e-4


def compare(a, b, periods_hr):
    """(index flip fraction, class flip fraction, max |delta mean A_R| per cadence) of two
    alias_rate_matrix results with keep_best on the same cadences and draws."""
    import falc
    from config import N_FREQ_FINE
    ba, bb = np.asarray(a['best'], np.int64), np.asarray(b['best'], np.int64)
    codes  = falc.failure_class_codes(periods_hr, falc.freq_grid(N_FREQ_FINE))
    ai     = np.arange(len(periods_hr))[:, None]
    dar    = np.abs(np.asarray(a['alias_rate']).mean(1) - np.asarray(b['alias_rate']).mean(1)).max()
    return float(np.mean(ba != bb)), float(np.mean(codes[ai, ba] != codes[ai, bb])), float(dar)


def passes(class_flips, dar):
    """whether a comparison meets the acceptance thresholds."""
    return class_flips <= CLASS_FLIP_MAX and dar <= DAR_MAX


def _diagnose(models, periods, cads, n_trials, seeds, b32, b64):
    """float64 energy gaps (relative to ||y||^2) and coarse-candidate changes of the rows that differ."""
    import falc
    from config import NOISE_SIGMA, N_FREQ_FINE
    ff, fc = falc.freq_grid(N_FREQ_FINE), falc.freq_grid()
    gaps, coarse_diff = [], 0
    for c in np.flatnonzero((b32 != b64).any(axis=(1, 2))):
        jd = cads[c:c + 1] / 24.0
        Y  = np.asarray(falc._falc_magnitudes(models, periods, jd, n_trials, NOISE_SIGMA, seeds))[0]
        Y  = Y - Y.mean(-1, keepdims=True)
        a, t = np.nonzero(b32[c] != b64[c])
        y  = Y[a * n_trials + t]
        yy = (y * y).sum(-1)
        U  = falc.range_operator(jd[0], ff)                          # (p, N, Ff)
        e  = lambda j: (np.einsum('mkn,mn->mk', np.moveaxis(U[:, :, j], -1, 0), y) ** 2).sum(-1)
        gaps.append(np.abs(e(b32[c, a, t]) - e(b64[c, a, t])) / yy)
        Uc = falc.range_operator(jd[0], fc)
        pk = [falc.coarse_peaks(((y.astype(dt) @ Uc.astype(dt)) ** 2).sum(0))
              for dt in (np.float32, np.float64)]
        coarse_diff += int(np.sum(np.any(np.sort(pk[0], -1) != np.sort(pk[1], -1), axis=-1)))
    return (np.concatenate(gaps) if gaps else np.zeros(0)), coarse_diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-cad', type=int, default=24)
    ap.add_argument('--n-trials', type=int, default=100)
    args = ap.parse_args()
    sys.path[:0] = [str(ROOT / 'tests' / 'cpu_shim'), str(ROOT / 'lib')]
    import falc
    from cadences import anchored_mingap_cadences
    from config import NOISE_SIGMA, T_BLOCK, MIN_GAP_HR, BASE_SEED
    from corpus import bin_records

    recs    = bin_records('short')
    models  = [r._model for r in recs]
    periods = [r.period for r in recs]
    seeds   = [BASE_SEED + i for i in range(len(recs))]
    rng     = np.random.default_rng(BASE_SEED)
    ok      = True
    print(f'FALC precision: {len(recs)} short-bin asteroids, {args.n_cad} cadences x '
          f'{args.n_trials} trials per N, sigma = {NOISE_SIGMA} mag, '
          f'tie margin {falc.falc_tie_tol(12):.2e} ||y||^2 at N = 12')
    print(f"{'N':>3} {'rows':>9} {'index flips':>12} {'class flips':>12} {'max |dA_R|':>11} "
          f"{'f32 A_R':>8} {'gap median':>11} {'gap max':>9} {'coarse diff':>11}")
    for n in (8, 12):
        cads = anchored_mingap_cadences(n, args.n_cad, T_BLOCK, MIN_GAP_HR, rng)
        res  = {}
        for dt in ('float64', 'float32'):
            falc.FALC_DTYPE = dt
            res[dt] = falc.alias_rate_matrix(models, periods, cads, args.n_trials, NOISE_SIGMA, seeds,
                                             fused=False, keep_best=True)
        idx, cls, dar = compare(res['float32'], res['float64'], periods)
        gaps, cdiff   = _diagnose(models, periods, cads, args.n_trials, seeds,
                                  res['float32']['best'], res['float64']['best'])
        rows = cads.shape[0] * len(recs) * args.n_trials
        ok  &= passes(cls, dar)
        print(f'{n:>3} {rows:>9,} {idx:>12.2e} {cls:>12.2e} {dar:>11.2e} '
              f"{res['float32']['alias_rate'].mean():>8.4f} "
              f"{(np.median(gaps) if len(gaps) else 0):>11.2e} {(gaps.max() if len(gaps) else 0):>9.2e} {cdiff:>11d}")
    print(f'FALC precision: {"passed" if ok else "FAILED"} (class flips <= {CLASS_FLIP_MAX:g} of rows, '
          f'max |dA_R| <= {DAR_MAX:g})')
    return 0 if ok else 1


if __name__ == '__main__':
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    sys.exit(main())
