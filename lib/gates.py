"""Applies the quality gates to merged asteroid light curves during corpus construction.

Each gate returns (passed, reason); thresholds come from config.cfg unless passed.
_fourier_on_record fits the Fourier truth model with per-night zero points and
cfg.fourier_n_terms harmonics, for the gates and for the truth models exported to
02_fourier_models.parquet for alias-rate scoring. run_gates evaluates all five
gates; gate_values records every measured value, so callers choose which failure
to log.
"""
import numpy as np

import config
from alcdef import ALCDEFRecord
from fourier import fit_fourier, fit_sigma, phase_fold
from console import item

# exception text of the last failed truth fit per object, for gate_values; module-level,
# so it persists across calls until a later successful fit of that object removes it
FIT_ERRORS: dict = {}

def _fourier_on_record(rec: ALCDEFRecord, n_terms=None):
    """Fourier fit of the merged light curve at rec.period; FourierFit, or None on failure.

    n_terms defaults to cfg.fourier_n_terms, read at call time.
    Per-night zero points are fitted together with the Fourier terms, with nights
    clustered on jd. A failed fit is recorded in FIT_ERRORS and printed.
    """
    if rec.data.empty or rec.period is None:
        return None
    jd    = rec.data['jd'].values
    mag   = rec.data['mag'].values
    err   = rec.data['magerr'].values
    phi   = phase_fold(jd, rec.period)
    sigma = fit_sigma(err)
    try:
        ff = fit_fourier(phi, mag, n_terms=_c().fourier_n_terms if n_terms is None else n_terms,
                         sigma=sigma, jd=jd)
    except Exception as e:
        FIT_ERRORS[rec.object_id] = f'{type(e).__name__}: {e}'
        item(f'{rec.object_id}: truth fit failed ({FIT_ERRORS[rec.object_id]})', progress=True)
        return None
    FIT_ERRORS.pop(rec.object_id, None)
    return ff


def _c():
    # read at call time so a replaced config.cfg takes effect
    return config.cfg


def _coverage(rec):
    phi = phase_fold(rec.data['jd'].values, rec.period)
    n_bins_expected = max(1, int(rec.period / 24.0 / (15.0 / 1440.0)))   # 15-min bins per period
    n_bins_expected = min(n_bins_expected, 200)   # cap; not reached for periods up to 50 h
    bin_idx         = np.floor(phi * n_bins_expected).astype(int)
    return len(np.unique(bin_idx)) / n_bins_expected


def _amp_ratio(rec, fourier_fit):
    if rec.amplitude is None or rec.amplitude <= 0:
        return None
    return fourier_fit.amplitude / rec.amplitude


def _scatter_frac(fourier_fit, floor):
    return fourier_fit.rms / max(fourier_fit.amplitude, floor)


def _baseline_d(rec):
    jd = rec.data['jd'].values
    return float(jd[-1] - jd[0])


def gate_n_points(rec: ALCDEFRecord, min_pts: int | None = None) -> tuple[bool, str]:
    """gate 1 (gates are numbered in GATES order): minimum merged photometric points."""
    min_pts = _c().gate_min_points if min_pts is None else min_pts
    if rec.n_points < min_pts:
        return False, f'n_points={rec.n_points} < {min_pts}'
    return True, ''


def gate_phase_coverage(
    rec: ALCDEFRecord, min_coverage: float | None = None
) -> tuple[bool, str]:
    """gate 2: fraction of the period covered by data.

    Computed as the number of occupied phase bins of 15 min divided by the number
    of such bins per period.
    """
    min_coverage = _c().gate_min_coverage if min_coverage is None else min_coverage
    if rec.data.empty or rec.period is None:
        return False, 'period or data missing'
    coverage = _coverage(rec)
    if coverage < min_coverage:
        return False, f'phase_coverage={coverage:.2f} < {min_coverage}'
    return True, ''


def gate_amplitude_consistency(
    rec: ALCDEFRecord,
    fourier_fit,
    factor: float | None = None,
) -> tuple[bool, str]:
    """gate 3: truth-fit amplitude within a factor `factor` of the LCDB amplitude, both ways.

    Flags merged data inconsistent with the LCDB amplitude (e.g. mixed apparitions,
    misidentified object). Fails if the fit failed; passes if the LCDB amplitude is
    missing or not positive.
    """
    factor = _c().gate_amp_factor if factor is None else factor
    if fourier_fit is None:
        return False, 'fourier fit failed'
    ratio = _amp_ratio(rec, fourier_fit)
    if ratio is None:
        return True, ''
    if ratio > factor or ratio < 1.0 / factor:
        return False, (f'amp_ratio={ratio:.2f} (fit={fourier_fit.amplitude:.3f}, '
                       f'lcdb={rec.amplitude:.3f})')
    return True, ''


def gate_scatter(
    rec: ALCDEFRecord,
    fourier_fit,
    max_scatter_frac: float | None = None,
) -> tuple[bool, str]:
    """gate 4: rms / max(amplitude, cfg.gate_scatter_amp_floor) <= max_scatter_frac.

    rms and amplitude (mag) are those of the truth fit; fails if the fit failed.
    """
    max_scatter_frac = _c().gate_max_scatter_frac if max_scatter_frac is None else max_scatter_frac
    if fourier_fit is None:
        return False, 'fourier fit failed'
    scatter_frac = _scatter_frac(fourier_fit, _c().gate_scatter_amp_floor)
    if scatter_frac > max_scatter_frac:
        return False, f'scatter_frac={scatter_frac:.2f} > {max_scatter_frac}'
    return True, ''


def gate_points_per_period(
    rec: ALCDEFRecord, min_pts_per_cycle: float | None = None
) -> tuple[bool, str]:
    """gate 5: the time baseline is at least one period, and the mean number of points
    per period (n_points * period / baseline) is at least min_pts_per_cycle."""
    min_pts_per_cycle = _c().gate_min_pts_per_cycle if min_pts_per_cycle is None else min_pts_per_cycle
    if rec.data.empty or rec.period is None:
        return False, 'period or data missing'
    baseline = _baseline_d(rec)
    period_d = rec.period / 24.0
    if baseline < period_d:
        return False, f'baseline {baseline:.1f}d < period {period_d:.2f}d'
    pts_per_cycle = rec.n_points * period_d / baseline
    if pts_per_cycle < min_pts_per_cycle:
        return False, f'pts_per_cycle={pts_per_cycle:.1f} < {min_pts_per_cycle}'
    return True, ''


GATES = ('gate_n_points', 'gate_phase_coverage', 'gate_amplitude_consistency',
         'gate_scatter', 'gate_points_per_period')


def run_gates(rec: ALCDEFRecord, ff) -> list[tuple[str, tuple[bool, str]]]:
    """(gate name, (passed, reason)) for all five gates in GATES order, with the cfg
    thresholds and ff the record's truth fit (or None)."""
    c = _c()
    return [
        ('gate_n_points',              gate_n_points(rec, c.gate_min_points)),
        ('gate_phase_coverage',        gate_phase_coverage(rec, c.gate_min_coverage)),
        ('gate_amplitude_consistency', gate_amplitude_consistency(rec, ff, c.gate_amp_factor)),
        ('gate_scatter',               gate_scatter(rec, ff, c.gate_max_scatter_frac)),
        ('gate_points_per_period',     gate_points_per_period(rec, c.gate_min_pts_per_cycle)),
    ]


def gate_values(rec: ALCDEFRecord, ff, checks=None) -> dict:
    """one row: every gate's measured value, threshold and verdict, so the number of
    records passing any threshold can be recomputed from 01_gate_values.parquet alone.

    checks defaults to run_gates(rec, ff). first_failed is the first failing gate in
    GATES order, '' if all pass.
    """
    c = _c()
    checks = dict(run_gates(rec, ff) if checks is None else checks)
    has = not rec.data.empty and rec.period is not None
    base = _baseline_d(rec) if has else np.nan
    ratio = _amp_ratio(rec, ff) if ff is not None else None
    row = {
        'object_id': rec.object_id, 'period_hr': rec.period, 'lcdb_amp': rec.amplitude,
        'n_points': rec.n_points, 'n_points_min': c.gate_min_points,
        'phase_coverage': _coverage(rec) if has else np.nan,
        'phase_coverage_min': c.gate_min_coverage,
        'fit_ok': ff is not None,
        'fit_error': FIT_ERRORS.get(rec.object_id, '') or ('' if has else 'no data or period'),
        'fit_amp': ff.amplitude if ff is not None else np.nan,
        'fit_rms': ff.rms if ff is not None else np.nan,
        'amp_ratio': np.nan if ratio is None else ratio, 'amp_factor': c.gate_amp_factor,
        'scatter_frac': (_scatter_frac(ff, c.gate_scatter_amp_floor)
                         if ff is not None else np.nan),
        'scatter_frac_max': c.gate_max_scatter_frac,
        'scatter_amp_floor': c.gate_scatter_amp_floor,
        'baseline_d': base,
        'pts_per_cycle': (rec.n_points * rec.period / 24.0 / base
                          if has and base >= rec.period / 24.0 else np.nan),
        'pts_per_cycle_min': c.gate_min_pts_per_cycle,
    }
    for g in GATES:
        row[g[5:] + '_ok'] = bool(checks[g][0])   # strip the 'gate_' prefix
    row['first_failed'] = next((g for g in GATES if not checks[g][0]), '')
    return row
