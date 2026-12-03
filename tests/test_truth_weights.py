"""Tests that the truth fit and the A4 significance refit weight points by the same rule.

Also checks that the refit's errors agree whether it is weighted or not, and
that it recovers an injected A4. The last test reads the production data/
checkpoints and runs on the whole corpus; it is skipped when they are absent.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests' / 'cpu_shim'), str(ROOT / 'lib')]

import fourier
import signal_limit as sl


@pytest.mark.parametrize('err,weighted', [([0.01, 0.02], True), ([0.01, 0.0], False),
                                          ([0.01, np.nan], False), ([0.01, -1], False),
                                          (None, False)])
def test_fit_sigma(err, weighted):
    assert (fourier.fit_sigma(err) is not None) == weighted


def _lightcurve(seed, sigma=0.01, period=6.0, a4=0.03):
    rng = np.random.default_rng(seed)
    jd = np.sort(np.concatenate([2459000 + k + rng.uniform(0, 0.3, 120) for k in range(3)]))
    phi = (jd % (period / 24)) / (period / 24)
    y = (0.3 * np.cos(2 * np.pi * phi) + a4 * np.cos(8 * np.pi * phi + 0.4)
         + np.repeat([0.0, 0.05, -0.02], 120)[np.argsort(np.argsort(jd))]
         + rng.normal(0, sigma, len(jd)))
    return jd, y, np.full(len(jd), sigma), period


def test_unweighted_errors_match_weighted():
    ratios = []
    for seed in range(20):
        jd, y, e, P = _lightcurve(seed)
        w = sl._a4_fit(jd, y, e, P)
        e0 = e.copy(); e0[0] = 0.0
        u = sl._a4_fit(jd, y, e0, P)
        assert w['weighted'] and not u['weighted']
        ratios.append(u['A4_err'] / w['A4_err'])
    # unit weights with a variance scale reproduce sigma-weighted errors when sigma is
    # constant; the weighted fit floors reduced chi2 at 1, so ratios sit at or just under 1
    assert 0.85 < np.median(ratios) <= 1.02


def test_recovers_injected_a4():
    z = [sl._a4_fit(*_lightcurve(s, a4=0.03))['z_A4'] for s in range(20)]
    z0 = [sl._a4_fit(*_lightcurve(s, a4=0.0))['z_A4'] for s in range(20)]
    assert np.median(z) > 10 and np.median(z0) < 2.5


@pytest.mark.skipif(not (ROOT / 'data' / '02_fourier_models.parquet').exists(),
                    reason='needs the corpus checkpoints')
def test_refit_amplitudes_equal_truth_models():
    a4 = sl.a4_significance(data_dir=ROOT / 'data')
    m = pd.read_parquet(ROOT / 'data' / '02_fourier_models.parquet').set_index('object_id')
    j = a4.join(m[['A1', 'A4']], on='object_id', rsuffix='_truth')
    rel = np.maximum(abs(j.A1 / j.A1_truth - 1), abs(j.A4 / j.A4_truth - 1))
    assert len(j) and rel.max() < 1e-9, f'max relative difference {rel.max():.2e}'
