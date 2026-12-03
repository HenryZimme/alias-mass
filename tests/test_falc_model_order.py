"""Tests the model orders read from config: the FALC recovery design at FALC_N_HARMONICS = 1, 2
and 3 against direct least squares, the truth-fit order of gates, tau* = 2/(N - p), and
the coarse-only FALC of the proxy benchmark against the coarse RSS argmin with the default
coarse-to-fine path untouched.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests' / 'cpu_shim'), str(ROOT / 'lib')]
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import falc
import calibration as cal
import config
import gates


def _lstsq_rss(jd, y, f, H):
    cols = [np.ones_like(jd)]
    for h in range(1, H + 1):
        cols += [np.cos(2 * np.pi * h * f * jd), np.sin(2 * np.pi * h * f * jd)]
    D = np.column_stack(cols)
    r = y - D @ np.linalg.lstsq(D, y, rcond=None)[0]
    return r @ r


@pytest.mark.parametrize('H', [1, 2, 3])
def test_range_rss_matches_direct_least_squares(H, monkeypatch):
    monkeypatch.setattr(config, 'FALC_N_HARMONICS', H)
    rng = np.random.default_rng(H)
    jd  = np.sort(rng.uniform(0, 8, 14)) / 24
    fr  = np.linspace(1.2, 10.9, 37)
    Y   = rng.normal(0, 0.1, (4, len(jd)))
    U   = falc.range_operator(jd, fr)
    assert U.shape == (2 * H + 1, len(jd), len(fr)) and falc.falc_n_params() == 2 * H + 1
    ref = np.array([[_lstsq_rss(jd, y, f, H) for f in fr] for y in Y])
    np.testing.assert_allclose(falc.range_rss(U, Y), ref, rtol=0, atol=1e-12)


def test_explicit_harmonics_override_the_config():
    jd = np.linspace(0, 8, 12) / 24
    assert falc.range_operator(jd, [2.0, 3.0], n_harmonics=3).shape == (7, 12, 2)
    assert falc.range_operator(jd, [2.0, 3.0]).shape[0] == falc.falc_n_params() == 5


def test_recovery_parameter_count_follows_the_harmonics():
    assert cal.N_RECOVERY_PARAMS == 2 * config.FALC_N_HARMONICS + 1
    assert cal.tau_star(12) == pytest.approx(2.0 / (12 - cal.N_RECOVERY_PARAMS))


def test_truth_fit_order_reads_config(monkeypatch):
    from alcdef import ALCDEFRecord
    import pandas as pd
    rng = np.random.default_rng(0)
    jd  = np.sort(rng.uniform(0, 1.5, 300))
    rec = ALCDEFRecord(object_number='1', period=5.0)
    rec.data = pd.DataFrame({'jd': jd, 'mag': 0.2 * np.sin(2 * np.pi * jd * 24 / 5.0),
                             'magerr': np.full(len(jd), 0.01)})
    assert gates._fourier_on_record(rec).n_terms == config.cfg.fourier_n_terms
    monkeypatch.setattr(config.cfg, 'fourier_n_terms', 3)
    assert gates._fourier_on_record(rec).n_terms == 3


def test_coarse_only_falc_is_the_coarse_rss_argmin():
    rng = np.random.default_rng(7)
    jd  = np.sort(np.c_[np.zeros(2), rng.uniform(0.2, 7.8, (2, 8)), np.full(2, 8.0)], axis=1) / 24
    P   = rng.uniform(2.2, 8, (1, 300, 1)) / 24
    Y   = 0.25 * np.sin(2 * np.pi * jd[:, None, :] / P) + rng.normal(0, 0.04, (2, 300, 10))
    fc  = falc.freq_grid()
    freqs, best = falc.falc_argmin(Y, jd, refine=False)
    np.testing.assert_array_equal(freqs, fc)
    for c in range(2):
        ref = np.argmin(falc.range_rss(falc.range_operator(jd[c], fc), Y[c]), axis=1)
        np.testing.assert_array_equal(best[c], ref)
    ff, fine = falc.falc_argmin(Y, jd)
    assert len(ff) == config.N_FREQ_FINE and fine.max() >= len(fc)


def test_refine_defaults_to_the_coarse_to_fine_falc():
    import inspect
    for f in (falc.falc_argmin, falc.alias_rate_matrix):
        assert inspect.signature(f).parameters['refine'].default is True
    m   = {'coeffs': np.array([15., .15, .05, .04, .02, .01, 0., 0., 0.]), 'n_terms': 4}
    t   = np.linspace(0, 8, 10)[None]
    a   = falc.alias_rate_matrix([m], [5.0], t, 50, 0.04, [3], keep_best=True)
    b   = falc.alias_rate_matrix([m], [5.0], t, 50, 0.04, [3], keep_best=True, refine=True)
    c   = falc.alias_rate_matrix([m], [5.0], t, 50, 0.04, [3], keep_best=True, refine=False)
    np.testing.assert_array_equal(a['best'], b['best'])
    assert c['best'].max() < config.N_FREQ_GRID
