"""Tests that the memory, chunking and cache settings change speed, not results, and that the FALC kernel caches follow FALC_N_PEAKS."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'cpu_shim'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))

import alias_mass
import cmaes
import falc

MODEL   = {'coeffs': np.array([15., .15, .05, .04, .02, .01, 0., 0., 0.]), 'n_terms': 4}
MODELS  = [MODEL, MODEL, MODEL, MODEL]
PERIODS = [2.7, 4.1, 5.5, 7.3]
CADS    = np.stack([np.linspace(0.0, 8.0, 10), np.r_[0.0, np.sort(np.random.default_rng(1).uniform(0.3, 7.7, 8)), 8.0]])


def _matrix(**kw):
    return falc.alias_rate_matrix(MODELS, PERIODS, CADS, n_trials=40, sigma=0.04, seeds=[0, 1, 2, 3],
                                fused=False, **kw)


def test_falc_row_chunking_leaves_alias_rates_unchanged(monkeypatch):
    ref = _matrix()
    monkeypatch.setattr(falc, 'FALC_MEM_BUDGET', 1 << 14)
    got = _matrix()
    for k in ref:
        np.testing.assert_array_equal(np.asarray(got[k]), np.asarray(ref[k]))


def test_cadence_chunking_leaves_alias_rates_unchanged():
    ref, got = _matrix(), _matrix(cad_chunk=1)
    for k in ref:
        np.testing.assert_array_equal(np.asarray(got[k]), np.asarray(ref[k]))


def test_draw_cache_size_leaves_alias_rates_unchanged(monkeypatch):
    ref = _matrix()
    monkeypatch.setattr(falc, '_DRAW_CACHE_SIZE', 1)
    falc._DRAW_CACHE.clear()
    got = _matrix()
    for k in ref:
        np.testing.assert_array_equal(np.asarray(got[k]), np.asarray(ref[k]))


def test_cma_batch_chunking_leaves_losses_unchanged(monkeypatch):
    f   = alias_mass.make_alias_mass_loss_fn(MODELS, PERIODS)
    pop = np.stack([np.sort(np.random.default_rng(s).uniform(0, 8, 10)) for s in range(7)])
    ref = cmaes.make_batch_objective(f)(pop)
    monkeypatch.setattr(cmaes, 'CMA_EVAL_MEM_BUDGET', 1)
    got = cmaes.make_batch_objective(f)(pop)
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)


def test_kernel_caches_rebuild_when_the_peak_count_changes(monkeypatch):
    class FakeCupy:
        @staticmethod
        def RawKernel(src, name):
            return src
    monkeypatch.setattr(falc, 'cp', FakeCupy)
    monkeypatch.setattr(falc, '_FUSED_KERNELS', {})
    monkeypatch.setattr(falc, 'FALC_N_PEAKS', 1)
    one, split_one = falc._fused_kernel(10), falc._split_kernels(10, 14, 5)
    monkeypatch.setattr(falc, 'FALC_N_PEAKS', 3)
    three, split_three = falc._fused_kernel(10), falc._split_kernels(10, 14, 5)
    assert '#define KP 1' in one and '#define KP 3' in three
    assert len(split_one) == 3 and all('#define KP 1' in k for k in split_one)
    assert all('#define KP 3' in k and '#define Q4 3' in k for k in split_three)
