"""Tests the per-asteroid rotation-phase shift of the alias-mass quadrature: the shift is a
function of the asteroid alone, posterior_proxies and the JAX loss of make_alias_mass_loss_fn
apply it identically (value and gradient), and PROXY_PHASE_SHIFT = False gives the unshifted
quadrature m/M exactly.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests' / 'cpu_shim'), str(ROOT / 'lib')]
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import alias_mass
import cadences as cad
import config
import corpus as corp

T    = 2 * config.NOISE_SIGMA ** 2
RECS = corp.load_records(ROOT / 'tests' / 'golden' / 'fixture', 'short')[:8]
MODS = [r._model for r in RECS]
COEF = np.stack([m['coeffs'] for m in MODS])
PER  = np.array([r.period for r in RECS])
CADS = cad.anchored_mingap_cadences(10, 3, 8.0, 0.25, np.random.default_rng(5))


def _am(t, coeffs=COEF, per=PER):
    """per-asteroid alias mass (n_ast,) of one cadence at T* from posterior_proxies."""
    return alias_mass.posterior_proxies(np.asarray(t, float)[None], coeffs, per, [T], entropy=False)[0][0, 0]


def test_shift_is_in_unit_interval_and_on_by_default():
    u = alias_mass.proxy_phase_shifts(COEF)
    assert config.PROXY_PHASE_SHIFT and u.shape == (len(COEF),)
    assert (u >= 0).all() and (u < 1).all() and len(np.unique(u)) == len(u)


def test_offsets_are_the_quadrature_plus_each_asteroids_shift():
    M   = 16
    off = alias_mass.proxy_phase_offsets(M, COEF)
    exp = (np.arange(M)[:, None] / M + alias_mass.proxy_phase_shifts(COEF)[None]) % 1.0
    assert off.shape == (M, len(COEF))
    np.testing.assert_array_equal(off, exp)


def test_same_asteroid_gets_the_same_shift_in_any_order_or_subset():
    u    = alias_mass.proxy_phase_shifts(COEF)
    perm = np.random.default_rng(1).permutation(len(COEF))
    np.testing.assert_array_equal(alias_mass.proxy_phase_shifts(COEF[perm]), u[perm])
    np.testing.assert_array_equal(alias_mass.proxy_phase_shifts(COEF[[5, 2]]), u[[5, 2]])
    np.testing.assert_array_equal(alias_mass.proxy_phase_shifts(COEF[3]), u[[3]])
    t  = CADS[0]
    am = _am(t)
    np.testing.assert_allclose(_am(t, COEF[perm], PER[perm]), am[perm], rtol=0, atol=1e-13)
    np.testing.assert_allclose(_am(t, COEF[[5, 2]], PER[[5, 2]]), am[[5, 2]], rtol=0, atol=1e-13)
    fn = alias_mass.make_alias_mass_loss_fn([MODS[i] for i in (5, 2)], PER[[5, 2]], temperature=T)
    assert abs(float(fn.loss(t)) - am[[5, 2]].mean()) < 2e-8


def test_numpy_proxy_and_jax_loss_agree_with_the_shift_on(monkeypatch):
    # LSQ_RCOND = 0 removes the ridge of the range form, so its value is the exact
    # float64 alias mass and differences come from the phase handling alone
    monkeypatch.setattr(alias_mass, 'LSQ_RCOND', 0.0)
    fn  = alias_mass.make_alias_mass_loss_fn(MODS, PER, temperature=T)
    f   = lambda t: _am(t).mean()
    h   = 1e-4                                   # h; fourth-order central differences
    for t in CADS:
        v, g = fn(t)
        assert abs(float(v) - f(t)) < 1e-9
        assert abs(float(fn.loss(t)) - f(t)) < 2e-8      # float32 complement projections
        E  = np.eye(len(t))
        fd = np.array([(-f(t + 2 * h * e) + 8 * f(t + h * e) - 8 * f(t - h * e) + f(t - 2 * h * e)) / (12 * h)
                       for e in E])
        np.testing.assert_allclose(np.asarray(g, float), fd, rtol=0, atol=1e-9)


def test_shift_moves_the_alias_mass():
    for t in CADS:
        shifted = _am(t)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(config, 'PROXY_PHASE_SHIFT', False)
            plain = _am(t)
        assert np.max(np.abs(shifted - plain)) > 1e-6


def test_shift_off_reproduces_the_unshifted_quadrature_exactly(monkeypatch):
    unshifted = lambda n_phi=None, coeffs=None: (
        np.arange(int(n_phi or config.N_PHI), dtype=np.float64)
        / int(n_phi or config.N_PHI))[:, None]
    monkeypatch.setattr(config, 'PROXY_PHASE_SHIFT', False)
    np.testing.assert_array_equal(alias_mass.proxy_phase_shifts(COEF), 0.0)
    off   = alias_mass.posterior_proxies(CADS, COEF, PER, [T, 0.01])
    v_off = [alias_mass.make_alias_mass_loss_fn(MODS, PER, temperature=T)(t)[0] for t in CADS]
    monkeypatch.setattr(alias_mass, 'proxy_phase_offsets', unshifted)
    ref   = alias_mass.posterior_proxies(CADS, COEF, PER, [T, 0.01])
    v_ref = [alias_mass.make_alias_mass_loss_fn(MODS, PER, temperature=T)(t)[0] for t in CADS]
    np.testing.assert_array_equal(off[0], ref[0])
    np.testing.assert_array_equal(off[1], ref[1])
    np.testing.assert_array_equal(np.asarray(v_off, float), np.asarray(v_ref, float))
