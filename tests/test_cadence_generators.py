"""Tests that every cadence generator and every CMA-ES (covariance matrix adaptation evolution strategy) start returns a valid cadence.

Covers N = 8-12: sorted times inside the night with the minimum gap, the shape
each generator's docstring states, the reference times of make_two_burst(10),
and the comment text of get_archetype_inits.
"""
import inspect
import os
import sys

import numpy as np
import pytest

sys.path[:0] = [os.path.join(os.path.dirname(__file__), 'cpu_shim'),
                os.path.join(os.path.dirname(__file__), '..', 'lib')]

import cadences as cad
from config import T_BLOCK, MIN_GAP_HR

NS = range(8, 13)
MAKERS = [n for n in dir(cad) if n.startswith('make_')]


def _halves(t):
    g = np.diff(t)
    return g[:len(g) // 2].mean(), g[len(g) - len(g) // 2:].mean()


def _ends_vs_middle(t):
    g = np.diff(t)
    k = max(1, len(g) // 4)
    return np.r_[g[:k], g[-k:]].mean(), g[k:-k].mean()


def _clusters(t, gap):
    return 1 + int(np.sum(np.diff(t) > gap))


# the shape each docstring states
SHAPE = {
    'make_exp_growth': 'dense_early', 'make_fibonacci': 'dense_early', 'make_geometric': 'dense_early',
    'make_prime': 'dense_early', 'make_harmonic_rev': 'dense_early',
    'make_exp_decay': 'dense_late', 'make_geometric_rev': 'dense_late', 'make_harmonic': 'dense_late',
    'make_log': 'dense_late',
    'make_chebyshev': 'dense_ends', 'make_tripartite': 'dense_ends',
    'make_clustered': 'two_clusters', 'make_two_burst': 'two_bursts',
    'make_random_fixed': None,
}


def test_every_generator_has_a_stated_shape():
    assert set(MAKERS) == set(SHAPE)


@pytest.mark.parametrize('name', MAKERS)
@pytest.mark.parametrize('n', NS)
def test_valid_cadence(name, n):
    t = np.asarray(getattr(cad, name)(n))
    assert len(t) == n and np.all(np.diff(t) > 0)
    assert t.min() >= -1e-9 and t.max() <= T_BLOCK + 1e-9
    assert np.diff(t).min() >= MIN_GAP_HR - 1e-9


@pytest.mark.parametrize('name', [m for m, s in SHAPE.items() if s])
@pytest.mark.parametrize('n', NS)
def test_shape_matches_docstring(name, n):
    t = np.asarray(getattr(cad, name)(n))
    shape = SHAPE[name]
    if shape == 'dense_early':
        a, b = _halves(t); assert a < b
    elif shape == 'dense_late':
        a, b = _halves(t); assert a > b
    elif shape == 'dense_ends':
        a, b = _ends_vs_middle(t); assert a < b
    elif shape == 'two_clusters':
        assert _clusters(t, 1.0) == 2
    elif shape == 'two_bursts':
        g = np.diff(t)
        # a burst: consecutive exposures at the minimum gap; two runs of them
        tight = np.r_[False, np.isclose(g, MIN_GAP_HR, atol=1e-6), False].astype(int)
        assert int(np.sum(np.diff(tight) == 1)) == 2


def test_two_burst_at_ten():
    """make_two_burst(10) returns the reference times (regression lock)."""
    assert np.allclose(cad.make_two_burst(10),
                       [0, 1.875, 2.125, 2.375, 2.6667, 5.3333, 5.625, 5.875, 6.125, 8], atol=1e-3)


@pytest.mark.parametrize('n', NS)
def test_starts_are_anchored_valid_cadences(n):
    inits = cad.get_archetype_inits(n, np.random.default_rng(n))
    assert len(inits) == 8 + cad.CMA_N_RANDOM      # 8 structural starts + CMA_N_RANDOM random
    for name, t in inits.items():
        t = np.asarray(t)
        assert len(t) == n and np.all(np.diff(t) >= 0), name
        assert t[0] == 0.0 and np.isclose(t[-1], T_BLOCK), name


def test_start_comments_match_generators():
    """the comment on the harmonic start in get_archetype_inits states its shape (dense late)."""
    src = inspect.getsource(cad.get_archetype_inits)
    assert "make_harmonic(n_obs),               # gaps shrinking as 1/j: dense late" in src


@pytest.mark.parametrize('name', ['make_log', 'make_chebyshev', 'make_harmonic', 'make_geometric'])
def test_min_gap_projection_keeps_the_callers_night(name):
    import cadences as cad
    t = getattr(cad, name)(12, t_block=3.0)
    assert t.max() <= 3.0 + 1e-12
    assert np.diff(t).min() >= cad.MIN_GAP_HR - 1e-12


def test_two_burst_centres_scale_with_the_night():
    import cadences as cad
    t8, t4 = cad.make_two_burst(10), cad.make_two_burst(10, t_block=4.0)
    assert t8.max() == 8.0 and t4.max() == 4.0
    assert np.median(t4[(t4 > 0) & (t4 < 2.0)]) < np.median(t8[(t8 > 0) & (t8 < 4.0)])
    with pytest.raises(ValueError, match='n_obs >= 4'):
        cad.make_two_burst(3)
