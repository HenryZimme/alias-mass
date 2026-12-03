"""Tests that the gradient of the alias-mass loss (make_alias_mass_loss_fn, JAX) is the derivative
of the loss: central finite differences in every exposure time agree with it on random cadences."""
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
import corpus as corp

RECS = corp.load_records(ROOT / 'tests' / 'golden' / 'fixture', 'short')[:8]
LOSS = alias_mass.make_alias_mass_loss_fn([r._model for r in RECS], [r.period for r in RECS])
H    = 1e-5   # h; central differences have error O(H^2) against rounding O(eps / H)


@pytest.mark.parametrize('n', [8, 12])
def test_gradient_matches_central_differences(n):
    for t in cad.anchored_mingap_cadences(n, 2, 8.0, 0.25, np.random.default_rng(n)):
        _, g = LOSS(t)
        g = np.asarray(g, float)
        fd = np.array([(float(LOSS(t + H * e)[0]) - float(LOSS(t - H * e)[0])) / (2 * H) for e in np.eye(n)])
        np.testing.assert_allclose(fd, g, rtol=0, atol=1e-6 * np.max(np.abs(g)))
