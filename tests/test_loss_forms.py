"""Tests the alias-mass loss that CMA-ES minimises against the float64 alias mass of alias_mass.posterior_proxies.

The loss uses the complement form: RSS is the squared norm of the magnitudes
projected (in float32) onto the orthogonal complement of the two-harmonic
design. CMA-ES is the covariance matrix adaptation evolution strategy.
"""
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests' / 'cpu_shim'), str(ROOT / 'lib')]
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import alias_mass
import cadences as cad
import corpus as corp
from cadences import make_log
from config import cfg


def test_loss_equals_float64_alias_mass():
    recs = corp.load_records(ROOT / 'tests' / 'golden' / 'fixture', 'short')[:12]
    models = [r._model for r in recs]; per = np.array([r.period for r in recs])
    T = 2 * cfg.NOISE_SIGMA ** 2
    fn = alias_mass.make_alias_mass_loss_fn(models, per, temperature=T)
    diffs = []
    for n in (8, 12):
        for t in [np.linspace(0, 8, n), make_log(n),
                  *cad.anchored_mingap_cadences(n, 3, 8.0, 0.25, np.random.default_rng(n))]:
            t32 = np.asarray(t, np.float32)
            am = alias_mass.posterior_proxies(t32.astype(float)[None], np.stack([m['coeffs'] for m in models]), per, [T])[0]
            diffs.append(abs(float(fn.loss(t32)) - float(am[0, 0].mean())))
    # float32 inputs and projections bound the difference near 1e-8
    assert max(diffs) < 2e-8, max(diffs)
