"""Tests the post-run checks and the density colour map.

Positive and negative controls for heldout_check and figure_data_check, which
the dry run applies after a run; and plot_params.density_cmap stays apart from
the cadence colours and samples DENSITY_RANGE.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'tests' / 'cpu_shim'), str(ROOT / 'lib')]
os.environ.setdefault('MPLBACKEND', 'Agg')

import heldout_check
import figure_data_check
import plot_params as pp


def _folds(d):
    (d / '07_folds.json').write_text(json.dumps({'assignment': {'a': 0, 'b': 1, 'c': 1}}))


def test_heldout_rule_passes_clean_rows(tmp_path):
    _folds(tmp_path)
    pd.DataFrame({'object_id': ['a', 'b', 'c', 'a'], 'fold': [0, 1, 1, 1],
                  'split': ['heldout', 'heldout', 'heldout', 'select']}).to_parquet(
        tmp_path / '07_crossfit_short.parquet')
    pd.DataFrame({'object_id': ['a', 'b'], 'fold': [0, -1], 'cadence': ['design', 'uniform']}).to_parquet(
        tmp_path / '08_signal_limit_per_asteroid.parquet')
    assert heldout_check.violations(tmp_path) == []


def test_heldout_rule_flags_own_fold_scoring(tmp_path):
    _folds(tmp_path)
    pd.DataFrame({'object_id': ['a', 'b'], 'fold': [1, 1], 'split': ['heldout', 'select']}).to_parquet(
        tmp_path / '07_crossfit_short.parquet')
    pd.DataFrame({'object_id': ['a'], 'fold': [1], 'cadence': ['design']}).to_parquet(
        tmp_path / '08_signal_limit_per_asteroid.parquet')
    pd.DataFrame({'object_id': ['c'], 'fold': [0]}).to_parquet(tmp_path / '09_degradation_per_asteroid.parquet')
    assert len(heldout_check.violations(tmp_path)) == 4


def _pdf(path, shift):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([0, 1, 2], [0, 1 + shift, 0]); ax.set_title('t')
    fig.savefig(path); plt.close(fig)


def test_figure_compare_identical_and_shifted(tmp_path):
    pytest.importorskip('pymupdf')
    _pdf(tmp_path / 'a.pdf', 0.0); _pdf(tmp_path / 'b.pdf', 0.0); _pdf(tmp_path / 'c.pdf', 0.3)
    assert figure_data_check.compare(tmp_path / 'a.pdf', tmp_path / 'b.pdf') == []
    assert figure_data_check.compare(tmp_path / 'a.pdf', tmp_path / 'c.pdf')


def _lab(rgb):
    # sRGB (D65) to CIELAB, so colour distances are perceptual
    rgb = np.asarray(rgb, float)
    a = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = a @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def test_density_colours_stay_apart_from_the_figure_colours():
    import matplotlib.colors as mc
    cm = pp.density_cmap()
    lab = _lab(np.array([cm(x)[:3] for x in np.linspace(0, 1, 128)]))
    others = [pp.CADENCE[k]['color'] for k in ('design', 'uniform', 'log')] + ['0.2', 'w']
    for c in others:
        d = np.linalg.norm(lab - _lab(np.array(mc.to_rgb(c))), axis=1)
        assert d.min() >= 20, (c, d.min())     # CIELAB delta E; about 2.3 is just noticeable


def test_density_colours_sample_the_stated_range():
    import matplotlib.colors as mc
    base = mc.LinearSegmentedColormap.from_list('b', pp.TOL_YLORBR)
    lo, hi = pp.DENSITY_RANGE
    assert np.allclose(pp.density_cmap()(0.0), base(lo), atol=1e-2)
    assert np.allclose(pp.density_cmap()(1.0), base(hi), atol=1e-2)
