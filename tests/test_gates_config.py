"""Tests that the quality gates and their records follow config.

The gates read their thresholds from config; gate_values agrees with the gate
decisions; a failed truth fit is logged and recorded in gate_values; LSQ_RCOND
comes from config, not the environment. Also covers an alcdef parse case
(unparseable site coordinate) and stages.record_env.
"""
import contextlib
import io
import os
import tempfile
import sys

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault('CADENCE_DATA_DIR', os.path.join(tempfile.gettempdir(), 'cadence_test_data'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))

import config
import alcdef
import gates
import stages

from test_pipeline import _synth_record


@pytest.fixture
def rec():
    r = _synth_record(period_hr=6.0, amplitude=0.5, n_pts=300, n_nights=3)
    # LCDB amplitudes are peak to peak; match the fit so the record passes every gate
    r.amplitude = 1.2 * gates._fourier_on_record(r).amplitude
    return r


# each threshold set so the synthetic record fails only that gate
FLIPS = [('gate_min_points', 10_000, 'gate_n_points'),
         ('gate_min_coverage', 1.01, 'gate_phase_coverage'),
         ('gate_amp_factor', 1.0001, 'gate_amplitude_consistency'),
         ('gate_max_scatter_frac', 0.0, 'gate_scatter'),
         ('gate_min_pts_per_cycle', 10_000.0, 'gate_points_per_period')]


@pytest.mark.parametrize('field,value,gate', FLIPS)
def test_threshold_comes_from_config(rec, monkeypatch, field, value, gate):
    ff = gates._fourier_on_record(rec)
    base = dict(gates.run_gates(rec, ff))
    assert base[gate][0]
    monkeypatch.setattr(config.cfg, field, value)
    after = dict(gates.run_gates(rec, ff))
    assert not after[gate][0]
    assert all(after[g][0] for g in gates.GATES if g != gate)
    row = gates.gate_values(rec, ff)
    assert row['first_failed'] == gate and row[gate[5:] + '_ok'] is False


def test_gate_values_measures_every_gate(rec):
    ff = gates._fourier_on_record(rec)
    row = gates.gate_values(rec, ff)
    assert row['first_failed'] == ''
    assert row['n_points'] == rec.n_points and row['n_points_min'] == config.cfg.gate_min_points
    assert np.isclose(row['amp_ratio'], ff.amplitude / rec.amplitude)
    assert np.isclose(row['pts_per_cycle'],
                      rec.n_points * rec.period / 24 / (rec.data.jd.iloc[-1] - rec.data.jd.iloc[0]))
    for k in ('phase_coverage', 'scatter_frac', 'baseline_d', 'fit_rms'):
        assert np.isfinite(row[k])


def test_values_without_data(rec):
    rec.period = None
    row = gates.gate_values(rec, gates._fourier_on_record(rec))
    assert not row['fit_ok'] and row['fit_error'] == 'no data or period'
    assert row['first_failed'] == 'gate_phase_coverage'


def test_fit_exception_is_kept(rec, monkeypatch):
    def boom(*a, **k):
        raise np.linalg.LinAlgError('singular matrix')
    monkeypatch.setattr(gates, 'fit_fourier', boom)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ff = gates._fourier_on_record(rec)
    assert ff is None
    assert 'LinAlgError: singular matrix' in buf.getvalue()
    row = gates.gate_values(rec, ff)
    assert row['fit_error'] == 'LinAlgError: singular matrix' and not row['fit_ok']
    assert row['first_failed'] == 'gate_amplitude_consistency'


def test_unparseable_site_coordinate_is_skipped():
    r = alcdef._parse_block(['STARTMETADATA', 'OBJECTNUMBER=1', 'OBSLONGITUDE=abc',
                             'OBSLATITUDE=31.68', 'ENDMETADATA', 'DATA=2459000.1|15.0|0.01'])
    assert r.obs_lon is None and r.obs_lat == pytest.approx(31.68)


def test_environment_records_code_paths(tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'cpu_shim'))
    import falc  # noqa: F401  (the array backend and FALC kernel it records)
    key = stages.record_env([], tmp_path, {'python': 'x'})
    import json
    env = json.loads((tmp_path / '00_environment.json').read_text())['environments'][key]
    assert env['array_backend'] in ('cupy', 'numpy')
    assert env['falc_kernel'] in ('fused', 'gemm', 'unused')
    assert env['falc_dtype'] in ('float32', 'float64')


def test_lsq_rcond_comes_from_config_and_ignores_the_environment(monkeypatch):
    import importlib
    import config
    import falc
    monkeypatch.setenv('CADENCE_LSQ_RCOND', '0.5')
    importlib.reload(falc)
    assert falc.LSQ_RCOND == config.cfg.LSQ_RCOND == 1e-8
