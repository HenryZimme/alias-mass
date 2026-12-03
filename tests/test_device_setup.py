"""Tests the GPU library setup and the CPU fallbacks around it, on CPU.

Covers cuda_preload (library preload, JAX CUDA plugin listing, held plugin
messages, load_jax and jax_check against the real CPU JAX and a stand-in
module), falc.device_mem_budget, the NumPy fallback of falc when CuPy does not
import, CADENCE_CONFIG_OVERRIDES, and the
one-time agreement check of the fused FALC kernel.
"""
import ctypes
import importlib.metadata
import importlib.util
import logging
import os
import shutil
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests' / 'cpu_shim'), str(ROOT / 'lib')]
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import falc
import config
import cuda_preload as cpl


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    # progress lines and stage logs go to the test's own folder, not data/
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)


def _load_as(name, path, monkeypatch):
    """execute a lib file as a fresh module `name`, leaving the imported one untouched."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    return mod


# cuda_preload

def test_preload_loads_the_nvidia_wheel_libraries_and_skips_broken_ones(tmp_path, monkeypatch):
    site_dir, user_dir = tmp_path / 'site', tmp_path / 'user'
    good = site_dir / 'nvidia' / 'cublas' / 'lib' / 'libcublas_stub.so.12'
    bad = user_dir / 'nvidia' / 'cuda_runtime' / 'lib' / 'libcudart_stub.so.12'
    good.parent.mkdir(parents=True)
    bad.parent.mkdir(parents=True)
    shutil.copy(np.random.mtrand.__file__, good)
    bad.write_bytes(b'not an ELF file')
    monkeypatch.setattr(cpl.site, 'getsitepackages', lambda: [str(site_dir)])
    monkeypatch.setattr(cpl.site, 'getusersitepackages', lambda: str(user_dir))
    monkeypatch.setattr(cpl, '_done', False)
    cpl.preload()
    maps = Path('/proc/self/maps').read_text()
    assert str(good) in maps and str(bad) not in maps
    assert cpl._done is True
    with pytest.raises(OSError):
        ctypes.CDLL(str(bad))
    # a second call is a no-op even if the libraries vanish
    shutil.rmtree(site_dir)
    cpl.preload()


class _Dist:
    def __init__(self, name, version):
        self.metadata, self.version = {'Name': name}, version


def test_cuda_plugins_lists_only_jax_cuda_plugins_and_flags_other_majors(monkeypatch):
    dists = [_Dist('jax_cuda12_plugin', '0.11.2'), _Dist('jax-cuda12-pjrt', '0.11.2'),
             _Dist('jax-cuda13-plugin', '0.12.0'), _Dist('numpy', '2.0'), _Dist(None, '1')]
    monkeypatch.setattr(importlib.metadata, 'distributions', lambda: dists)
    assert cpl.cuda_plugins() == {'jax-cuda12-pjrt': '0.11.2', 'jax-cuda12-plugin': '0.11.2',
                                  'jax-cuda13-plugin': '0.12.0'}
    assert cpl.stale_cuda_plugins() == ['jax-cuda13-plugin']
    assert cpl.stale_cuda_plugins(13) == ['jax-cuda12-pjrt', 'jax-cuda12-plugin']


def test_hold_filter_keeps_plugin_configuration_errors_off_the_console(monkeypatch):
    monkeypatch.setattr(cpl, 'JAX_HELD', [])
    h = cpl._Hold()
    rec = logging.LogRecord('jax._src.xla_bridge', logging.ERROR, __file__, 1,
                            cpl._PLUGIN_LOG + ': cuda 13 plugin', None, None)
    other = logging.LogRecord('jax._src.xla_bridge', logging.WARNING, __file__, 1, 'unrelated', None, None)
    assert h.filter(rec) is False and h.filter(other) is True
    assert cpl.JAX_HELD == ['ERROR jax._src.xla_bridge: Jax plugin configuration error: cuda 13 plugin']


def test_load_jax_returns_the_cached_module_after_the_first_call():
    first = cpl.load_jax()
    assert cpl.load_jax() is first


def test_load_jax_records_why_jax_does_not_import(monkeypatch):
    monkeypatch.setattr(cpl, '_tried', False)
    monkeypatch.setattr(cpl, '_jax', None)
    monkeypatch.setattr(cpl, 'JAX_ERROR', None)
    monkeypatch.setitem(sys.modules, 'jax', None)
    assert cpl.load_jax() is None
    assert cpl.JAX_ERROR.startswith('ModuleNotFoundError: import of jax halted')
    assert cpl.jax_check(False) == f'not available ({cpl.JAX_ERROR})'
    with pytest.raises(RuntimeError, match='jax does not import'):
        cpl.jax_check(True)


def _fake_jax(backend='gpu', total=28.0, warn=True):
    """a stand-in jax module: config.update can warn as a mismatched CUDA plugin does."""
    jax = types.ModuleType('jax')
    jax.__version__ = '0.0-test'

    class _Cfg:
        @staticmethod
        def update(key, val):
            if warn and key == 'jax_enable_x64':
                warnings.warn('jax_cuda13_plugin 0.12 is not compatible with jaxlib', RuntimeWarning)
                warnings.warn('an unrelated warning', UserWarning)

    class _Arr:
        def sum(self):
            return self

        def block_until_ready(self):
            return total

    jax.config = _Cfg()
    jax.default_backend = lambda: backend
    jax.numpy = types.SimpleNamespace(arange=lambda n: _Arr())
    jax.devices = lambda: [types.SimpleNamespace(platform=backend, device_kind='Test GPU')]
    return jax


@pytest.fixture
def fresh_jax_state(monkeypatch):
    monkeypatch.setattr(cpl, '_tried', False)
    monkeypatch.setattr(cpl, '_jax', None)
    monkeypatch.setattr(cpl, 'JAX_ERROR', None)
    monkeypatch.setattr(cpl, 'JAX_HELD', [])
    monkeypatch.setattr(cpl, 'cuda_plugins', lambda: {})


def test_load_jax_holds_plugin_warnings_and_shows_the_rest(fresh_jax_state, monkeypatch):
    monkeypatch.setitem(sys.modules, 'jax', _fake_jax())
    shown = []
    monkeypatch.setattr(warnings, 'showwarning', lambda msg, cat, *a, **k: shown.append((cat, str(msg))))
    jax = cpl.load_jax()
    assert jax is sys.modules['jax'] and cpl.JAX_ERROR is None
    assert cpl.JAX_HELD == ['RuntimeWarning: jax_cuda13_plugin 0.12 is not compatible with jaxlib']
    assert shown == [(UserWarning, 'an unrelated warning')]
    out = cpl.jax_check(True)
    assert out == ('0.0-test on gpu (Test GPU), no CUDA plugin, test op ok; '
                   '1 plugin message held (cuda_preload.JAX_HELD)')


def test_jax_check_refuses_a_cpu_backend_on_a_gpu_runtime(fresh_jax_state, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, 'jax', _fake_jax(backend='cpu'))
    monkeypatch.setattr(warnings, 'showwarning', lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="jax backend is 'cpu' on a GPU runtime"):
        cpl.jax_check(True)
    assert 'jax_cuda13_plugin' in capsys.readouterr().out


def test_jax_check_says_when_no_plugin_messages_were_held(fresh_jax_state, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, 'jax', _fake_jax(backend='cpu', warn=False))
    with pytest.raises(RuntimeError, match='plugins: none'):
        cpl.jax_check(True)
    assert capsys.readouterr().out.strip() == 'no plugin messages were held'


def test_jax_check_refuses_a_wrong_test_op_result(fresh_jax_state, monkeypatch):
    monkeypatch.setitem(sys.modules, 'jax', _fake_jax(total=27.0, warn=False))
    with pytest.raises(RuntimeError, match='returned 27.0 instead of 28.0 on gpu'):
        cpl.jax_check(False)


def test_jax_check_on_the_real_cpu_backend_reports_version_and_device():
    import jax
    out = cpl.jax_check(False)
    assert out.startswith(f'{jax.__version__} on cpu (') and 'test op ok' in out


# device memory budget

def test_device_mem_budget_env_override(monkeypatch):
    monkeypatch.setenv('CADENCE_TEST_BUDGET', '12345')
    assert falc.device_mem_budget('CADENCE_TEST_BUDGET', 1 << 20) == 12345


def test_device_mem_budget_is_a_quarter_of_device_memory(monkeypatch):
    monkeypatch.delenv('CADENCE_TEST_BUDGET', raising=False)
    gpu = types.ModuleType('cupy')
    gpu.cuda = types.SimpleNamespace(Device=lambda: types.SimpleNamespace(mem_info=(1 << 30, 40 << 30)))
    monkeypatch.setitem(sys.modules, 'cupy', gpu)
    assert falc.device_mem_budget('CADENCE_TEST_BUDGET', 1 << 20) == 10 << 30
    # never below the default
    assert falc.device_mem_budget('CADENCE_TEST_BUDGET', 64 << 30) == 64 << 30


# CuPy fallback and config overrides at import

def test_falc_falls_back_to_numpy_without_cupy(monkeypatch):
    monkeypatch.setitem(sys.modules, 'cupy', None)
    with pytest.warns(UserWarning, match='falc: cupy unavailable'):
        mod = _load_as('falc_nocupy', ROOT / 'lib' / 'falc.py', monkeypatch)
    assert mod.cp is None and mod.xp is np


def test_config_overrides_apply_and_lists_become_tuples(tmp_path, monkeypatch):
    monkeypatch.setenv('CADENCE_DATA_DIR', str(tmp_path / 'ov'))
    monkeypatch.setenv('CADENCE_CONFIG_OVERRIDES',
                       '{"N_TRIALS": 7, "PERIOD_BINS": [["short", 2.2, 8.0], ["long", 8.0, 30.0]]}')
    mod = _load_as('config_overridden', ROOT / 'lib' / 'config.py', monkeypatch)
    assert mod.cfg.N_TRIALS == 7
    assert mod.cfg.PERIOD_BINS == (('short', 2.2, 8.0), ('long', 8.0, 30.0))
    assert (tmp_path / 'ov').is_dir()


def test_config_override_with_an_unknown_key_raises(tmp_path, monkeypatch):
    monkeypatch.setenv('CADENCE_DATA_DIR', str(tmp_path))
    monkeypatch.setenv('CADENCE_CONFIG_OVERRIDES', '{"NOT_A_FIELD": 1}')
    with pytest.raises(KeyError, match="unknown config key 'NOT_A_FIELD'"):
        _load_as('config_bad_override', ROOT / 'lib' / 'config.py', monkeypatch)


# fused FALC kernel self-check

MODELS  = [{'coeffs': np.array([15., .15, .05, .04, .02, .01, 0., 0., 0.]), 'n_terms': 4}] * 3
PERIODS = [2.7, 4.1, 5.5]
CADS    = np.stack([np.linspace(0.0, 8.0, 10), np.r_[0.0, np.sort(np.random.default_rng(1).uniform(0.3, 7.7, 8)), 8.0]])


def _ar(fused):
    return falc.alias_rate_matrix(MODELS, PERIODS, CADS, n_trials=20, sigma=0.04, seeds=[0, 1, 2], fused=fused)


@pytest.fixture
def fresh_fused_state(monkeypatch):
    monkeypatch.setattr(falc, '_FUSED_OK', {})
    monkeypatch.setattr(falc.cp, 'RawKernel', object, raising=False)


def test_fused_path_is_used_once_its_self_check_agrees(fresh_fused_state, monkeypatch, capsys):
    calls = []

    def fused(Y, jd, device=False):
        calls.append(Y.shape)
        return falc.falc_argmin(Y, jd, device=device)
    monkeypatch.setattr(falc, 'falc_argmin_fused', fused)
    got = _ar(True)
    assert falc._FUSED_OK == {falc.FALC_DTYPE: True}
    assert (f'fused FALC self-check ({falc.FALC_DTYPE}): 1.00000 of 60 argmins agree; using the fused path'
            in capsys.readouterr().out)
    # one self-check call on the first cadence, then one call per cadence chunk
    assert calls[0] == (1, 60, 10) and len(calls) == 2
    ref = _ar(False)
    for k in ref:
        np.testing.assert_array_equal(got[k], ref[k])


def test_failing_fused_kernel_falls_back_to_the_gemm_path(fresh_fused_state, monkeypatch, capsys):
    def broken(Y, jd, device=False):
        raise RuntimeError('no device')
    monkeypatch.setattr(falc, 'falc_argmin_fused', broken)
    got = _ar(True)
    out = capsys.readouterr().out
    assert 'warning: fused FALC kernel failed (RuntimeError: no device)' in out
    assert 'using the GEMM path' in out and falc._FUSED_OK[falc.FALC_DTYPE] is False
    np.testing.assert_array_equal(got['alias_rate'], _ar(False)['alias_rate'])


def test_fused_self_check_runs_once_per_process_and_precision(fresh_fused_state, monkeypatch):
    monkeypatch.setattr(falc, '_FUSED_OK', {'float32': False})
    monkeypatch.setattr(falc, 'falc_argmin_fused', lambda Y, jd: pytest.fail('fused kernel called'))
    monkeypatch.setattr(falc, 'FALC_DTYPE', 'float32')
    assert falc._fused_ok(np.zeros((1, 4, 10)), CADS[:1] / 24.0) is False
    monkeypatch.setattr(falc, 'falc_argmin_fused', lambda Y, jd: falc.falc_argmin(Y, jd))
    monkeypatch.setattr(falc, 'FALC_DTYPE', 'float64')
    assert falc._fused_ok(np.zeros((1, 4, 10)), CADS[:1] / 24.0) is True
    assert falc._FUSED_OK == {'float32': False, 'float64': True}
