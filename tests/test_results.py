"""Tests the results registry and the guards on it.

Covers results.report records and printed lines; that nothing reaches the
notebook output as a bare number; that every reporting function runs from
checkpoints on CPU without the GPU stack (skipped unless
CADENCE_REPORTING_FIXTURE names a data folder; the dry run sets it);
stages.missing_keys; and the stage seconds console.stage logs.
"""
import contextlib
import importlib
import io
import json
import os
import tempfile
import sys
import time

import pytest

os.environ.setdefault('CADENCE_DATA_DIR', os.path.join(tempfile.gettempdir(), 'cadence_test_data'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))

import config
import console
import reporting
import results
import stages


@pytest.fixture
def d(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    (tmp_path / 'a.csv').write_text('x\n1\n')
    return tmp_path


def _out(f, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = f(*a, **k)
    return r, buf.getvalue()


class TestReport:
    def test_record_and_printed_line(self, d):
        rec, out = _out(results.report, 'x.mean', 0.12345, 0.1, 0.15, n=44,
                        how='bootstrap, 5000 draws, 95% percentile', sources=['a.csv'],
                        seed=1, label='mean x')
        assert out.strip() == 'mean x: 0.1235 [0.1, 0.15] (n = 44)'
        line = json.loads((d / results.RESULTS).read_text().splitlines()[-1])
        assert line['line'] == 'mean x: 0.1235 [0.1, 0.15] (n = 44)'
        assert line['sources']['a.csv'].startswith('md5:')
        assert line['code'] == stages.CODE_VERSION and line['seed'] == 1

    def test_infinity_is_kept(self, d):
        rec, out = _out(results.report, 'k', float('inf'), 2.0, float('inf'), how='censored', sources=['a.csv'])
        assert rec['value'] == float('inf') and results.get('k', d)['hi'] == float('inf')
        assert out.strip() == 'k: inf [2, inf]'

    def test_numpy_scalars_and_nan(self, d):
        np = pytest.importorskip('numpy')
        rec, _ = _out(results.report, 'k', np.float32(np.nan), n=np.int64(3), sources=['a.csv'])
        assert rec['value'] is None and rec['n'] == 3 and type(rec['n']) is int

    @pytest.mark.parametrize('kw', [dict(lo=0.1), dict(lo=0.1, hi=0.2), dict(sources=())])
    def test_refuses_incomplete_records(self, d, kw):
        args = dict(sources=['a.csv'], how='')
        args.update(kw)
        with pytest.raises(ValueError):
            results.report('k', 1.0, **args)

    def test_missing_source(self, d):
        with pytest.raises(FileNotFoundError):
            results.report('k', 1.0, sources=['nope.csv'])

    def test_record_retires_when_source_changes(self, d):
        _out(results.report, 'k', 1.0, sources=['a.csv'])
        assert 'k' in results.latest(d)
        (d / 'a.csv').write_text('x\n2\n')
        assert 'k' not in results.latest(d)
        assert 'k' in results.latest(d, current_only=False)

    def test_stage_stamp_is_the_source_id(self, d, monkeypatch):
        (d / '07_crossfit_short.parquet').write_bytes(b'')
        monkeypatch.setattr(stages, 'fingerprint', lambda n: 'abc123')
        stages.stamp(['07_crossfit_short.parquet'], d)
        rec, _ = _out(results.report, 'k', 1, sources=['07_crossfit_short.parquet'])
        assert rec['sources'] == {'07_crossfit_short.parquet': 'abc123'}

    def test_latest_wins_and_export(self, d):
        _out(results.report, 'k', 1.0, sources=['a.csv'])
        _out(results.report, 'k', 2.0, sources=['a.csv'])
        assert results.get('k', d)['value'] == 2.0
        df = results.export(d)
        assert list(df.key) == ['k'] and (d / 'results_latest.csv').exists()


class TestStrayNumbers:
    """no number may reach the output unless the registry or a progress item wrote it."""

    CELL = (
        "import console, results\n"
        "with console.stage('§5 results'):\n"
        "    console.item('n=8: 2,007 cadences', progress=True)\n"
        "    results.report('cv.n8', 0.0412, 0.03, 0.05, n=165, how='bootstrap',"
        " sources=['a.csv'])\n"
        "    print('wrote 07_crossfit_short.parquet')\n"
    )

    def _run(self, src):
        _, out = _out(exec, src, {})
        return out

    def test_clean_cell_passes(self, d):
        out = self._run(self.CELL)
        assert 'done in' in out
        assert results.stray_numbers(out, d) == []

    def test_bare_print_fails(self, d):
        out = self._run(self.CELL + "x = 0.1234\nprint(f'alias rate {x:.3f}')\n")
        assert results.stray_numbers(out, d) == ['alias rate 0.123']

    def test_unmarked_item_fails(self, d):
        out = self._run(self.CELL + "console.item('held-out: 0.041')\n")
        assert results.stray_numbers(out, d) == ['held-out: 0.041']

    def test_text_without_numbers_passes(self, d):
        assert results.stray_numbers('§1a parse: running\nfolds accepted', d) == []


class _BlockGPU:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in reporting.GPU_MODULES:
            raise ImportError(f'{name} is blocked: reporting runs without the GPU stack')
        return None


@contextlib.contextmanager
def no_gpu_stack():
    saved = {m: sys.modules.pop(m) for m in list(sys.modules)
             if m.split('.')[0] in reporting.GPU_MODULES}
    blocker = _BlockGPU()
    sys.meta_path.insert(0, blocker)
    try:
        yield
    finally:
        sys.meta_path.remove(blocker)
        sys.modules.update(saved)


class TestReportingFunctions:
    def test_every_function_runs_on_cpu_from_checkpoints(self):
        fixture = os.environ.get('CADENCE_REPORTING_FIXTURE')
        if not fixture:
            pytest.skip('CADENCE_REPORTING_FIXTURE not set')
        with no_gpu_stack():
            for name, f in reporting.FUNCS.items():
                t0 = time.perf_counter()
                _out(reporting.run, [name], fixture)
                assert time.perf_counter() - t0 < 60, name

    def test_gpu_import_is_caught(self, d, monkeypatch):
        monkeypatch.setattr(reporting, 'FUNCS', {})

        @reporting.quantity(needs=['a.csv'], keys=['k'])
        def needs_gpu(data_dir):
            importlib.import_module('cmaes')

        with no_gpu_stack(), pytest.raises(ImportError, match='blocked'):
            reporting.run(['needs_gpu'], d)

    def test_unreported_key_is_an_error(self, d, monkeypatch):
        monkeypatch.setattr(reporting, 'FUNCS', {})

        @reporting.quantity(needs=['a.csv'], keys=['k1', 'k2'])
        def half(data_dir):
            results.report('k1', 1, sources=['a.csv'], data_dir=data_dir, echo=False)

        with pytest.raises(RuntimeError, match='k2'):
            reporting.run(['half'], d)


class TestMissingKeys:
    def test_current_checkpoint_without_its_keys(self, d, monkeypatch):
        name = '07_crossfit_short.parquet'
        (d / name).write_bytes(b'')
        monkeypatch.setattr(stages, 'fingerprint', lambda n: 'abc123')
        monkeypatch.setattr(stages, 'KEYS', {name: ('cv.a', 'cv.b')})
        monkeypatch.setattr(stages, 'STAGES', {name: ([], (), ())})
        stages.stamp([name], d)
        assert stages.missing_keys(d) == {name: ['cv.a', 'cv.b']}
        _out(results.report, 'cv.a', 1, sources=[name])
        _out(results.report, 'cv.b', 2, sources=[name])
        assert stages.missing_keys(d) == {}


def test_stage_seconds_logged(d):
    with contextlib.redirect_stdout(io.StringIO()):
        with console.stage('§9 x'):
            pass
    logs = json.loads((d / '_stage_logs.json').read_text())
    assert '§9 x' in logs['_seconds']
