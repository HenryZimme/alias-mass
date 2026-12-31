"""Tests the results registry and the guards on it.

Covers results.report records and printed lines; that nothing reaches the
notebook output as a bare number; that every reporting function runs from
checkpoints on CPU without the GPU stack (skipped unless
CADENCE_REPORTING_FIXTURE names a data folder; the dry run sets it);
stages.missing_keys; the stage seconds console.stage logs; and the window
criteria, corpus counts and P/2 recovery of reporting.py on inputs with known answers.
"""
import contextlib
import importlib
import io
import json
import os
import tempfile
import sys
import time

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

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


class TestWindowCriterion:
    """the window-function criteria scored next to alias mass and entropy."""

    def test_highest_sidelobe_of_a_known_window(self):
        # times 0, 4, 8 h: |W|^2 = ((1 + 2 cos(2 pi f / 6)) / 3)^2 with f in c/d, back to 1 at 6 c/d
        t = np.array([[0.0, 4.0, 8.0], [0.0, 1.0, 8.0]])
        w = reporting._highest_sidelobe(t)
        assert w[0] == pytest.approx(1.0, abs=2e-3) and w[1] < 0.9

    def test_range_doubled_for_the_second_harmonic(self):
        # uniform N = 8 over 8 h repeats at f_s = 21 c/d, above the grid's maximum and below twice it
        t = [np.linspace(0.0, 8.0, 8)]
        assert reporting._highest_sidelobe(t)[0] < 0.1
        assert reporting._highest_sidelobe(t, harmonic=2)[0] == pytest.approx(1.0, abs=2e-2)

    def test_window_at_alias_offsets_of_known_periods(self):
        # the direct double loop over asteroids and wrong trial frequencies
        from falc import freq_grid
        g, t, p = freq_grid(), np.array([[0.0, 1.0, 8.0], [0.0, 3.0, 5.0]]), np.array([3.0, 7.0])
        want = [[np.mean([abs(np.exp(2j * np.pi * (f - 24 / q) * c / 24).mean()) ** 2
                          for f in g if abs(24 / f - q) / q >= 0.05]) for q in p] for c in t]
        assert reporting._window_at_aliases(t, p) == pytest.approx(np.array(want))

    def test_calibration_reports_its_rank_correlation(self, d, monkeypatch):
        monkeypatch.setattr(reporting, 'SCOPES', ('short',))
        p = np.array([3.0, 7.0, 18.0])      # the last is not in the scope
        pd.DataFrame({'object_id': ['a', 'b', 'c'], 'period_hr': p}).to_parquet(d / '02_filtered_meta.parquet')
        rng = np.random.default_rng(0)
        t   = np.sort(rng.uniform(0.0, 8.0, (40, 8)), axis=1)
        pd.DataFrame({'n_obs': 8, 'cadence': range(40),
                      'obs_times': [','.join(map(str, x)) for x in t]}).to_parquet(d / '03_shared_cadences.parquet')
        ar, order = -reporting._highest_sidelobe(t), rng.permutation(40)
        # rows out of cadence order: a cadence is matched to its A_R by label
        pd.DataFrame({'n_obs': 8, 'AM': ar[order], 'H': ar[order], 'ar': ar[order], 'kind': 'random',
                      'label': [f'rand_{i:04d}' for i in order]}).to_parquet(d / '03_calib_scatter_short.parquet')
        pd.DataFrame([{'n_obs': 8, 'rho_am_tstar': 1.0, 'rho_h_tstar': 1.0, 'tau_star': 0.5, 'n_cadences': 40,
                       'n_trials': 1, 'n_ast': 1}]).to_csv(d / '03_calib_summary_short.csv', index=False)
        _out(reporting.calibration, d)
        r = results.get('calib.short.n8.rho_w', d)
        assert r['value'] == pytest.approx(-1.0) and r['n'] == 40
        for key, w in (('rho_w2', reporting._highest_sidelobe(t, harmonic=2)),
                       ('rho_wp', reporting._window_at_aliases(t, p[:2]).mean(1))):
            assert results.get(f'calib.short.n8.{key}', d)['value'] == pytest.approx(spearmanr(w, ar)[0])

    def test_largest_window_at_the_uniform_sampling_frequency(self):
        # uniform spacing repeats its central peak at f_s = (N - 1) / 8 h; 0, 1, 8 h does not
        # (f_s = 6 c/d there: |1 + e^(i pi / 2) + 1|^2 / 9 = 5/9)
        assert reporting._window_at_fs([np.linspace(0.0, 8.0, 8)]) == pytest.approx(1.0)
        assert reporting._window_at_fs([np.array([0.0, 1.0, 8.0])]) == pytest.approx(5 / 9)


class TestCorpusAndHalfPeriodReadouts:
    RAW = os.path.join(os.path.dirname(__file__), '..', 'database', 'lc_summary.csv')

    def test_corpus_counts_second_harmonic_and_near_earth(self, d):
        # three short-bin asteroids and one long; 10 is LCDB family 601, 105140 and 11066 are 9101
        ids = ['10', '105140', '11066', '1003']
        pd.DataFrame({'object_id': ids, 'period_hr': [3.0, 5.0, 6.0, 18.0]}).to_parquet(d / '02_filtered_meta.parquet')
        pd.DataFrame({'object_id': ids, 'A1': [0.1, 0.1, 0.3, 0.1], 'A2': 0.2, 'A3': [0.0, 0.3, 0.0, 0.0],
                      'A4': 0.0, 'A2_over_A1': [2.0, 2.0, 0.67, 2.0]}).to_parquet(d / '02_fourier_models.parquet')
        _out(reporting.corpus_readout, d)
        assert results.get('corpus.short_a2_largest', d)['value'] == 1      # not 105140 (A3), 11066 (A1), 1003 (long)
        assert results.get('corpus.short_near_earth', d)['value'] == 2

    @pytest.mark.skipif(not os.path.exists(RAW), reason='raw LCDB summary not in database/')
    def test_family_file_is_the_lcdb_family_column(self):
        from alcdef import load_summary
        fam = pd.read_csv(os.path.join(os.path.dirname(__file__), '..', 'lcdb_family.csv'), dtype=str)
        s, _ = _out(load_summary, self.RAW)
        s = s.drop_duplicates('Number').set_index('Number').Family.str.strip(' "')
        f = fam[fam.object_id.isin(s.index)]
        assert len(f) > 300 and (s.loc[f.object_id].to_numpy() == f.family.to_numpy()).all()

    def test_recovery_with_half_periods_counted_as_correct(self, d):
        row = dict(n_trials=10, split='heldout', winner=None, obs_times='0,1,8', oneday=0)
        rows = []
        for n in reporting.NS:
            for split in ('heldout', 'train'):
                for role, c, h in (('uniform', 2, 5), ('log', 4, 4), ('run', 5, 1)):
                    rows.append(dict(row, n_obs=n, fold=0, rep=0, role=role, object_id='1', split=split, correct=c,
                                     halfperiod=h, other=10 - c - h, alias_rate=1 - c / 10, winner=role == 'run'))
        pd.DataFrame(rows).to_parquet(d / '07_crossfit_short.parquet')
        _out(reporting.cv_structure, d)
        got = [results.get(f'cv.half_correct.n8.{r}', d)['value'] for r in ('uniform', 'log', 'design')]
        assert got == pytest.approx([0.7, 0.8, 0.6])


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
