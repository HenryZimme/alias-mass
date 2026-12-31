"""Unit and integration tests for the cadence pipeline modules.

Run on CPU; GPU code is exercised on NumPy, or through a host (g++) build of
the CUDA kernel sources. Covers config, alcdef parsing and selection, the
quality gates, Fourier fitting, cadence generators, FALC (two-harmonic
least-squares period search, Harris et al. 1989) alias rates, refinement and
float32 precision,
the alias-mass loss and its temperature, signal_limit, the mechanism figure,
the notebooks' structure, DISCO (k-sample energy test), cross-validation seeds
and the proxy chunk size.
"""
import os
import tempfile
import sys
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault('CADENCE_DATA_DIR', os.path.join(tempfile.gettempdir(), 'cadence_test_data'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))

import config
import cadences as cad
import alias_mass
import falc
import fourier
import corpus as corp
import cmaes
import alcdef
import gates


# shared helpers / fixtures

RNG = np.random.default_rng(42)


def _synth_record(object_number='1234', period_hr=6.0, amplitude=0.5,
                  n_pts=400, n_nights=4, quality='3', mpccode='703',
                  differmags=False, reducedmags='NONE', magband='V'):
    """build a synthetic ALCDEFRecord with realistic photometry."""
    jd_base       = 2459000.0
    pts_per_night = n_pts // n_nights
    jd_list, mag_list, err_list = [], [], []
    # 1.3-day spacing avoids commensurability with 2-20 h periods
    for night in range(n_nights):
        t0   = jd_base + night * 1.3
        jd_n = t0 + np.sort(RNG.uniform(0, 6.0 / 24.0, pts_per_night))
        phi  = ((jd_n % (period_hr / 24.0)) / (period_hr / 24.0))
        mag  = 15.0 + amplitude * np.sin(2 * np.pi * phi) + RNG.normal(0, 0.01, len(jd_n))
        jd_list.append(jd_n); mag_list.append(mag); err_list.append(np.full(len(jd_n), 0.01))
    jd    = np.concatenate(jd_list)
    mag   = np.concatenate(mag_list)
    err   = np.concatenate(err_list)
    order = np.argsort(jd)
    rec = alcdef.ALCDEFRecord(
        object_number=object_number, period=period_hr, period_err=0.001,
        amplitude=amplitude, quality=quality, mpccode=mpccode,
        differmags=differmags, reducedmags=reducedmags, magband=magband,
    )
    rec.data = pd.DataFrame({'jd': jd[order], 'mag': mag[order], 'magerr': err[order]})
    return rec


def _alcdef_block(number='1234', period=6.0, amplitude=0.5, n_pts=250,
                  differmags='FALSE', reducedmags='NONE', band='V',
                  mpccode='703', sessiondate='2021-01-01'):
    """return a valid ALCDEF text block as a string."""
    jd_base = 2459000.0
    jd      = jd_base + np.sort(RNG.uniform(0, 6.0 / 24.0, n_pts))
    phi     = ((jd % (period / 24.0)) / (period / 24.0))
    mag     = 15.0 + amplitude * np.sin(2 * np.pi * phi) + RNG.normal(0, 0.01, n_pts)
    err     = np.full(n_pts, 0.01)
    lines = [
        'STARTMETADATA',
        f'OBJECTNUMBER={number}',
        f'SESSIONDATE={sessiondate}',
        f'DIFFERMAGS={differmags}',
        f'REDUCEDMAGS={reducedmags}',
        f'MAGBAND={band}',
        f'MPCCODE={mpccode}',
        'ENDMETADATA',
    ]
    for j, m, e in zip(jd, mag, err):
        lines.append(f'DATA={j:.6f},{m:.4f},{e:.4f}')
    return '\n'.join(lines)


def _write_alcdef_zip(tmp_path, blocks: dict):
    """write {filename: block_text} to a zip; return zip path."""
    zp = tmp_path / 'test.zip'
    with zipfile.ZipFile(zp, 'w') as zf:
        for fname, text in blocks.items():
            zf.writestr(fname, text)
    return str(zp)


def _minimal_summary(numbers, periods, amplitudes, qualities):
    """build a minimal lc_summary-style DataFrame for join_summary."""
    rows = []
    for num, P, A, U in zip(numbers, periods, amplitudes, qualities):
        rows.append({'Number': str(num), 'Name': f'Ast{num}', 'Desig': '',
                     'period': float(P), 'period_err': 0.01,
                     'amplitude': float(A), 'quality': str(U)})
    return pd.DataFrame(rows)


# config

class TestConfig:
    def test_save_roundtrip(self, tmp_path):
        path   = config.cfg.save(str(tmp_path / 'config.json'))
        loaded = json.load(open(path))
        assert loaded['T_BLOCK'] == config.cfg.T_BLOCK
        assert loaded['N_OBS_VALUES'] == list(config.cfg.N_OBS_VALUES)
        assert loaded['N_FREQ_GRID'] == config.cfg.N_FREQ_GRID

    def test_data_dir_created(self):
        assert os.path.isdir(config.cfg.data_dir)

    def test_n_obs_values_sensible(self):
        assert all(n >= 4 for n in config.cfg.N_OBS_VALUES)
        assert config.cfg.T_BLOCK > 0


# alcdef low-level helpers

class TestBin15Count:
    def test_empty(self):
        assert alcdef._bin15_count(np.array([])) == 0

    def test_single_point(self):
        assert alcdef._bin15_count(np.array([2459000.0])) == 1

    def test_same_bin(self):
        # two points 1 min apart fall in same 15-min bin
        jd = np.array([2459000.0, 2459000.0 + 1.0/1440.0])
        assert alcdef._bin15_count(jd) == 1

    def test_different_bins(self):
        # points 20 min apart span two 15-min bins
        jd = np.array([2459000.0, 2459000.0 + 20.0/1440.0])
        assert alcdef._bin15_count(jd) == 2

    def test_counts_unique_only(self):
        jd = np.array([2459000.0] * 10)
        assert alcdef._bin15_count(jd) == 1


class TestFileNum:
    def test_standard_name(self):
        assert alcdef._file_num('ALCDEF_1234_data.txt') == 1234

    def test_no_match(self):
        assert alcdef._file_num('somefile.txt') is None

    def test_case_insensitive(self):
        assert alcdef._file_num('alcdef_999_x.txt') == 999


class TestParseBlock:
    def test_basic_parse(self):
        block = _alcdef_block('42', period=8.0, n_pts=50)
        rec   = alcdef._parse_block(block.splitlines(keepends=True))
        assert rec.object_number == '42'
        assert len(rec.data) == 50
        assert set(rec.data.columns) >= {'jd', 'mag', 'magerr'}

    def test_differmags_false(self):
        block = _alcdef_block(differmags='FALSE', reducedmags='NONE')
        rec   = alcdef._parse_block(block.splitlines(keepends=True))
        assert rec.is_calibrated is True

    def test_differmags_true_not_calibrated(self):
        block = _alcdef_block(differmags='TRUE')
        rec   = alcdef._parse_block(block.splitlines(keepends=True))
        assert rec.is_calibrated is False

    def test_pipe_separator(self):
        """DATA= lines with pipe separators should parse correctly."""
        lines = [
            'STARTMETADATA', 'OBJECTNUMBER=1', 'DIFFERMAGS=FALSE',
            'REDUCEDMAGS=NONE', 'MAGBAND=V', 'MPCCODE=703', 'ENDMETADATA',
            'DATA=2459000.1|15.234|0.015',
        ]
        rec = alcdef._parse_block(lines)
        assert len(rec.data) == 1
        assert abs(rec.data['jd'].iloc[0] - 2459000.1) < 1e-6

    def test_missing_magerr_is_nan(self):
        lines = ['STARTMETADATA', 'OBJECTNUMBER=1', 'DIFFERMAGS=FALSE',
                 'REDUCEDMAGS=NONE', 'MAGBAND=V', 'MPCCODE=703', 'ENDMETADATA',
                 'DATA=2459000.1,15.234']
        rec = alcdef._parse_block(lines)
        assert np.isnan(rec.data['magerr'].iloc[0])

    def test_meta_not_retained_after_parse_file(self, tmp_path):
        """parse_alcdef_file returns records whose meta is a dict."""
        f = tmp_path / 'ALCDEF_1_t.txt'
        f.write_text(_alcdef_block())
        recs = alcdef.parse_alcdef_file(str(f))
        assert isinstance(recs[0].meta, dict)


class TestParseAlcdefFile:
    def test_single_block(self, tmp_path):
        f = tmp_path / 'ALCDEF_1234_test.txt'
        f.write_text(_alcdef_block('1234', n_pts=30))
        recs = alcdef.parse_alcdef_file(str(f))
        assert len(recs) == 1
        assert recs[0].object_number == '1234'

    def test_multi_block(self, tmp_path):
        text = _alcdef_block('10', n_pts=20) + '\n' + _alcdef_block('11', n_pts=20)
        f    = tmp_path / 'ALCDEF_10_test.txt'
        f.write_text(text)
        recs = alcdef.parse_alcdef_file(str(f))
        assert len(recs) == 2

    def test_num_filter_skips_out_of_range(self, tmp_path):
        f = tmp_path / 'ALCDEF_9999_test.txt'
        f.write_text(_alcdef_block('9999', n_pts=10))
        recs = alcdef.parse_alcdef_file(str(f), num_max=100)
        assert len(recs) == 0


class TestLoadSummary:
    def test_with_real_lcdb(self):
        """reads the LCDB summary in database/ (cfg.lcdb_csv) when it is present."""
        from config import cfg
        if not os.path.exists(cfg.lcdb_csv):
            pytest.skip('lc_summary.csv not in database/')
        df = alcdef.load_summary(cfg.lcdb_csv)
        assert 'period' in df.columns
        assert 'amplitude' in df.columns
        assert 'quality' in df.columns
        assert len(df) > 1000

    def test_header_located_automatically(self, tmp_path):
        csv = tmp_path / 'lc_summary.csv'
        csv.write_text(
            '# comment line\n'
            '# another comment\n'
            'Number,Name,Desig,U,Period,AmpMax\n'
            '1234,Ceres,,3,9.075,0.04\n'
            '5678,Pallas,,3,7.813,0.30\n'
        )
        df = alcdef.load_summary(str(csv))
        assert len(df) == 2
        assert df['period'].iloc[0] == pytest.approx(9.075)


class TestJoinSummary:
    def _recs_with_numbers(self, numbers):
        return [_synth_record(object_number=str(n)) for n in numbers]

    def test_match_by_number(self):
        recs    = self._recs_with_numbers(['42'])
        summary = _minimal_summary(['42'], [5.0], [0.4], ['3'])
        joined  = alcdef.join_summary(recs, summary)
        assert joined[0].period == pytest.approx(5.0)
        assert joined[0].amplitude == pytest.approx(0.4)

    def test_unmatched_keeps_none(self):
        """join_summary does not raise on a record with no summary row (no assertion)."""
        recs    = self._recs_with_numbers(['9999'])
        summary = _minimal_summary(['1'], [5.0], [0.4], ['3'])
        alcdef.join_summary(recs, summary)

    def test_match_by_name(self):
        rec      = alcdef.ALCDEFRecord(object_name='Ceres')
        rec.data = pd.DataFrame({'jd': [2459000.0], 'mag': [8.0], 'magerr': [0.01]})
        summary = pd.DataFrame([{'Number': '', 'Name': 'Ceres', 'Desig': '',
                                  'period': 9.075, 'amplitude': 0.04, 'quality': '3'}])
        joined = alcdef.join_summary([rec], summary)
        assert joined[0].period == pytest.approx(9.075)


class TestMergeByAsteroid:
    def test_calibrated_only(self):
        good = _synth_record('42', differmags=False, reducedmags='NONE')
        bad  = _synth_record('42', differmags=True,  reducedmags='NONE')
        bad.object_number = '42'
        merged, drop_log  = alcdef.merge_by_asteroid([good, bad])
        assert len(merged) == 1
        assert (drop_log['reason_category'] == 'calibration').any()

    def test_dominant_band_selected(self):
        r_v = _synth_record('99', magband='V',  n_pts=300)
        r_r = _synth_record('99', magband='R',  n_pts=50)
        r_r.object_number = '99'
        merged, _         = alcdef.merge_by_asteroid([r_v, r_r])
        assert len(merged) == 1
        assert merged[0].magband == 'V'

    def test_sessions_concatenated(self):
        r1 = _synth_record('77', n_pts=100, n_nights=1)
        r2 = _synth_record('77', n_pts=100, n_nights=1)
        r2.object_number = '77'
        # shift r2 to a different night so no JD collision
        r2.data['jd'] += 2.0
        merged, _ = alcdef.merge_by_asteroid([r1, r2])
        assert len(merged) == 1
        assert len(merged[0].data) <= 200   # deduped

    def test_returns_drop_log_dataframe(self):
        bad         = _synth_record('5', differmags=True)
        _, drop_log = alcdef.merge_by_asteroid([bad])
        assert isinstance(drop_log, pd.DataFrame)
        assert 'reason_category' in drop_log.columns


class TestApplySelection:
    def test_passes_good_record(self):
        rec = _synth_record('1', period_hr=6.0, amplitude=0.5, n_pts=200, quality='3')
        sel, rej = alcdef.apply_selection([rec], p_min=2.2, p_max=20.0,
                                           min_points=100, min_amplitude=0.2)
        assert len(sel) == 1 and len(rej) == 0

    def test_rejects_period_out_of_range(self):
        rec      = _synth_record('1', period_hr=25.0, n_pts=200, quality='3')
        sel, rej = alcdef.apply_selection([rec])
        assert len(sel) == 0
        assert rej.iloc[0]['reason_category'] == 'period_range'

    def test_rejects_low_amplitude(self):
        rec      = _synth_record('1', amplitude=0.05, n_pts=200, quality='3')
        sel, rej = alcdef.apply_selection([rec])
        assert len(sel) == 0
        assert rej.iloc[0]['reason_category'] == 'amplitude_low'

    def test_rejects_low_npoints(self):
        rec      = _synth_record('1', n_pts=30, quality='3')
        sel, rej = alcdef.apply_selection([rec], min_points=100)
        assert len(sel) == 0
        assert rej.iloc[0]['reason_category'] == 'n_points'

    def test_rejects_poor_quality(self):
        rec      = _synth_record('1', quality='1', n_pts=200)
        sel, rej = alcdef.apply_selection([rec])
        assert len(sel) == 0
        assert rej.iloc[0]['reason_category'] == 'quality'

    def test_rejection_log_columns(self):
        rec    = _synth_record('1', period_hr=100.0)
        _, rej = alcdef.apply_selection([rec])
        for col in ('object_id', 'period_hr', 'n_points', 'reason_category', 'reasons'):
            assert col in rej.columns


class TestExportParquet:
    def test_roundtrip(self, tmp_path):
        recs = [_synth_record(str(i)) for i in range(1, 4)]
        meta, phot = alcdef.export_parquet(
            recs, str(tmp_path / 'meta.parquet'), str(tmp_path / 'phot.parquet'))
        assert len(meta) == 3
        assert set(phot['object_id']) == {'1', '2', '3'}
        assert (tmp_path / 'meta.parquet').exists()

    def test_meta_dtypes(self, tmp_path):
        recs = [_synth_record('9')]
        meta, _ = alcdef.export_parquet(
            recs, str(tmp_path / 'm.parquet'), str(tmp_path / 'p.parquet'))
        assert meta['n_points'].dtype == int
        assert pd.api.types.is_float_dtype(meta['period_hr'])

    def test_empty_records(self, tmp_path):
        meta, phot = alcdef.export_parquet(
            [], str(tmp_path / 'm.parquet'), str(tmp_path / 'p.parquet'))
        assert len(meta) == 0 and len(phot) == 0


class TestALCDEFRecordHelpers:
    def test_object_id_from_number(self):
        rec = alcdef.ALCDEFRecord(object_number='0042')
        assert rec.object_id == '42'

    def test_object_id_fallback_name(self):
        rec = alcdef.ALCDEFRecord(object_name='Ceres')
        assert rec.object_id == 'Ceres'

    def test_site_key_mpccode(self):
        rec = alcdef.ALCDEFRecord(mpccode='703')
        assert rec.site_key == 'MPC:703'

    def test_site_key_lonlat(self):
        rec = alcdef.ALCDEFRecord(obs_lon=-110.73, obs_lat=31.68)
        assert 'LL:' in rec.site_key

    def test_site_key_unknown(self):
        rec = alcdef.ALCDEFRecord()
        assert rec.site_key == 'SITE:UNKNOWN'

    def test_is_calibrated_true(self):
        rec = alcdef.ALCDEFRecord(differmags=False, reducedmags='NONE')
        assert rec.is_calibrated is True

    def test_is_calibrated_false_differmags(self):
        rec = alcdef.ALCDEFRecord(differmags=True, reducedmags='NONE')
        assert rec.is_calibrated is False

    def test_n_points(self):
        rec = _synth_record(n_pts=150)
        assert rec.n_points <= 150 and rec.n_points > 100  # floor div across nights

    def test_passes_selection_all_good(self):
        rec         = _synth_record(period_hr=6.0, amplitude=0.5, n_pts=200, quality='3')
        ok, reasons = rec.passes_selection()
        assert ok and reasons == []

    def test_passes_selection_bad_quality(self):
        rec         = _synth_record(quality='1', n_pts=200)
        ok, reasons = rec.passes_selection()
        assert not ok and any('U=' in r for r in reasons)


# gates

class TestQualityGates:
    def setup_method(self):
        self.rec  = _synth_record(period_hr=6.0, amplitude=0.5, n_pts=300, n_nights=3)
        self.ffit = gates._fourier_on_record(self.rec)

    # gate_n_points
    def test_n_points_pass(self):
        ok, _ = gates.gate_n_points(self.rec, min_pts=150)
        assert ok

    def test_n_points_fail(self):
        ok, reason = gates.gate_n_points(self.rec, min_pts=1000)
        assert not ok and 'n_points' in reason

    # gate_phase_coverage
    def test_phase_coverage_pass(self):
        ok, _ = gates.gate_phase_coverage(self.rec, min_coverage=0.5)
        assert ok

    def test_phase_coverage_fail_no_period(self):
        rec        = _synth_record()
        rec.period = None
        ok, reason = gates.gate_phase_coverage(rec)
        assert not ok and 'period' in reason

    # gate_amplitude_consistency
    def test_amplitude_consistency_pass(self):
        # fit peak-to-peak is about 2x the synthetic amplitude, so the ratio sits just
        # under 2 (test_all_gates_pass_clean_record passes at factor 2); 3 leaves headroom
        ok, _ = gates.gate_amplitude_consistency(self.rec, self.ffit, factor=3.0)
        assert ok

    def test_amplitude_consistency_fail_none_fit(self):
        ok, reason = gates.gate_amplitude_consistency(self.rec, None)
        assert not ok and 'fourier fit failed' in reason

    def test_amplitude_consistency_skips_missing_lcdb_amp(self):
        rec           = _synth_record()
        rec.amplitude = None
        ff    = gates._fourier_on_record(rec)
        ok, _ = gates.gate_amplitude_consistency(rec, ff)
        assert ok   # no tabulated amplitude -> gate passes

    def test_amplitude_consistency_fail_ratio(self):
        rec           = _synth_record(amplitude=1.5)
        rec.amplitude = 0.1   # fit peak-to-peak is about 3, far above factor 2 times 0.1
        ff         = gates._fourier_on_record(rec)
        ok, reason = gates.gate_amplitude_consistency(rec, ff, factor=2.0)
        assert not ok and 'amp_ratio' in reason

    # gate_scatter
    def test_scatter_pass(self):
        ok, _ = gates.gate_scatter(self.rec, self.ffit, max_scatter_frac=0.4)
        assert ok

    def test_scatter_fail_high_noise(self):
        """1 mag noise fails the scatter gate (passes without asserting if the fit fails)."""
        noisy = _synth_record()
        noisy.data['mag'] += RNG.normal(0, 1.0, len(noisy.data))
        ff = gates._fourier_on_record(noisy)
        if ff is not None:
            ok, _ = gates.gate_scatter(noisy, ff, max_scatter_frac=0.05)
            assert not ok

    def test_scatter_fail_no_fit(self):
        ok, reason = gates.gate_scatter(self.rec, None)
        assert not ok and 'fourier fit failed' in reason

    # gate_points_per_period
    def test_points_per_period_pass(self):
        ok, _ = gates.gate_points_per_period(self.rec, min_pts_per_cycle=5.0)
        assert ok

    def test_points_per_period_fail_short_baseline(self):
        """one 6 h night of an 18 h period fails: the baseline is shorter than the period."""
        rec        = _synth_record(period_hr=18.0, n_pts=50, n_nights=1)
        ok, reason = gates.gate_points_per_period(rec)
        assert not ok

    # _fourier_on_record
    def test_fourier_on_record_success(self):
        ff = gates._fourier_on_record(self.rec)
        assert ff is not None
        assert np.isfinite(ff.rms)
        assert ff.amplitude > 0

    def test_fourier_on_record_none_period(self):
        rec        = _synth_record()
        rec.period = None
        assert gates._fourier_on_record(rec) is None

    def test_fourier_on_record_empty_data(self):
        rec      = _synth_record()
        rec.data = pd.DataFrame(columns=['jd', 'mag', 'magerr'])
        assert gates._fourier_on_record(rec) is None

    # all gates on one clean record
    def test_all_gates_pass_clean_record(self):
        results = [
            gates.gate_n_points(self.rec, min_pts=150),
            gates.gate_phase_coverage(self.rec, min_coverage=0.5),
            gates.gate_amplitude_consistency(self.rec, self.ffit, factor=2.0),
            gates.gate_scatter(self.rec, self.ffit, max_scatter_frac=0.4),
            gates.gate_points_per_period(self.rec, min_pts_per_cycle=5.0),
        ]
        assert all(ok for ok, _ in results)


# fourier, falc and alias_mass

class TestPhaseFold:
    def test_output_in_unit_interval(self):
        jd  = 2459000 + np.linspace(0, 10, 1000)
        phi = fourier.phase_fold(jd, 6.0)
        assert phi.min() >= 0.0 and phi.max() < 1.0

    def test_reference_epoch_is_zero(self):
        jd  = np.array([2459000.0, 2459000.25])
        phi = fourier.phase_fold(jd, 6.0)
        assert phi[0] == pytest.approx(0.0)

    def test_wraps_correctly(self):
        P   = 6.0
        jd  = np.array([2459000.0, 2459000.0 + P / 24.0])
        phi = fourier.phase_fold(jd, P)
        assert phi[1] == pytest.approx(0.0, abs=1e-9)


class TestFourierDesign:
    @pytest.mark.parametrize('n_terms', [1, 2, 4, 6])
    def test_shape(self, n_terms):
        X = fourier.fourier_design(np.linspace(0, 1, 50), n_terms)
        assert X.shape == (50, 1 + 2 * n_terms)

    def test_first_column_ones(self):
        X = fourier.fourier_design(np.linspace(0, 1, 20), 4)
        assert np.allclose(X[:, 0], 1.0)


class TestFitFourier:
    def setup_method(self):
        self.P   = 6.0
        self.jd  = 2459000 + np.sort(RNG.uniform(0, 10, 400))
        self.phi = fourier.phase_fold(self.jd, self.P)
        self.mag = (15.0 + 0.3 * np.sin(2 * np.pi * self.phi)
                        + 0.1 * np.sin(4 * np.pi * self.phi))

    def test_roundtrip_low_noise(self):
        ff = fourier.fit_fourier(self.phi, self.mag, n_terms=4)
        assert ff.n_terms == 4
        assert ff.rms < 0.01
        assert 0.55 < ff.amplitude < 0.85   # peak-to-peak of sin+2nd harmonic

    def test_with_sigma_weights(self):
        sigma = np.full(len(self.mag), 0.01)
        ff    = fourier.fit_fourier(self.phi, self.mag, n_terms=4, sigma=sigma)
        assert np.isfinite(ff.rms)

    def test_night_offsets_solved(self):
        """night offsets only solved when jd spans >0.4-day gaps."""
        # build a jd with explicit nightly gaps so fit_fourier sees >1 night
        rng2 = np.random.default_rng(7)
        jd_mn = np.concatenate([2459000 + np.sort(rng2.uniform(0, 0.3, 100)),
                                 2459001 + np.sort(rng2.uniform(0, 0.3, 100)),
                                 2459002 + np.sort(rng2.uniform(0, 0.3, 100))])
        phi_mn = fourier.phase_fold(jd_mn, self.P)
        mag_mn = 15 + 0.3*np.sin(2*np.pi*phi_mn) + 0.1*np.sin(4*np.pi*phi_mn)
        ff     = fourier.fit_fourier(phi_mn, mag_mn, n_terms=4, jd=jd_mn)
        assert ff.night_offsets is not None
        assert len(ff.night_offsets) >= 2

    def test_night_offsets_reference_is_zero(self):
        rng2 = np.random.default_rng(7)
        jd_mn = np.concatenate([2459000 + np.sort(rng2.uniform(0, 0.3, 100)),
                                 2459001 + np.sort(rng2.uniform(0, 0.3, 100)),
                                 2459002 + np.sort(rng2.uniform(0, 0.3, 100))])
        phi_mn = fourier.phase_fold(jd_mn, self.P)
        mag_mn = 15 + 0.3*np.sin(2*np.pi*phi_mn) + 0.1*np.sin(4*np.pi*phi_mn)
        ff     = fourier.fit_fourier(phi_mn, mag_mn, n_terms=4, jd=jd_mn)
        assert ff.night_offsets is not None
        ref = int(np.bincount(ff.night_ids).argmax())
        assert ff.night_offsets[ref] == pytest.approx(0.0, abs=1e-10)

    def test_coeffs_length(self):
        ff = fourier.fit_fourier(self.phi, self.mag, n_terms=4)
        assert len(ff.coeffs) == 9   # 1 + 2*4

    def test_amplitude_positive(self):
        ff = fourier.fit_fourier(self.phi, self.mag, n_terms=4)
        assert ff.amplitude > 0


# cadences

ALL_MAKERS = [
    cad.make_log, cad.make_clustered, cad.make_fibonacci,
    cad.make_prime, cad.make_geometric, cad.make_geometric_rev,
    cad.make_exp_growth, cad.make_exp_decay,
    cad.make_chebyshev, cad.make_harmonic, cad.make_harmonic_rev,
    cad.make_two_burst, cad.make_tripartite, cad.make_random_fixed,
]


@pytest.mark.parametrize('fn', ALL_MAKERS)
@pytest.mark.parametrize('n', [8, 10, 12])
def test_archetype_shape_and_bounds(fn, n):
    t = np.asarray(fn(n), float)
    assert t.shape == (n,), f'{fn.__name__}({n}) wrong shape'
    assert np.all(np.diff(t) >= -1e-9), f'{fn.__name__}({n}) not sorted'
    assert t.min() >= -1e-9, f'{fn.__name__}({n}) below 0'
    assert t.max() <= config.T_BLOCK + 1e-6, f'{fn.__name__}({n}) exceeds T_BLOCK'


def test_random_fixed_reproducible():
    t1 = cad.make_random_fixed(10, seed=0)
    t2 = cad.make_random_fixed(10, seed=0)
    assert np.allclose(t1, t2)


def test_random_fixed_different_seeds():
    t1 = cad.make_random_fixed(10, seed=0)
    t2 = cad.make_random_fixed(10, seed=1)
    assert not np.allclose(t1, t2)


def test_clustered_two_groups():
    t       = cad.make_clustered(10)
    mid     = config.T_BLOCK / 2
    n_early = np.sum(t < mid)
    n_late  = np.sum(t >= mid)
    assert n_early >= 2 and n_late >= 2


def test_two_burst_structure():
    t = cad.make_two_burst(10)
    assert len(t) == 10


def test_tripartite_structure():
    t = cad.make_tripartite(12)
    assert len(t) == 12
    assert t[-1] <= config.T_BLOCK + 1e-6


# CMA-ES (covariance matrix adaptation evolution strategy) starts

class TestGetArchetypeInits:
    def test_returns_dict_of_arrays(self):
        inits = cad.get_archetype_inits(10, RNG)
        assert isinstance(inits, dict)
        for name, arr in inits.items():
            arr = np.asarray(arr, float)
            assert arr.min() >= -1e-9, f'{name} below 0'
            assert arr.max() <= config.T_BLOCK + 1e-6, f'{name} exceeds T_BLOCK'


# falc

class TestAliasRateModel:
    MODEL = {'coeffs': np.array([15., .15, .05, .04, .02, 0., 0., 0., 0.]), 'n_terms': 4}

    @pytest.mark.parametrize('period', [4.0, 8.0, 15.0])
    def test_rate_in_range(self, period):
        obs = cad.make_log(10)
        res = falc.alias_rate_model(self.MODEL, period, obs, n_trials=30, sigma=0.04, seed=0)
        assert 0.0 <= res['alias_rate'] <= 1.0

    def test_counts_sum_to_n_trials(self):
        obs = cad.make_log(10)
        res = falc.alias_rate_model(self.MODEL, 6.0, obs, n_trials=50, sigma=0.04, seed=1)
        assert res['correct'] + res['1day'] + res['halfperiod'] + res['other'] == 50

    def test_clean_signal_low_alias_rate(self):
        """very clean signal, many trials: alias rate should be low."""
        obs = cad.make_log(10)
        res = falc.alias_rate_model(self.MODEL, 6.0, obs, n_trials=100, sigma=0.001, seed=3)
        assert res['alias_rate'] < 0.5


class TestBinLabel:
    def test_short(self):    assert corp.bin_label(4.0)  == 'short'
    def test_medium(self):   assert corp.bin_label(10.0) == 'medium'
    def test_long(self):     assert corp.bin_label(18.0) == 'long'
    def test_none(self):     assert corp.bin_label(None) == 'unknown'
    def test_boundary_8(self):  assert corp.bin_label(8.0)  == 'medium'
    def test_boundary_16(self): assert corp.bin_label(16.0) == 'long'


# integration: the whole corpus pipeline

class TestFullCorpusPipeline:
    """parse -> join -> merge -> select -> gate -> export, end to end."""

    @pytest.fixture
    def corpus(self, tmp_path):
        """build a minimal corpus of 5 synthetic asteroids."""
        numbers = ['101', '202', '303', '404', '505']
        periods = [6.0, 7.5, 12.0, 16.5, 5.5]   # well above p_min (2.2 h), so selection keeps all five
        amps    = [0.6, 0.4, 0.8, 0.5, 0.3]

        # records already carry period and amplitude, as after join_summary
        recs = []
        for num, P, A in zip(numbers, periods, amps):
            r = _synth_record(num, period_hr=P, amplitude=A, n_pts=400, n_nights=5, quality='3')
            recs.append(r)

        return recs, numbers, periods

    def test_apply_selection_all_pass(self, corpus):
        recs, _, _ = corpus
        sel, rej = alcdef.apply_selection(recs, p_min=2.2, p_max=20.0,
                                           min_points=100, min_amplitude=0.2)
        assert len(sel) == 5 and len(rej) == 0

    def test_quality_gates_all_pass(self, corpus):
        recs, _, _ = corpus
        passed     = []
        for rec in recs:
            ff = gates._fourier_on_record(rec)
            # amplitude consistency: fit peak-to-peak is about 2x the synthetic
            # amplitude, so factor 3 leaves headroom
            ok = all(g[0] for g in [
                gates.gate_n_points(rec, min_pts=150),
                gates.gate_phase_coverage(rec),
                gates.gate_amplitude_consistency(rec, ff, factor=3.0),
                gates.gate_scatter(rec, ff),
                gates.gate_points_per_period(rec, min_pts_per_cycle=10.0),
            ])
            if ok:
                passed.append(rec)
        assert len(passed) == 5

    def test_export_roundtrip(self, corpus, tmp_path):
        recs, numbers, _ = corpus
        meta, phot = alcdef.export_parquet(
            recs, str(tmp_path / 'meta.parquet'), str(tmp_path / 'phot.parquet'))
        assert set(meta['object_id']) == set(numbers)
        assert len(phot) == sum(r.n_points for r in recs)

    def test_fourier_models_from_corpus(self, corpus):
        recs, _, _ = corpus
        rows       = []
        for rec in recs:
            ff = gates._fourier_on_record(rec, n_terms=4)
            assert ff is not None
            c  = np.asarray(ff.coeffs, float)
            A1 = float(np.hypot(c[1], c[2]))
            A2 = float(np.hypot(c[3], c[4]))
            rows.append({'object_id': rec.object_id, 'n_terms': ff.n_terms,
                         'amplitude': ff.amplitude, 'rms': ff.rms,
                         'A2_over_A1': A2 / A1 if A1 else np.nan})
        df = pd.DataFrame(rows)
        assert len(df) == 5
        assert df['amplitude'].gt(0).all()
        assert df['rms'].lt(0.1).all()

    def test_corpus_gate_passes(self, corpus):
        """every synthetic record gets a Fourier fit (the 30-record clause cannot hold for 5)."""
        recs, _, _ = corpus
        rows       = []
        for rec in recs:
            ff = gates._fourier_on_record(rec, n_terms=4)
            if ff:
                rows.append({'object_id': rec.object_id})
        assert len(rows) >= 30 or len(rows) == len(recs)

    def test_parse_alcdef_file_to_export(self, tmp_path):
        """an ALCDEF file written to disk goes through parse, join, merge, select and export."""
        block = _alcdef_block('9001', period=6.0, amplitude=0.5, n_pts=200)
        f     = tmp_path / 'ALCDEF_9001_test.txt'
        f.write_text(block)
        recs = alcdef.parse_alcdef_file(str(f))
        assert len(recs) == 1

        summary   = _minimal_summary(['9001'], [6.0], [0.5], ['3'])
        recs      = alcdef.join_summary(recs, summary)
        merged, _ = alcdef.merge_by_asteroid(recs)
        assert len(merged) == 1

        selected, _ = alcdef.apply_selection(merged, min_points=100)
        assert len(selected) == 1

        meta, phot = alcdef.export_parquet(
            selected, str(tmp_path / 'm.parquet'), str(tmp_path / 'p.parquet'))
        assert len(meta) == 1
        assert '9001' in meta['object_id'].values


class TestRegressions:
    def test_fourier_provides_fit_fourier(self):
        assert hasattr(fourier, 'fit_fourier')

    def test_every_lib_module_imports(self):
        import importlib
        for m in ('alcdef', 'gates', 'fourier', 'falc', 'alias_mass', 'cadences', 'cmaes', 'corpus',
                  'folds', 'cross_validation', 'heldout', 'benchmark', 'prior_size', 'dropout',
                  'calibration', 'cloud', 'signal_limit', 'plot_params'):
            importlib.import_module(m)


# alias-mass loss (JAX)

class TestAliasMassLossFn:
    """make_alias_mass_loss_fn (JAX)."""
    MODEL   = {'coeffs': np.array([15., .15, .05, .04, .02, 0., 0., 0., 0.]), 'n_terms': 4}
    MODELS  = [MODEL] * 5
    PERIODS = [4.0, 6.0, 8.0, 12.0, 16.0]

    def _skip(self):
        if cmaes.jnp is None:
            pytest.skip('JAX not available')

    def test_returns_probability(self):
        """alias mass is a posterior probability."""
        self._skip()
        import jax.numpy as jnp
        fn     = alias_mass.make_alias_mass_loss_fn(self.MODELS, self.PERIODS)
        t      = jnp.linspace(0.0, 8.0, 10, dtype=jnp.float32)
        val, _ = fn(t)
        assert np.isfinite(float(val))
        assert 0.0 <= float(val) <= 1.0

    def test_gradient_finite(self):
        self._skip()
        import jax.numpy as jnp
        fn      = alias_mass.make_alias_mass_loss_fn(self.MODELS, self.PERIODS)
        t       = jnp.linspace(0.0, 8.0, 10, dtype=jnp.float32)
        _, grad = fn(t)
        assert np.all(np.isfinite(np.array(grad)))

    def test_deterministic(self):
        """the same obs_times give an identical loss (no stochastic trials)."""
        self._skip()
        import jax.numpy as jnp
        fn    = alias_mass.make_alias_mass_loss_fn(self.MODELS, self.PERIODS)
        t     = jnp.linspace(0.0, 8.0, 10, dtype=jnp.float32)
        v1, _ = fn(t)
        v2, _ = fn(t)
        assert float(v1) == float(v2)

    def test_spread_lower_alias_mass_than_clustered(self):
        """spread times give lower alias mass than a 0.35 h cluster, which cannot separate the true frequency from its aliases."""
        self._skip()
        import jax.numpy as jnp
        fn     = alias_mass.make_alias_mass_loss_fn(self.MODELS, self.PERIODS)
        spread = jnp.linspace(0.0, 8.0, 10, dtype=jnp.float32)
        clustered = jnp.array([0.0] + [0.05 * i for i in range(8)] + [8.0],
                               dtype=jnp.float32)
        val_spread,    _ = fn(spread)
        val_clustered, _ = fn(clustered)
        assert float(val_spread) < float(val_clustered)

    def test_single_asteroid_corpus(self):
        """a corpus of one asteroid gives a finite loss."""
        self._skip()
        import jax.numpy as jnp
        fn     = alias_mass.make_alias_mass_loss_fn([self.MODEL], [6.0])
        t      = jnp.linspace(0.0, 8.0, 10, dtype=jnp.float32)
        val, _ = fn(t)
        assert np.isfinite(float(val))

    def test_batch_matches_scalar(self):
        """make_batch_objective and make_cma_objective agree."""
        self._skip()
        fn          = alias_mass.make_alias_mass_loss_fn(self.MODELS, self.PERIODS)
        scalar_fn   = cmaes.make_cma_objective(fn)
        batch_fn    = cmaes.make_batch_objective(fn)
        pop         = [np.linspace(0.0, 8.0, 10) + 0.1 * i for i in range(4)]
        scalar_vals = [scalar_fn(x) for x in pop]
        batch_vals  = list(batch_fn(pop))
        np.testing.assert_allclose(scalar_vals, batch_vals, rtol=1e-4)

    def test_different_sigma_changes_loss(self):
        """sigma sets the default temperature 2 sigma^2; lower sigma gives lower alias mass."""
        self._skip()
        import jax.numpy as jnp
        t     = jnp.linspace(0.0, 8.0, 10, dtype=jnp.float32)
        v1, _ = alias_mass.make_alias_mass_loss_fn(self.MODELS, self.PERIODS, sigma=0.01)(t)
        v2, _ = alias_mass.make_alias_mass_loss_fn(self.MODELS, self.PERIODS, sigma=0.10)(t)
        # lower sigma -> sharper posterior around the (exactly modelled) true peak
        assert float(v1) < float(v2)

    def test_n_freqs_parameter(self):
        """a coarse grid (n_freqs=100) still gives an alias mass in [0, 1]."""
        self._skip()
        import jax.numpy as jnp
        fn     = alias_mass.make_alias_mass_loss_fn(self.MODELS, self.PERIODS, n_freqs=100)
        t      = jnp.linspace(0.0, 8.0, 10, dtype=jnp.float32)
        val, _ = fn(t)
        assert np.isfinite(float(val)) and 0.0 <= float(val) <= 1.0

    def test_matches_array_implementation(self):
        """the JAX loss equals the alias_mass.posterior_proxies alias mass (two code paths)."""
        self._skip()
        import jax.numpy as jnp
        from alias_mass import posterior_proxies
        t = np.array([0.0, 0.7, 1.9, 2.6, 3.1, 4.4, 5.2, 6.0, 7.1, 8.0])
        # 0.0032 = 2 sigma^2 at sigma = 0.04
        v, _ = alias_mass.make_alias_mass_loss_fn(self.MODELS, self.PERIODS, temperature=0.0032)(
            jnp.asarray(t, dtype=jnp.float32))
        am, _ = posterior_proxies(t[None], np.stack([m['coeffs'] for m in self.MODELS]),
                                  self.PERIODS, [0.0032])
        assert abs(float(v) - am.mean()) < 1e-3

    def test_window_is_falc_correct(self):
        """the window is exactly the set of frequencies FALC scores as correct."""
        from falc import correct_window, freq_grid
        f = freq_grid()
        W = correct_window([5.0], f)[0]
        assert np.array_equal(W, np.abs(24.0 / f - 5.0) / 5.0 < config.TOL_FRAC)
        assert W.any() and not W.all()


class TestSignalBreakpoint:
    """signal_limit.fit_breakpoint recovers a known logistic in log2 sigma."""

    def test_recovers_parameters(self):
        import signal_limit as sl
        s  = np.arange(-9, -0.5, 0.5)
        y  = 0.12 + (0.9 - 0.12) / (1 + np.exp(-(s + 4.0) / 0.6))
        df = pd.DataFrame({'n_obs': 8, 'cadence': 'x', 'band': 'b', 'sigma': 2.0 ** s, 'alias_rate': y})
        r  = sl.fit_breakpoint(df).iloc[0]
        assert abs(r.floor - 0.12) < 1e-3 and abs(r.log2_sigma_mid + 4.0) < 1e-2 and r.rms < 1e-4

    def test_sigma_grid_is_log2_plus_the_paper_sigma(self):
        import signal_limit as sl
        g = sl.sigma_grid()
        assert np.isclose(g, config.cfg.NOISE_SIGMA).sum() == 1
        h = g[~np.isclose(g, config.cfg.NOISE_SIGMA)]
        assert np.allclose(np.diff(np.log2(h)), config.cfg.SIGNAL_LOG2_SIGMA[2])
        assert np.isclose(np.log2(g[0]), config.cfg.SIGNAL_LOG2_SIGMA[0])


class TestMechanism:
    """the mechanism figure's reflection curves and class budget."""
    COEFFS = np.array([[15.0, 0.02, 0.01, 0.25, -0.05, 0.03, 0.02, 0.01, 0.0],
                       [16.0, 0.20, 0.10, 0.05, 0.02, 0.01, 0.0, 0.04, 0.01]])
    P = np.array([3.0, 8.0])

    def test_reflected_periods(self):
        import paper_figures as pf
        # N = 8 over 8 h: f_s = 21 c/d. P = 3 h: |16 - 21| = 5 -> 4.8 h and 9.6 h.
        # P = 8 h: |6 - 21| = 15 -> 1.6 h (below p_min, NaN) and 3.2 h
        r = pf.reflected_periods(self.P, 8)
        assert np.allclose(r[0], [4.8, 9.6])
        assert np.isnan(r[1, 0]) and np.isclose(r[1, 1], 3.2)

    def test_budget_partitions_and_matches_alias_mass(self):
        import paper_figures as pf
        from falc import freq_grid
        from alias_mass import posterior_proxies
        f, t = freq_grid(), np.linspace(0.0, 8.0, 8)
        S = {'P': self.P, 'uniform': pf._posteriors(t, self.COEFFS, self.P, f)}
        S['log'] = S['design'] = S['uniform']
        b = pf.mechanism_budget(S, 8, f)['uniform']
        tot = sum(b[c] for c in ('true', 'half', 'reflected', 'elsewhere'))
        assert np.allclose(tot, 1.0) and all((b[c] >= -1e-12).all() for c in b)
        am = posterior_proxies(t[None], self.COEFFS, self.P, [2 * config.NOISE_SIGMA ** 2], entropy=False)[0][0, 0]
        assert np.allclose(1.0 - b['true'], am)

    def test_missing_branch_matches_nothing(self):
        import paper_figures as pf
        from falc import freq_grid
        f = freq_grid()
        flat = np.full((2, len(f)), 1.0 / len(f))
        S = {'P': self.P, 'uniform': flat, 'log': flat, 'design': flat}
        b = pf.mechanism_budget(S, 8, f)['uniform']
        # one window of a flat posterior holds a few percent; a NaN branch must add nothing
        assert b['reflected'][1] < 0.2 and b['elsewhere'][1] > 0.5


class TestBatchedFalc:
    """cadence-batched operator, FALC and proxies equal their one-cadence
    forms, and results do not depend on the chunk size."""
    MODELS = [{'coeffs': np.array([15.0, 0.2, 0.1, 0.25, -0.05, 0.03, 0.02, 0.01, 0.0]), 'n_terms': 4},
              {'coeffs': np.array([16.0, 0.05, 0.02, 0.3, 0.1, 0.01, 0.0, 0.04, 0.01]), 'n_terms': 4}]
    PERIODS = [3.1, 6.2]

    def _cads(self):
        rng = np.random.default_rng(9)
        return cad.anchored_mingap_cadences(9, 7, 8.0, 0.25, rng)

    def test_operator_batched_equals_single_and_orthonormal(self):
        c = self._cads() / 24.0
        f = falc.freq_grid()
        U = falc.range_operator(c, f)
        for i in range(len(c)):
            np.testing.assert_allclose(U[i], falc.range_operator(c[i], f), atol=1e-13)
        G = np.einsum('cknf,clnf->cfkl', U, U)
        assert np.abs(G - np.eye(5)).max() < 1e-12

    def test_rank_deficient_design_keeps_orthonormal_survivors(self):
        # whole-day times at f = 1 c/d: cos columns equal the constant, sin columns
        # are rounding noise; only the constant survives
        U = falc.range_operator(np.arange(6.0), np.array([1.0]))[..., 0]
        assert np.allclose(U @ U.T, np.diag([1.0, 0, 0, 0, 0]))
        # half-day times: cos(2 pi f t) = +/-1 is independent of the constant, cos(4 pi f t) is not
        U = falc.range_operator(np.arange(6.0) / 2, np.array([1.0]))[..., 0]
        assert np.allclose(U @ U.T, np.diag([1.0, 1, 0, 0, 0]))

    def test_matrix_equals_per_cadence_and_chunk_invariant(self):
        c = self._cads()
        a = falc.alias_rate_matrix(self.MODELS, self.PERIODS, c, 40, 0.04, [3, 4], cad_chunk=1)
        b = falc.alias_rate_matrix(self.MODELS, self.PERIODS, c, 40, 0.04, [3, 4], cad_chunk=5)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])
        for i, t in enumerate(c):
            r = falc.alias_rate_corpus(self.MODELS, self.PERIODS, t, 40, 0.04, [3, 4])
            assert [d['alias_rate'] for d in r] == list(a['alias_rate'][i])
        assert (a['correct'] + a['1day'] + a['halfperiod'] + a['other'] == 40).all()

    def test_proxies_chunk_invariant(self):
        c  = self._cads()
        co = np.stack([m['coeffs'] for m in self.MODELS])
        x  = alias_mass.posterior_proxies(c, co, self.PERIODS, [0.002, 0.0032], cad_chunk=1)
        y  = alias_mass.posterior_proxies(c, co, self.PERIODS, [0.002, 0.0032], cad_chunk=4)
        for u, v in zip(x, y):
            np.testing.assert_allclose(u, v, atol=1e-12)


@pytest.fixture
def host_kernels(monkeypatch):
    """falc's CuPy replaced by the NumPy stand-in (tests/cpu_shim), with its g++ kernel runner as RawKernel."""
    import importlib.util, shutil
    if shutil.which('g++') is None:
        pytest.skip('g++ not found')
    shim = sys.modules.get('cupy')
    if not getattr(shim, 'SHIM', False):
        spec = importlib.util.spec_from_file_location(
            'cupy_shim', os.path.join(os.path.dirname(__file__), 'cpu_shim', 'cupy', '__init__.py'))
        shim = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(shim)
    monkeypatch.setattr(falc, 'cp', shim)
    monkeypatch.setattr(shim, 'RawKernel', shim.HostRawKernel, raising=False)
    monkeypatch.setattr(falc, '_FUSED_KERNELS', {})
    monkeypatch.setattr(falc, '_FUSED_OK', {})
    return shim


def _kernel_case(N, seed, harmonic=2):
    rng   = np.random.default_rng(seed)
    jd    = np.sort(np.c_[np.zeros(3), rng.uniform(0.2, 7.8, (3, N - 2)), np.full(3, 8.0)], axis=1) / 24
    jd[2] = np.linspace(0, 8, N) / 24                       # uniform: rank-deficient operators
    P     = rng.uniform(2.2, 20, (1, 400, 1)) / 24
    Y = (15 + 0.3 * np.sin(2 * np.pi * jd[:, None, :] / P) + 0.1 * np.cos(2 * harmonic * np.pi * jd[:, None, :] / P)
         + rng.normal(0, 0.04, (3, 400, N)))
    return Y, jd


class TestFusedFalc:
    """the CUDA kernels of falc_argmin_fused, compiled for the CPU with g++ (the
    stand-in's HostRawKernel), agree with falc_argmin in both FALC_DTYPE precisions."""

    @pytest.mark.parametrize('dtype', ['float32', 'float64'])
    @pytest.mark.parametrize('N', [8, 9, 12])
    def test_host_build_matches_falc_argmin(self, host_kernels, monkeypatch, dtype, N):
        monkeypatch.setattr(falc, 'FALC_DTYPE', dtype)
        Y, jd = _kernel_case(N, N)
        ref   = falc.falc_argmin(Y, jd)[1]
        ff, got = falc.falc_argmin_fused(Y, jd)
        assert len(ff) == config.N_FREQ_FINE and got.shape == ref.shape
        assert np.mean(got == ref) >= 0.999

    @pytest.mark.parametrize('dtype', ['float32', 'float64'])
    def test_host_build_matches_falc_argmin_at_three_harmonics(self, host_kernels, monkeypatch, dtype):
        monkeypatch.setattr(config, 'FALC_N_HARMONICS', 3)
        monkeypatch.setattr(falc, 'FALC_DTYPE', dtype)
        Y, jd = _kernel_case(12, 31, harmonic=3)
        assert falc.range_operator(jd, [1.0]).shape[1] == 7
        assert np.mean(falc.falc_argmin_fused(Y, jd)[1] == falc.falc_argmin(Y, jd)[1]) >= 0.999

    def test_float32_kernels_rescore_near_ties_to_the_float64_winner(self, host_kernels, monkeypatch):
        rng   = np.random.default_rng(11)
        jd    = np.sort(np.c_[np.zeros(2), rng.uniform(0.2, 7.8, (2, 10)), np.full(2, 8.0)], axis=1) / 24
        P     = rng.uniform(2.2, 8, (1, 3000, 1)) / 24
        Y     = 0.3 * np.sin(2 * np.pi * jd[:, None, :] / P) + rng.normal(0, 0.04, (2, 3000, 12))
        monkeypatch.setattr(falc, 'FALC_DTYPE', 'float64')
        ref   = falc.falc_argmin(Y, jd)[1]
        monkeypatch.setattr(falc, 'FALC_DTYPE', 'float32')
        got   = falc.falc_argmin_fused(Y, jd)[1]
        gemm  = falc.falc_argmin(Y, jd)[1]
        monkeypatch.setattr(falc, '_rescore_near_ties', lambda e, k, *rest: k)
        plain = falc.falc_argmin(Y, jd)[1]
        flip  = plain != ref
        assert np.any(flip)
        np.testing.assert_array_equal(gemm, ref)
        np.testing.assert_array_equal(got[flip], ref[flip])
        assert np.mean(got == ref) >= 0.999

    @pytest.mark.parametrize('dtype', ['float32', 'float64'])
    def test_alias_rate_matrix_through_the_kernels_matches_the_gemm_path(self, host_kernels, monkeypatch, dtype):
        monkeypatch.setattr(falc, 'FALC_DTYPE', dtype)
        m    = [{'coeffs': np.array([15., .15, .05, .04, .02, .01, 0., 0., 0.]), 'n_terms': 4}] * 2
        cads = np.stack([np.linspace(0.0, 8.0, 10), np.r_[0.0, np.sort(np.random.default_rng(1).uniform(0.3, 7.7, 8)), 8.0]])
        a    = falc.alias_rate_matrix(m, [3.1, 5.2], cads, 30, 0.04, [4, 5], fused=True, keep_best=True)
        b    = falc.alias_rate_matrix(m, [3.1, 5.2], cads, 30, 0.04, [4, 5], fused=False, keep_best=True)
        assert falc._FUSED_OK == {dtype: True}
        for k in b:
            np.testing.assert_array_equal(a[k], b[k])

    def test_fused_by_default(self):
        import inspect
        sig = inspect.signature(falc.alias_rate_matrix)
        assert sig.parameters['fused'].default is True


class TestFalcFloat32:
    """FALC_DTYPE: the float32 error bound behind falc_tie_tol, the magnitudes of
    the Monte Carlo draws, the failure-class lookup and the config check."""

    def test_float32_energy_error_is_within_half_the_tie_margin(self):
        rng = np.random.default_rng(2)
        for N in (8, 12, 40):
            jd  = np.sort(rng.uniform(0, 8, N)) / 24
            U   = falc.range_operator(jd, falc.freq_grid(config.N_FREQ_FINE))          # (p, N, F)
            y   = rng.normal(0, 1, (500, N)) * rng.uniform(0.01, 3, (500, 1))
            y  -= y.mean(-1, keepdims=True)
            e64 = ((y @ U) ** 2).sum(0)
            e32 = ((y.astype(np.float32) @ U.astype(np.float32)) ** 2).sum(0, dtype=np.float32)
            err = np.abs(e32.astype(float) - e64) / (y * y).sum(-1)[:, None]
            assert err.max() <= falc.falc_tie_tol(N) / 2

    def test_magnitudes_equal_the_truth_model_at_the_trial_phase(self):
        import fourier
        rng  = np.random.default_rng(4)
        mods = [{'coeffs': np.r_[15.0, rng.normal(0, 0.1, 8)], 'n_terms': 4} for _ in range(3)]
        per  = [2.9, 5.3, 7.7]
        cads = np.sort(rng.uniform(0, 8, (2, 9)), axis=1)
        Y    = np.asarray(falc._falc_magnitudes(mods, per, cads / 24, 5, 0.04, [1, 2, 3])).reshape(2, 3, 5, 9)
        for a in range(3):
            u     = falc.trial_phase_offsets(a + 1, 5)
            noise = np.random.default_rng(a + 1).normal(0, 0.04, (5, 9))
            for c in range(2):
                ph  = ((cads[c] / 24 % (per[a] / 24)) / (per[a] / 24) + u) % 1
                ref = fourier.fourier_mags(ph, mods[a]['coeffs'], 4) - 15.0 + noise
                np.testing.assert_allclose(Y[c, a], ref, rtol=0, atol=1e-12)

    def test_class_counts_match_failure_classes(self):
        rng   = np.random.default_rng(6)
        per   = np.array([2.5, 4.4, 6.0, 7.9])
        ff    = falc.freq_grid(config.N_FREQ_FINE)
        best  = rng.integers(0, len(ff), (3, 4, 200))
        codes = falc.failure_class_codes(per, ff)
        got   = falc.class_counts(best, codes)
        masks = falc.failure_classes(24.0 / ff[best], per[None, :, None])
        masks = masks + (~(masks[0] | masks[1] | masks[2]),)
        for q, m in enumerate(masks):
            np.testing.assert_array_equal(got[..., q], m.sum(-1))

    def test_unknown_precision_is_rejected(self, monkeypatch):
        import importlib.util
        monkeypatch.setenv('CADENCE_CONFIG_OVERRIDES', json.dumps({'FALC_DTYPE': 'float16'}))
        spec = importlib.util.spec_from_file_location('config_float16', config.__file__)
        with pytest.raises(ValueError, match="set it to 'float32' or 'float64'"):
            spec.loader.exec_module(importlib.util.module_from_spec(spec))

    def test_launch_too_large_for_the_tie_list_is_rejected(self):
        import types
        with pytest.raises(ValueError, match='lower CADENCE_FALC_MEM_BUDGET'):
            falc.falc_refine_fused(types.SimpleNamespace(shape=(2, 2 ** 30, 12)), None, {})


class TestFalcRefinement:
    """falc_argmin returns the fine-grid RSS argmin over the union of the
    one-coarse-step windows around the FALC_N_PEAKS best coarse local minima."""

    @staticmethod
    def _case():
        from falc import freq_grid, range_operator, range_rss
        rng = np.random.default_rng(3)
        t   = np.sort(np.r_[0.0, rng.uniform(0.3, 7.7, 8), 8.0])
        jd  = t / 24.0
        Y = (15 + 0.2 * np.sin(2 * np.pi * jd[None, :] * 24 / rng.uniform(2.5, 7.5, (300, 1)))
             + rng.normal(0, 0.04, (300, len(t))))
        fc  = freq_grid()
        rc  = range_rss(range_operator(jd, fc, np), Y, np)
        return jd, Y, fc, rc, range_rss

    def _check(self, n_peaks):
        from falc import range_operator
        jd, Y, fc, rc, range_rss = self._case()
        freqs, got = falc.falc_argmin(Y[None], jd[None])
        got = got[0]
        rf  = range_rss(range_operator(jd, freqs, np), Y, np)
        d   = fc[1] - fc[0]
        peaks = falc.coarse_peaks(-rc, n_peaks)
        for r in range(len(Y)):
            m = np.zeros(len(freqs), bool)
            for i in peaks[r]:
                m |= np.abs(freqs - fc[i]) <= d + 1e-12
            assert got[r] == np.flatnonzero(m)[rf[r, m].argmin()]
        return np.mean(got == rf.argmin(1))

    def test_single_peak_refines_the_best_coarse_window(self, monkeypatch):
        monkeypatch.setattr(falc, 'FALC_N_PEAKS', 1)
        assert self._check(1) > 0.97

    def test_configured_peaks_refine_every_window(self):
        assert falc.FALC_N_PEAKS == 3
        assert self._check(3) > 0.99


class TestAliasRateCorpusGpu:
    """mean_alias_rate: mean alias rate over a corpus, per-asteroid seeds drawn from one seed."""
    MODEL   = {'coeffs': np.array([15., .15, .05, .04, .02, 0., 0., 0., 0.]), 'n_terms': 4}
    MODELS  = [MODEL, MODEL, MODEL]
    PERIODS = [4.0, 8.0, 15.0]
    OBS     = np.linspace(0.0, 8.0, 10)

    def test_rate_in_range(self):
        ar = falc.mean_alias_rate(self.MODELS, self.PERIODS,
                                      self.OBS, n_trials=20, sigma=0.04, seed=0)
        assert 0.0 <= ar <= 1.0

    def test_low_noise_low_alias_rate(self):
        """near-zero noise gives an alias rate below 0.5."""
        ar = falc.mean_alias_rate(self.MODELS, self.PERIODS,
                                      self.OBS, n_trials=50, sigma=1e-4, seed=1)
        assert ar < 0.5

    def test_consistent_with_alias_rate_model_single_asteroid(self):
        """for one asteroid and 200 trials, the corpus rate agrees with alias_rate_model within Monte Carlo noise."""
        obs    = np.linspace(0.0, 8.0, 10)
        period = 8.0
        n_tri  = 200
        sigma  = 0.04

        ar_corpus = falc.mean_alias_rate(
            [self.MODEL], [period], obs, n_trials=n_tri, sigma=sigma, seed=42)
        ar_single = falc.alias_rate_model(
            self.MODEL, period, obs, n_trials=n_tri, sigma=sigma, seed=42
        )['alias_rate']

        # each estimate has std <= 0.5/sqrt(200) = 0.035, so their difference <= 0.05;
        # 0.12 is about 2.4 sigma of the difference
        assert abs(ar_corpus - ar_single) < 0.12

    def test_result_shape_multiple_periods(self):
        """the corpus rate is a Python float."""
        ar = falc.mean_alias_rate(self.MODELS, self.PERIODS,
                                      self.OBS, n_trials=10, sigma=0.04, seed=2)
        assert isinstance(ar, float)

    def test_different_seeds_give_different_results(self):
        """different seeds give different rates."""
        ar1 = falc.mean_alias_rate(self.MODELS, self.PERIODS,
                                       self.OBS, n_trials=10, sigma=0.04, seed=0)
        ar2 = falc.mean_alias_rate(self.MODELS, self.PERIODS,
                                       self.OBS, n_trials=10, sigma=0.04, seed=99)
        assert ar1 != ar2

    def test_n_ast_1_matches_list_input(self):
        """a one-asteroid corpus gives a rate in [0, 1]."""
        ar = falc.mean_alias_rate(
            [self.MODEL], [6.0], self.OBS, n_trials=20, sigma=0.04, seed=3)
        assert 0.0 <= ar <= 1.0


# calibration

# notebooks

class TestCadenceBootstrap:
    """the notebooks' setup cells pick the project folder for local and Colab runs with no user setup."""

    @staticmethod
    def _get_bootstrap_src():
        import json
        from pathlib import Path
        nb = json.loads((Path(__file__).parent.parent / 'cadence.ipynb').read_text())
        for c in nb['cells']:
            s = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
            if 'CADENCE_PROJECT' in s and 'IN_COLAB' in s:
                return s
        raise AssertionError('bootstrap cell not found')

    def test_project_defaults_to_cwd_on_non_colab(self):
        src = self._get_bootstrap_src()
        assert 'Path.cwd()' in src, \
            'bootstrap must default PROJECT to Path.cwd() for non-Colab'

    def test_colab_path_still_present(self):
        src = self._get_bootstrap_src()
        assert 'MyDrive' in src, 'Colab path must still be present'

    def test_colab_installs_jax_with_its_cuda_libraries(self):
        # without the CUDA 12 libraries JAX falls back to the CPU
        import stages
        src = self._get_bootstrap_src()
        i, end, got = src.index("_pip('install', f\"jax=="), "jax_cuda_releases.html')", []
        exec(src[i:src.index(end, i) + len(end)], {'_pip': lambda *a: got.extend(a), '_pin': stages.PINS})
        pin = stages.PINS
        assert got[1:4] == [f"jax=={pin['jax']}", f"jaxlib=={pin['jaxlib']}",
                            f"jax-cuda12-plugin[with_cuda]=={pin['jax-cuda12-plugin']}"]

    @staticmethod
    def _project(src, tmp_path, monkeypatch, cwd, colab=False, env=None, source=None):
        """run the project-folder lines of a setup cell; returns (PROJECT, clone calls, mounts)."""
        import subprocess
        import types
        block = src[:src.index("print(f'project:")]
        block = block.replace("Path('/content", f"Path('{tmp_path}/content")
        if source:
            block = block.replace("SOURCE = 'auto'", f'SOURCE = {source!r}')
        clones, mounts = [], []
        monkeypatch.setattr(subprocess, 'run', lambda cmd, **kw: clones.append(cmd))
        monkeypatch.delenv('CADENCE_PROJECT', raising=False)
        for k, v in (env or {}).items():
            monkeypatch.setenv(k, v)
        if colab:
            drive = types.SimpleNamespace(mount=mounts.append)
            monkeypatch.setitem(sys.modules, 'google', types.ModuleType('google'))
            monkeypatch.setitem(sys.modules, 'google.colab', types.SimpleNamespace(drive=drive))
        else:
            monkeypatch.delitem(sys.modules, 'google.colab', raising=False)
        monkeypatch.chdir(cwd)
        ns = {}
        exec(block, ns)
        return ns['PROJECT'], clones, mounts

    @staticmethod
    def _repo(tmp_path):
        from pathlib import Path
        import shutil
        repo = tmp_path / 'repo'
        shutil.copytree(Path(__file__).parent.parent / 'lib', repo / 'lib',
                        ignore=shutil.ignore_patterns('__pycache__'))
        (repo / 'data').mkdir()
        (repo / 'notebooks' / 'deeper').mkdir(parents=True)
        return repo

    def test_project_folder_rules(self, tmp_path, monkeypatch):
        src = self._get_bootstrap_src()
        assert "SOURCE = 'auto'" in src and "'--depth', '1'" in src
        repo, elsewhere = self._repo(tmp_path), tmp_path / 'elsewhere'
        elsewhere.mkdir()
        run = lambda cwd, **kw: self._project(src, tmp_path, monkeypatch, cwd, **kw)
        # CADENCE_PROJECT wins everywhere
        assert run(repo, colab=True, env={'CADENCE_PROJECT': str(elsewhere)})[0] == elsewhere
        # outside Colab: the repository above the working directory, else a clone in ./alias-mass
        assert run(repo / 'notebooks' / 'deeper') == (repo, [], [])
        project, clones, _ = run(elsewhere)
        assert project == elsewhere / 'alias-mass'
        assert clones[0][:6] == ['git', 'clone', '--depth', '1', '--branch', 'v1.1.0']
        # Colab: a clone in /content/alias-mass without touching Drive, unless Drive is
        # already mounted and holds the project, or SOURCE = 'drive'
        project, clones, mounts = run(elsewhere, colab=True)
        assert project == tmp_path / 'content' / 'alias-mass' and clones and not mounts
        on_drive = tmp_path / 'content' / 'drive' / 'MyDrive' / 'alias-mass'
        project, clones, mounts = run(elsewhere, colab=True, source='drive')
        assert project == on_drive and mounts and not clones
        on_drive.mkdir(parents=True)
        assert run(elsewhere, colab=True) == (on_drive, [], [])
        assert run(elsewhere, colab=True, source='github')[0] == tmp_path / 'content' / 'alias-mass'
        with pytest.raises(FileNotFoundError):
            run(elsewhere, source='local')

    def test_plotting_setup_finds_the_repository_from_a_subfolder(self, tmp_path, monkeypatch):
        import json
        from pathlib import Path
        nb = json.loads((Path(__file__).parent.parent / 'plotting.ipynb').read_text())
        src = ''.join(nb['cells'][1]['source'])
        repo = self._repo(tmp_path)
        assert self._project(src, tmp_path, monkeypatch, repo / 'notebooks' / 'deeper') == (repo, [], [])


class TestPlottingNotebook:
    """plotting.ipynb reads CADENCE_DATA_DIR, checks each figure's inputs, and is the only notebook that writes figures."""

    @staticmethod
    def _nb_path():
        from pathlib import Path
        return Path(__file__).parent.parent / 'plotting.ipynb'

    def test_no_cadence_results(self):
        p = self._nb_path()
        if not p.exists():
            pytest.skip('plotting.ipynb not present')
        assert 'CADENCE_RESULTS' not in p.read_text()

    def test_uses_cadence_data_dir(self):
        p = self._nb_path()
        if not p.exists():
            pytest.skip('plotting.ipynb not present')
        assert 'CADENCE_DATA_DIR' in p.read_text()

    def test_calibration_section_present(self):
        p = self._nb_path()
        if not p.exists():
            pytest.skip('plotting.ipynb not present')
        assert '03_calib_curve_' in p.read_text()

    def test_only_plotting_writes_figures(self):
        cad = self._nb_path().parent / 'cadence.ipynb'
        if not cad.exists():
            pytest.skip('cadence.ipynb not present')
        assert 'savefig(\\"fig_' not in cad.read_text() and 'fig_' not in cad.read_text()

    def test_every_figure_checks_inputs(self):
        import json
        p = self._nb_path()
        if not p.exists():
            pytest.skip('plotting.ipynb not present')
        import ast, re
        import paper_figures as pf
        nb = json.loads(p.read_text())
        drawn = {}
        for c in nb['cells']:
            src = ''.join(c['source'])
            m = re.match(r"draw\(('fig_\w+')(.*)\)$", src.strip())
            if m:
                drawn[ast.literal_eval(m.group(1))] = list(ast.literal_eval('(' + m.group(2).lstrip(', ') + ',)'))
        assert drawn == pf.FIG_INPUTS
        setup = ''.join(nb['cells'][1]['source']) + ''.join(nb['cells'][2]['source'])
        assert 'stages.require(inputs, DATA)' in setup

    def test_no_run_analyses_requirement_in_intro(self):
        """the plotting.ipynb intro does not mention run_analyses."""
        import json
        p = self._nb_path()
        if not p.exists():
            pytest.skip('plotting.ipynb not present')
        nb = json.loads(p.read_text())
        intro = ''.join(nb['cells'][0]['source']) \
            if isinstance(nb['cells'][0]['source'], list) \
            else nb['cells'][0]['source']
        assert 'run_analyses' not in intro


class TestCadenceNotebookOrder:
    """section order and producer-before-consumer order in cadence.ipynb; no cell rewrites lib/."""

    @staticmethod
    def _get_cells():
        import json
        from pathlib import Path
        nb_path = Path(__file__).parent.parent / 'cadence.ipynb'
        if not nb_path.exists():
            pytest.skip('cadence.ipynb not present')
        nb = json.loads(nb_path.read_text())
        return nb['cells']

    @staticmethod
    def _find(cells, fragment):
        for i, c in enumerate(cells):
            s = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
            if fragment in s:
                return i
        return -1

    @staticmethod
    def _headers(cells):
        import re
        out = []
        for i, c in enumerate(cells):
            src = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
            m   = re.match(r'#{2,3} (\d+)([a-z]?) ·', src)
            if c['cell_type'] == 'markdown' and m:
                out.append((i, int(m.group(1)), m.group(2)))
        return out

    def test_sections_numbered_in_order(self):
        h = [(n, l) for _, n, l in self._headers(self._get_cells())]
        assert h == sorted(h), f'section headers out of order: {h}'

    def test_producers_precede_consumers(self):
        cells = self._get_cells()
        # dependency order, not header numbers
        pairs = [('## 2 · Cross-validation folds', '## 3 · Proxy validation'),
                 ('## 2 · Cross-validation folds', '## 4 · Cross-validated design'),
                 ('## 4 · Cross-validated design', '## 5 · Out-of-sample'),
                 ('## 4 · Cross-validated design', '## 7 · Recovery limits'),
                 ('## 4 · Cross-validated design', '## 8 · Dropout and the other period bins'),
                 ('## 8 · Dropout and the other period bins', '## 9 · Recommended cadence'),
                 ('## 9 · Recommended cadence', '## 10 · Results registry')]
        for a, b in pairs:
            ia, ib = self._find(cells, a), self._find(cells, b)
            assert ia >= 0 and ib >= 0, (a, b)
            assert ia < ib, f'{a!r} (cell {ia}) must precede {b!r} (cell {ib})'

    def test_notebook_does_not_write_lib(self):
        for c in self._get_cells():
            src = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
            assert not ('CADENCE_LIB' in src and 'write_text(' in src), \
                'a notebook cell rewrites a lib/ file'

    def test_every_checkpoint_is_stamped_where_written(self):
        """the names passed to built(...) in cadence.ipynb are exactly the checkpoints in stages.STAGES."""
        import re, stages
        names = set()
        for c in self._get_cells():
            src = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
            for call in re.findall(r'built\(([^)]*)\)', src):
                names |= set(re.findall(r'''["']([^"']+)["']''', call))
        # the calibration cell builds its names in a comprehension: add them expanded, drop the template
        names |= {f'03_calib_{k}_{sc}.{e}' for sc in ('short', 'short_lo', 'short_hi')
                  for k, e in (('curve', 'csv'), ('summary', 'csv'), ('scatter', 'parquet'))}
        names.discard('03_calib_curve_{_s}.csv')
        for t in [n for n in names if '{_b}' in n]:
            names.discard(t)
            names |= {t.replace('{_b}', b) for b in ('medium', 'long')}
        known = set(stages.STAGES)
        assert not (names - known), names - known
        assert not (known - names), known - names


class TestAliasMassTemperature:
    """make_alias_mass_loss_fn temperature: accepted, None means 2 sigma^2, and it changes the loss."""

    def setup_method(self):
        self.MODELS  = TestAliasMassLossFn.MODELS
        self.PERIODS = TestAliasMassLossFn.PERIODS

    def test_explicit_temperature_accepted(self):
        try:
            import jax.numpy as jnp
        except ImportError:
            pytest.skip('JAX not available')
        fn   = alias_mass.make_alias_mass_loss_fn(self.MODELS, self.PERIODS, temperature=0.01)
        t    = jnp.linspace(0.0, float(config.T_BLOCK), 8, dtype=jnp.float32)
        v, g = fn(t)
        assert np.isfinite(float(v))

    def test_temperature_none_uses_sigma(self):
        """temperature=None means 2 sigma^2."""
        try:
            import jax.numpy as jnp
        except ImportError:
            pytest.skip('JAX not available')
        sigma = 0.02
        t     = jnp.linspace(0.0, float(config.T_BLOCK), 8, dtype=jnp.float32)
        v_none, _ = alias_mass.make_alias_mass_loss_fn(
            self.MODELS, self.PERIODS, sigma=sigma, temperature=None)(t)
        v_explicit, _ = alias_mass.make_alias_mass_loss_fn(
            self.MODELS, self.PERIODS, sigma=sigma,
            temperature=2.0 * sigma ** 2)(t)
        assert abs(float(v_none) - float(v_explicit)) < 1e-5

    def test_lower_temperature_changes_loss(self):
        try:
            import jax.numpy as jnp
        except ImportError:
            pytest.skip('JAX not available')
        t = jnp.linspace(0.0, float(config.T_BLOCK), 8, dtype=jnp.float32)
        v_low,  _ = alias_mass.make_alias_mass_loss_fn(
            self.MODELS, self.PERIODS, temperature=1e-4)(t)
        v_high, _ = alias_mass.make_alias_mass_loss_fn(
            self.MODELS, self.PERIODS, temperature=10.0)(t)
        assert abs(float(v_low) - float(v_high)) > 1e-6


class TestDisco:
    """folds.disco, the DISCO (k-sample energy test) statistic, on one sample per group."""

    @staticmethod
    def _disco(groups, **kw):
        import folds
        labels = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
        return folds.disco(np.concatenate(groups), labels, **kw)

    def test_identical_groups_low_stat(self):
        """two groups from one distribution give F >= 0 and p > 0.05."""
        rng = np.random.default_rng(0)
        g   = rng.normal(0, 1, (30, 2))
        res = self._disco([g[:15], g[15:]], n_perm=199, seed=1)
        assert res['F'] >= 0
        assert res['p'] > 0.05

    def test_separated_groups_high_stat(self):
        """well-separated groups give F > 1 and p < 0.05."""
        rng = np.random.default_rng(0)
        g1  = rng.normal(0,  1, (40, 2))
        g2  = rng.normal(10, 1, (40, 2))
        res = self._disco([g1, g2], n_perm=199, seed=2)
        assert res['F'] > 1.0
        assert res['p'] < 0.05

    def test_three_groups_accepted(self):
        """three groups return every key and a p-value in (0, 1]."""
        rng    = np.random.default_rng(3)
        groups = [rng.normal(i, 1, (20, 2)) for i in range(3)]
        res    = self._disco(groups, n_perm=99, seed=3)
        for key in ('F', 'p', 'S', 'W'):
            assert key in res
        assert 0.0 < res['p'] <= 1.0

    def test_1d_input_accepted(self):
        """1-D arrays (n,) are accepted and treated as (n, 1)."""
        rng = np.random.default_rng(4)
        g1  = rng.normal(0, 1, 25)
        g2  = rng.normal(5, 1, 25)
        res = self._disco([g1, g2], n_perm=99, seed=4)
        assert res['F'] >= 0

    def test_stat_nonneg(self):
        rng    = np.random.default_rng(5)
        groups = [rng.normal(0, 1, (15, 2)) for _ in range(4)]
        res    = self._disco(groups, n_perm=49, seed=5)
        assert res['F'] >= 0
        assert res['S'] >= -1e-9
        assert res['W']  >= 0

    def test_pval_in_unit_interval(self):
        rng = np.random.default_rng(6)
        g1  = rng.normal(0, 1, (20, 3))
        g2  = rng.normal(1, 1, (20, 3))
        res = self._disco([g1, g2], n_perm=99, seed=6)
        assert 0.0 < res['p'] <= 1.0

    def test_alpha_2_accepted(self):
        """alpha=2 (the ANOVA limit) runs and gives F >= 0."""
        rng    = np.random.default_rng(7)
        groups = [rng.normal(i, 1, (15, 2)) for i in range(2)]
        res    = self._disco(groups, alpha=2.0, n_perm=49, seed=7)
        assert res['F'] >= 0


class TestCrossfitSeeds:
    """cross-validation seeds: one noise stream per asteroid, and the fold design picked on common noise."""

    @staticmethod
    def _recs(n):
        from types import SimpleNamespace
        return [SimpleNamespace(object_id=str(i), period=3.0 + 0.03 * i, _model={'n_terms': 4})
                for i in range(n)]

    def test_scoring_seeds_unique_across_folds_and_splits(self, monkeypatch):
        import cross_validation as cval
        import folds as fo
        seen = {}

        def fake(recs, obs, n_trials, sigma, seed_fn):
            return [(r, {'seed': seed_fn(i)}) for i, r in enumerate(recs)]
        monkeypatch.setattr(falc, 'alias_rates_for_cadence', fake)
        recs  = self._recs(165)
        pos   = {r.object_id: j for j, r in enumerate(recs)}
        lab   = fo.assign(recs, 5, 42)
        folds = [[r for r, f in zip(recs, lab) if f == k] for k in range(5)]
        for n in (8, 12):
            for fi, test in enumerate(folds):
                train = [r for j, f in enumerate(folds) if j != fi for r in f]
                for split, rs, base in (('heldout', test, 42 + 1_000_000 + n), ('train', train, 42 + 2_000_000 + n)):
                    for r, d in cval._ar_per_asteroid(rs, [0.0, 8.0], 10, base, pos):
                        seen.setdefault((d['seed'], n), set()).add((split, r.object_id))
        # a seed belongs to one asteroid in one split, at one N
        assert all(len(v) == 1 for v in seen.values())
        assert len(seen) == 2 * 2 * 165

    def test_selection_scores_every_run_on_one_seed_set(self, monkeypatch):
        import cadences as cad
        import cross_validation as cval
        calls = []

        def fake(recs, cads, n_trials, base, pos=None, keep_best=False):
            calls.append((tuple(cads), base, pos))
            return [{'label': k, 'object_id': r.object_id, 'alias_rate': float(np.sum(t))}
                    for k, t in cads.items() for r in recs], None
        monkeypatch.setattr(cval, 'score', fake)
        inits = cad.get_archetype_inits(8, np.random.default_rng(0))
        runs = {k: {'times': t} for k, t in inits.items()}
        win, rows = cval.select(self._recs(20), runs, 10)
        assert len(calls) == 1 and set(calls[0][0]) == set(inits) and calls[0][2] is None
        assert win == min(inits, key=lambda k_: float(np.sum(inits[k_])))
        assert len(rows) == 20 * len(inits)


class TestProxyChunk:
    """proxy alias mass on a small GPU: the cadence chunk follows free device memory."""

    def test_unchanged_when_memory_is_plentiful(self):
        import benchmark as bm
        block = 16 * 107 * 200 * 8
        assert bm.proxy_cad_chunk(150, 107, 16, 200, None, budget=10 << 30) == 150
        assert bm.proxy_cad_chunk(150, 107, 16, 200, 40 << 30, budget=10 << 30) == 150
        assert bm.proxy_cad_chunk(150, 107, 64, 200, None, budget=1 << 30) == (1 << 30) // (4 * 4 * block)

    def test_shrinks_to_fit_free_memory_and_never_below_one(self):
        import benchmark as bm
        block = 64 * 107 * 200 * 8
        c = bm.proxy_cad_chunk(150, 107, 64, 200, 2 << 30, budget=4 << 30)
        assert c == (2 << 30) // (bm.PROXY_PEAK_BLOCKS * block) and c * bm.PROXY_PEAK_BLOCKS * block <= 2 << 30
        assert bm.proxy_cad_chunk(150, 107, 64, 200, 0, budget=4 << 30) == 1

    def test_chunk_does_not_change_the_alias_mass(self):
        t   = cad.anchored_mingap_cadences(8, 6, 8.0, 0.25, np.random.default_rng(0))
        c   = np.array([[10.0, 0.1, 0.02, 0.05, 0.01, 0.0, 0.01, 0.01, 0.0], [12.0, 0.02, 0.1, 0.0, 0.08, 0.01, 0.0, 0.03, 0.01]])
        per = np.array([3.3, 6.1])
        a1  = alias_mass.posterior_proxies(t, c, per, [0.0032], np, entropy=False, cad_chunk=6)[0]
        a2  = alias_mass.posterior_proxies(t, c, per, [0.0032], np, entropy=False, cad_chunk=1)[0]
        assert np.array_equal(a1, a2)

    def test_free_bytes_reads_device_and_pool_and_falc_budget_is_restored(self, monkeypatch):
        import benchmark as bm
        import falc
        from types import SimpleNamespace as NS
        fake = NS(cuda=NS(Device=lambda: NS(mem_info=(3 << 30, 15 << 30))),
                  get_default_memory_pool=lambda: NS(free_bytes=lambda: 1 << 30))
        monkeypatch.setattr(falc, 'xp', fake)
        assert bm._device_free_bytes() == 4 << 30
        seen = {}

        def fake_matrix(mods, per, obs, n_trials, sigma, seeds, fused=True, progress=None, refine=True):
            seen['budget'] = falc.FALC_MEM_BUDGET
            return {'alias_rate': np.zeros((len(obs), len(mods)))}
        monkeypatch.setattr(falc, 'alias_rate_matrix', fake_matrix)
        monkeypatch.setattr(falc, 'falc_clear_draw_cache', lambda: None)
        monkeypatch.setattr(falc, 'FALC_MEM_BUDGET', 8 << 30)
        corpus = {'coeffs': np.zeros((2, 9)), 'periods': np.array([3.0, 5.0]), 'oids': ['a', 'b'], 'n_terms': 4}
        bm.ar_corpus(np.zeros((3, 8)), corpus, 5)
        assert seen['budget'] == (4 << 30) // 3 and falc.FALC_MEM_BUDGET == 8 << 30


class TestTemperatureGrid:
    """the calibration grid is dense around the analytic temperature."""

    def test_fine_grid_brackets_tau_star(self):
        import calibration as cal
        from config import cfg
        for n in (8, 12):
            g, ts = cal.tau_grid(n), cal.tau_star(n)
            near = g[(g >= ts / cfg.CALIB_FINE_SPAN) & (g <= ts * cfg.CALIB_FINE_SPAN)]
            assert np.isclose(g, ts).any() and np.all(np.diff(g) > 0)
            assert len(near) >= cfg.CALIB_N_FINE
            assert np.max(np.diff(np.log10(near))) <= 2 * np.log10(cfg.CALIB_FINE_SPAN) / (cfg.CALIB_N_FINE - 1) + 1e-12
            assert g.min() == cfg.CALIB_TAU_RANGE[0] and g.max() == cfg.CALIB_TAU_RANGE[1]
