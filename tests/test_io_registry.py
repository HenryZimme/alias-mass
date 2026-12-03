"""Tests ALCDEF parsing and merging edge cases, console output, the results
registry, stage stamps, the paper tables writer, figure label placement and the
prior-size figure, on small inputs written to tmp_path.
"""
import contextlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests' / 'cpu_shim'), str(ROOT / 'lib')]
os.environ.setdefault('MPLBACKEND', 'Agg')

import alcdef
import config
import console
import paper_figures as pf
import paper_tables as pt
import reporting
import results
import stages


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    # progress lines and stage logs go to the test's own folder, not data/
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)


def _out(f, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = f(*a, **k)
    return r, buf.getvalue()


# ALCDEF parsing

def _block(number, extra=(), jd0=2459000.0, n=3):
    lines = ['STARTMETADATA', f'OBJECTNUMBER={number}', *extra, 'ENDMETADATA']
    lines += [f'DATA={jd0 + 0.01 * i:.5f}|{15 + 0.1 * i:.2f}|0.01' for i in range(n)]
    return lines


def test_parse_file_filters_blocks_by_number_and_keeps_non_numeric_ones(tmp_path):
    text = (['preamble line before any block'] + _block(150, ['PHASE=abc', 'OBSLATITUDE=north',
                                                               'OBSLONGITUDE=east', 'HMAG=12.5'])
            + _block(5) + _block('X12') + _block(170) + _block('Y7'))
    f = tmp_path / 'sessions.txt'
    f.write_text('\n'.join(text) + '\n')
    recs = alcdef.parse_alcdef_file(str(f), num_min=100, num_max=200)
    assert [r.object_number for r in recs] == ['150', 'X12', '170', 'Y7']
    first = recs[0]
    assert first.phase_angle is None and first.obs_lat is None and first.obs_lon is None
    assert first.h_mag == 12.5 and first.meta['PHASE'] == 'abc' and first.n_points == 3


def test_parse_file_drops_an_out_of_range_last_block(tmp_path):
    f = tmp_path / 'sessions.txt'
    f.write_text('\n'.join(_block(150) + _block(999)) + '\n')
    assert [r.object_number for r in alcdef.parse_alcdef_file(str(f), 100, 200)] == ['150']


def test_parse_worker_returns_the_error_instead_of_raising(tmp_path):
    d = tmp_path / 'a_directory.txt'
    d.mkdir()
    recs, err = alcdef._parse_file_worker((str(d), 0, 10))
    assert recs == [] and err.startswith(f'{d}: IsADirectoryError')


def _write_export(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / 'ALCDEF_150_a.txt').write_text('\n'.join(_block(150) + _block(151)) + '\n')
    (root / 'ALCDEF_160_b.txt').write_text('\n'.join(_block(160)) + '\n')
    (root / 'ALCDEF_5_c.txt').write_text('\n'.join(_block(5)) + '\n')
    (root / 'ALCDEF_170_d.txt').mkdir()      # matches the glob but does not parse


def test_extract_zip_writes_every_member(tmp_path):
    src = tmp_path / 'src'
    src.mkdir()
    (src / 'ALCDEF_150_a.txt').write_text('\n'.join(_block(150)))
    (src / 'readme.md').write_text('x')
    z = tmp_path / 'export.zip'
    with zipfile.ZipFile(z, 'w') as zf:
        for p in src.iterdir():
            zf.write(p, f'alcdef/{p.name}')
    out, printed = _out(alcdef.extract_alcdef_zip, str(z), str(tmp_path / 'raw'))
    assert out == str(tmp_path / 'raw')
    assert sorted(p.name for p in (tmp_path / 'raw' / 'alcdef').iterdir()) == ['ALCDEF_150_a.txt', 'readme.md']
    assert 'extract: 1 .txt files' in printed


@pytest.mark.parametrize('workers', [1, 2])
def test_load_directory_filters_by_file_number_and_reports_bad_files(tmp_path, workers):
    _write_export(tmp_path / 'raw')
    recs, printed = _out(alcdef.load_alcdef_directory, str(tmp_path / 'raw'), num_min=100, num_max=200,
                         n_workers=workers)
    assert [r.object_number for r in recs] == ['150', '151', '160']
    assert f'parse: 3 sessions from 3 of 4 files, {workers} workers' in printed
    assert 'warning: 1 files did not parse; first: ' in printed and 'IsADirectoryError' in printed


def test_load_directory_without_files_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match='no .txt files'):
        alcdef.load_alcdef_directory(str(tmp_path), verbose=False)


# LCDB summary and join

def test_load_summary_requires_the_number_header(tmp_path):
    f = tmp_path / 'lc_summary.csv'
    f.write_text('just,a,table\n1,2,3\n')
    with pytest.raises(ValueError, match="header row starting with 'Number' not found"):
        alcdef.load_summary(str(f))


def test_load_summary_renames_period_error_and_masks_sentinels(tmp_path):
    f = tmp_path / 'lc_summary.csv'
    f.write_text('LCDB summary\n\n'
                 '"Number","Name","Desig","Period","AmpMin","AmpMax","U","PErrMax"\n'
                 '"#","comment row","","","","","",""\n'
                 '"150"," Alpha ","","5.5","0.1","0.3","3","0.01"\n'
                 '"151","Beta","","-99","0.1","0.3","2","-99"\n')
    df, _ = _out(alcdef.load_summary, str(f))
    assert list(df.Number) == ['150', '151'] and df.Name.iloc[0] == 'Alpha'
    assert df.period_err.iloc[0] == 0.01 and np.isnan(df.period_err.iloc[1]) and np.isnan(df.period.iloc[1])
    assert 'AmpMin' not in df.columns and {'period', 'amplitude', 'quality'} <= set(df.columns)


def test_join_matches_by_designation_and_takes_the_first_duplicate():
    summary = pd.DataFrame({'Number': ['150', '150', ''], 'Name': ['A', 'A2', ''],
                            'Desig': ['', '', '2001 AB'], 'period': [5.0, 9.0, 7.0],
                            'period_err': [0.1, 0.2, np.nan], 'amplitude': [0.3, 0.4, 0.5],
                            'quality': ['3', '2', '3-']})
    by_num = alcdef.ALCDEFRecord(object_number='150')
    by_des = alcdef.ALCDEFRecord(mpcdesig='2001 AB')
    none   = alcdef.ALCDEFRecord(object_name='nobody')
    _, printed = _out(alcdef.join_summary, [by_num, by_des, none], summary)
    assert (by_num.period, by_num.period_err, by_num.quality) == (5.0, 0.1, '3')
    assert (by_des.period, by_des.period_err, by_des.quality) == (7.0, None, '3-')
    assert none.period is None
    assert 'join: 2 sessions matched to lcdb, 1 not' in printed


# merge and selection

def _session(site, jd0, n, period=None, **kw):
    r = alcdef.ALCDEFRecord(mpccode=site, differmags=False, reducedmags='NONE', magband='V',
                         period=period, **kw)
    jd = jd0 + np.arange(n) / 48.0           # one point per 30 min: one 15-min bin each
    r.data = pd.DataFrame({'jd': jd, 'mag': 15 + 0.01 * np.arange(n), 'magerr': 0.01})
    return r


def test_merge_groups_by_name_designation_or_block_and_drops_minority_sites():
    a1 = _session('703', 2459000.0, 4, object_name='Alpha')                # first session, no period
    a2 = _session('G96', 2459001.0, 10, period=5.5, object_name='Alpha')
    a3 = _session('703', 2459002.0, 3, period=6.0, object_name='Alpha')
    d  = _session('703', 2459000.0, 5, mpcdesig='2001 AB')
    b  = _session('703', 2459000.0, 5, lcblockid='blk9')
    merged, log = _out(alcdef.merge_by_asteroid, [a1, a2, a3, d, b])[0]
    assert [r.object_id for r in merged] == ['2001 AB', 'Alpha', 'blk9']
    alpha = merged[1]
    # G96 has 10 occupied bins against 7 at 703: the 703 sessions are dropped
    assert alpha is a2 and alpha.n_points == 10 and alpha.period == 5.5
    assert list(log.reason_category) == ['site_minority', 'site_minority']
    assert log.reason_detail.iloc[0] == 'SITE=MPC:703 (dominant=MPC:G96, bins=7 vs 10)'


def test_merge_fills_missing_fields_from_later_sessions():
    a1 = _session('703', 2459000.0, 4, object_name='Alpha')
    a2 = _session('703', 2459001.0, 4, period=5.5, object_name='Alpha')
    merged, log = alcdef.merge_by_asteroid([a1, a2], verbose=False)
    assert merged[0] is a1 and a1.period == 5.5 and a1.n_points == 8 and log.empty


def test_uncalibrated_when_flags_are_missing():
    assert alcdef.ALCDEFRecord(differmags=None, reducedmags='NONE').is_calibrated is False
    assert alcdef.ALCDEFRecord(differmags=False, reducedmags=None).is_calibrated is False


def test_selection_reasons_and_categories():
    pts = pd.DataFrame({'jd': np.arange(300.0), 'mag': 15.0, 'magerr': 0.01})
    recs = [alcdef.ALCDEFRecord(object_number=str(i), period=p, amplitude=a, quality=q, data=pts)
            for i, (p, a, q) in enumerate([(None, 0.3, '3'), (5.0, None, '3'), (5.0, 0.3, '3'),
                                           (5.0, 0.3, '2')])]
    sel, log = _out(alcdef.apply_selection, recs, required_quality='3')[0]
    assert [r.object_number for r in sel] == ['2']
    assert list(log.reasons) == ['period missing', 'amplitude missing', "quality '2' != '3'"]
    # an exact-code quality failure has no keyword of its own in the category list
    assert list(log.reason_category) == ['period_missing', 'amplitude_missing', 'other']


# console

def test_fmt_dt_ranges():
    assert [console.fmt_dt(s) for s in (4.24, 42.4, 252, 3900)] == ['4.2 s', '42 s', '4m 12s', '1h 05m']


def test_postfix_redraws_a_live_bar(capsys):
    b = console.bar(total=3, desc='x')
    b.last_print_t = 0.0
    console.postfix(b, 'where it is')
    b.close()
    assert 'where it is' in capsys.readouterr().out


def test_log_path_is_none_without_a_config(monkeypatch):
    monkeypatch.setitem(sys.modules, 'config', None)
    assert console._log_path() is None


def test_skip_replays_the_logged_lines(tmp_path):
    (tmp_path / '_stage_logs.json').write_text(json.dumps({'§3 calib': ['  line one', '  line two']}))
    _, printed = _out(console.skip, '§3 calib')
    assert printed == '§3 calib: current, skipped\n  line one\n  line two\n'
    _, printed = _out(console.skip, '§4 other', 'no inputs')
    assert printed == '§4 other: no inputs, skipped\n'


def test_skip_without_a_log_path_prints_only_the_header(monkeypatch):
    monkeypatch.setattr(console, '_log_path', lambda: None)
    assert _out(console.skip, '§3 calib')[1] == '§3 calib: current, skipped\n'


@pytest.mark.parametrize('exc, word', [(KeyboardInterrupt, 'stopped'), (ValueError, 'failed')])
def test_stage_reports_how_it_ended_and_restores_stdout(tmp_path, exc, word):
    def body():
        with console.stage('§5 x'):
            print('inside')
            raise exc()
    before = sys.stdout
    with pytest.raises(exc):
        _out(body)
    assert sys.stdout is before
    assert not (tmp_path / '_stage_logs.json').exists()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), pytest.raises(exc):
        body()
    assert buf.getvalue().splitlines()[-1].startswith(f'§5 x: {word} after ')


def test_stage_survives_an_unwritable_log(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path / 'missing' / 'dir')
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        with console.stage('§6 y'):
            print('work')
    assert buf.getvalue().splitlines()[-1].startswith('§6 y: done in ')


# results registry and stage stamps

def test_report_refuses_a_directory_source_without_a_stamp(tmp_path):
    (tmp_path / 'folder').mkdir()
    with pytest.raises(ValueError, match='folder is a directory with no stage stamp'):
        results.report('k', 1.0, sources=['folder'], data_dir=tmp_path, echo=False)


def test_line_for_applies_the_format():
    assert results.line_for('x', 0.12345, 0.1, 0.2, fmt='.2f') == 'x: 0.12 [0.10, 0.20]'


def test_record_with_a_missing_source_is_not_current(tmp_path):
    (tmp_path / 'a.csv').write_text('x\n1\n')
    rec = results.report('k', 1.0, sources=['a.csv'], data_dir=tmp_path, echo=False)
    (tmp_path / 'a.csv').unlink()
    assert results.is_current(rec, tmp_path) is False
    with pytest.raises(KeyError, match='k: no current record in results.jsonl'):
        results.get('k', tmp_path)


def test_progress_line_ignores_an_unwritable_folder(tmp_path):
    results.progress_line('3 of 4 done', tmp_path / 'missing')
    assert not (tmp_path / 'missing').exists()


def test_stamp_refuses_a_checkpoint_that_was_not_written(tmp_path):
    with pytest.raises(FileNotFoundError, match='stamp: 02_filtered_meta.parquet was not written'):
        stages.stamp(['02_filtered_meta.parquet'], tmp_path)


def test_audit_moves_unstamped_checkpoints_and_reports_them(tmp_path):
    (tmp_path / '02_filtered_meta.parquet').write_text('x')
    assert stages.status(tmp_path) == {'02_filtered_meta.parquet': 'no stamp'}
    st, printed = _out(stages.audit, tmp_path)
    assert st == {'02_filtered_meta.parquet': 'no stamp'}
    assert 'staleness audit: 1 stale' in printed and '02_filtered_meta.parquet: no stamp' in printed
    assert 'their stages recompute' in printed
    assert not (tmp_path / '02_filtered_meta.parquet').exists()
    assert len(list(tmp_path.glob('_stale_*/02_filtered_meta.parquet'))) == 1


def test_loaded_version_falls_back_to_metadata():
    assert stages._loaded_version('no_such_module_xyz', {'no_such_module_xyz': '1.2'}) == '1.2'
    assert stages._loaded_version('numpy', {}) == np.__version__


def test_reporting_run_skips_functions_whose_inputs_are_missing(tmp_path):
    assert reporting.run(data_dir=tmp_path) == []


def test_bench_refuses_a_benchmark_without_the_proxy_phase_count(tmp_path):
    pd.DataFrame({'what': ['phases'], 'phases': [config.N_PHI + 1]}).to_csv(
        tmp_path / '06_proxy_vs_mc_parity_N12_short.csv', index=False)
    pd.DataFrame({'method': ['MC']}).to_csv(tmp_path / '06_proxy_vs_mc_curves_N12_short.csv', index=False)
    pd.DataFrame({'method': ['MC']}).to_parquet(tmp_path / reporting.B6)
    with pytest.raises(RuntimeError, match=f'no row at N_phi = N_PHI = {config.N_PHI}'):
        reporting.bench(tmp_path)


# paper tables

class _AllKeys(dict):
    def __contains__(self, key):
        return True

    def __getitem__(self, key):
        if key.startswith('design.short.') and key.endswith('.times'):
            n = int(key.split('.n')[1].split('.')[0])
            return {'value': ','.join(f'{8 * i / (n - 1):.2f}' for i in range(n)), 'n': 165}
        return {'value': 0.1, 'lo': 0.05, 'hi': 0.15, 'n': 69}


def test_write_all_replaces_old_tables(tmp_path, monkeypatch):
    out = tmp_path / 'tables'
    out.mkdir()
    (out / 'tab_obsolete.tex').write_text('old')
    seen = []
    monkeypatch.setattr(pt.results, 'latest', lambda d: seen.append(d) or _AllKeys())
    names = pt.write_all(tmp_path, out)
    assert seen == [tmp_path]
    assert names == ['tab_crossval.tex', 'tab_halfperiod.tex', 'tab_recommended.tex']
    assert sorted(p.name for p in out.glob('tab_*.tex')) == sorted(names)
    assert '[+0.050, +0.150]' in (out / 'tab_crossval.tex').read_text()


def test_plain_formats():
    assert pt.plain(None) == '--' and pt.plain(float('nan')) == '--' and pt.plain(-1.5) == '$-$1.500'


# figures

def test_place_labels_avoids_obstacles_and_falls_back_to_the_first_offset():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([0, 1], [0, 1], marker='o')
    hidden, = ax.plot([0, 1], [1, 0])
    hidden.set_visible(False)
    ax.scatter([0.5], [0.5])
    ax.scatter([], [])
    ax.tick_params(axis='x', direction='out')
    ax.tick_params(axis='y', direction='in', right=True)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    long = 'a label far too long to fit inside these small axes anywhere'
    pf._place_labels(ax, [('ok', (0.2, 0.8), 'k'), (long, (0.5, 0.5), 'r')])
    texts = {t.get_text(): t for t in ax.texts}
    assert set(texts) == {'ok', long}
    dx, dy = pf.OFFSETS[0][:2]
    assert tuple(texts[long].xyann) == (dx, dy)
    obs = pf._obstacles(ax, fig.canvas.get_renderer())
    assert len(obs) > 0
    plt.close(fig)


def test_prior_size_figure_plots_the_mean_excess_per_prior_size(tmp_path):
    rng = np.random.default_rng(0)
    rows = [{'n_obs': n, 'n_pop': s, 'fold': f, 'pool': q, 'excess_pp': rng.normal(1.0 / s, 0.1)}
            for n in (8, 12) for s in (5, 10, 20) for f in range(2) for q in range(2) for _ in range(3)]
    df = pd.DataFrame(rows)
    df.to_parquet(tmp_path / '06_prior_sweep_short.parquet')
    fig = pf.fig_prior_size(tmp_path, tmp_path / 'figs')
    assert (tmp_path / 'figs' / 'fig_prior_size.pdf').stat().st_size > 0
    ax = fig.axes[0]
    lines = {ln.get_label(): ln for ln in ax.get_lines()}
    for n in (8, 12):
        want = (df[df.n_obs == n].groupby(['n_pop', 'fold', 'pool']).excess_pp.mean()
                .groupby('n_pop').mean().to_numpy())
        np.testing.assert_allclose(lines[f'$N = {n}$'].get_ydata(), want, rtol=1e-12)
        np.testing.assert_array_equal(lines[f'$N = {n}$'].get_xdata(), [5, 10, 20])
    assert ax.get_xscale() == 'log'
