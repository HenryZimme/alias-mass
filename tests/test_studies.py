"""Tests the study drivers at toy scale on the 24-asteroid fixture.

Covers the proxy-vs-Monte-Carlo benchmark and its summary (checked against the
committed summary when data/ holds the benchmark scores), the corpus helpers and
prior draws of benchmark.py and prior_size.py, losing one exposure (dropout.py), verbose and
resumed cross-validation, the signal-limit and calibration edge cases, the CMA-ES
(covariance matrix adaptation evolution strategy) stopping rules, and small
cadence-generator and corpus-split cases.
"""
import contextlib
import io
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIX  = ROOT / 'tests' / 'golden' / 'fixture'
sys.path[:0] = [str(ROOT / 'tests' / 'cpu_shim'), str(ROOT / 'lib')]
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import cadences as cad
import falc
import fourier
import calibration as cal
import config
import corpus as corp
import cross_validation as cval
import heldout as ho
import dropout
import benchmark as bm
import prior_size
import folds as fo
import cmaes
import signal_limit as sl
import shared_ar
from config import SEED_ASTEROID_STRIDE, T_BLOCK, MIN_GAP_HR


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    # progress lines and stage logs go to the test's own folder, not data/
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)


def _out(f, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = f(*a, **k)
    return r, buf.getvalue()


@pytest.fixture
def fix(tmp_path):
    d = tmp_path / 'data'
    shutil.copytree(FIX, d)
    return d


# benchmark and prior_size: corpus, alias rates, prior draws

def test_bin_bounds_global_and_unknown():
    assert bm._bin_bounds('global') == (-np.inf, np.inf)
    with pytest.raises(ValueError, match="unknown period_bin 'tiny'"):
        bm._bin_bounds('tiny')


def test_load_corpus_skips_asteroids_without_a_truth_model(fix, monkeypatch):
    monkeypatch.setattr(bm, 'DATA_DIR', fix)
    full = bm.load_corpus('global')
    coef = pd.read_parquet(fix / '02_fourier_models.parquet')
    gone = str(full['oids'][0])
    coef[coef.object_id.astype(str) != gone].to_parquet(fix / '02_fourier_models.parquet', index=False)
    part = bm.load_corpus('global')
    assert len(full['oids']) == 24 and part['oids'] == full['oids'][1:]
    np.testing.assert_array_equal(part['periods'], full['periods'][1:])
    with pytest.raises(RuntimeError, match="empty corpus for bin='short'"):
        bm.load_corpus('short', oids=[gone])


def test_ar_per_object_equals_the_per_asteroid_corpus_matrix(fix, monkeypatch):
    monkeypatch.setattr(bm, 'DATA_DIR', fix)
    corpus = bm.load_corpus('medium')
    t = np.linspace(0.0, T_BLOCK, 9)
    got = bm.ar_per_object(t, corpus, 12, seed=5)
    ref = bm.ar_corpus(t[None], corpus, 12, seed=5, per_asteroid=True)[0]
    assert got.shape == (len(corpus['oids']),)
    np.testing.assert_array_equal(got, ref)
    empty = {**corpus, 'coeffs': corpus['coeffs'][:0], 'periods': corpus['periods'][:0], 'oids': []}
    assert bm.ar_per_object(t, empty, 12).shape == (0,)


def test_unstratified_prior_draws_are_distinct_indices():
    rng = np.random.default_rng(0)
    idx = prior_size.prior_draws(rng, 5, 20, np.arange(10), np.arange(10, 20), 0.5, 4, stratify=False)
    assert idx.shape == (4, 5) and idx.max() < 20
    assert all(len(set(row)) == 5 for row in idx)
    ref = np.random.default_rng(0)
    np.testing.assert_array_equal(idx[0], ref.choice(20, size=5, replace=False))


def test_parity_interpolates_in_log_budget_and_is_nan_when_never_reached():
    k, fit = np.array([1, 4, 16]), np.array([0.2, 0.6, 0.8])
    assert np.isnan(bm._parity(k, fit, 0.9))
    assert bm._parity(k, fit, 0.1) == 1.0                  # reached at the first budget
    assert bm._parity(k, np.array([0.2, 0.6, 0.6]), 0.6) == 4.0
    assert bm._parity(k, fit, 0.4) == pytest.approx(2.0)   # halfway between 1 and 4 in log k


def test_isotonic_fit_decreasing():
    np.testing.assert_allclose(bm._isotonic([3.0, 1.0, 2.0, 0.0], increasing=False), [3.0, 1.5, 1.5, 0.0])


# benchmark: proxy benchmark

def test_benchmark_stops_one_octave_after_parity_and_writes_its_tables(fix, tmp_path, monkeypatch):
    monkeypatch.setattr(bm, 'DATA_DIR', fix)
    shared_ar.run_shared(n_obs_values=(8,), n_cad=6, n_trials=40, data_dir=fix, verbose=False)
    paths = {k: tmp_path / f'{k}.out' for k in ('csv', 'scores', 'refs')}
    (df, sc), printed = _out(bm.benchmark_proxy_vs_mc, n_obs=8, n_cad=6, am_phases=[1, 4], mc_per_octave=1,
                             mc_max=64, n_rep=2, gt_trials=40, n_top=(1, 6), stop_top=6, seed=49,
                             out_csv=paths['csv'], out_scores=paths['scores'], out_refs=paths['refs'])
    assert ('n=8 short bin: 6 shared cadences, 20 asteroids, reference a at 40 trials, '
            'reference b at 40 trials') in printed
    am, mc = df[df.method == 'alias_mass'], df[df.method == 'MC']
    assert list(am.budget) == [1, 4] and list(am.rows) == [20, 80]
    # top-6 regret of all 6 cadences is 0, so parity is the first budget whose mean rho
    # reaches alias mass's best; the grid stops one octave (one budget) later, below mc_max
    ks  = sorted(mc.budget.unique())
    hit = [k for k in ks if mc[mc.budget == k].rho.mean() >= am.rho.max()]
    assert hit and ks == bm.mc_budget_grid(1, 64)[:ks.index(hit[0]) + 2] and ks[-1] < 64
    assert (mc.groupby('budget').size() == 2).all()
    assert np.allclose(df.regret_top6, 0.0, atol=1e-12)
    pd.testing.assert_frame_equal(pd.read_csv(paths['csv']), df, check_dtype=False)
    refs = pd.read_parquet(paths['refs'])
    assert refs.shape == (6 * 20, 6) and refs.n_trials_a.eq(40).all() and refs.n_trials_b.eq(40).all()
    ref_a = sc[sc.method == 'ref_a'].sort_values('cadence').score.to_numpy()
    np.testing.assert_allclose(ref_a, refs.groupby('cadence').ref_a.mean().to_numpy(), rtol=1e-12)
    curves, par = bm.summarize_proxy_benchmark(pd.read_parquet(paths['scores']), 20, n_top=(1, 6), n_boot=3,
                                               table=df)
    fit = df.groupby('method')[['fit_overhead_ms', 'fit_slope_ms']].first()
    np.testing.assert_allclose(par.ms_am, fit.loc['alias_mass'].fit_overhead_ms
                               + fit.loc['alias_mass'].fit_slope_ms * par.phases)
    fin = np.isfinite(par.ratio)
    np.testing.assert_allclose(par.ms_mc[fin], fit.loc['MC'].fit_overhead_ms
                               + fit.loc['MC'].fit_slope_ms * (par.ratio * par.phases)[fin])
    assert np.isinf(par.ms_mc[~fin]).all()
    assert list(curves.method) == ['alias_mass'] * 2 + ['MC'] * len(ks)
    assert list(curves.rows) == [20, 80] + [20 * k for k in ks]
    assert (np.diff(curves[curves.method == 'MC'].rho_fit) >= 0).all()
    assert list(par.phases) == [1, 4] and par.censored_frac.between(0, 1).all()


BENCH = ROOT / 'data' / '06_proxy_vs_mc_scores_N12_short.parquet'


@pytest.mark.skipif(not BENCH.exists(), reason='committed benchmark scores not present')
def test_benchmark_summary_reproduces_the_committed_point_estimates():
    cv  = pd.read_csv(ROOT / 'data' / '06_proxy_vs_mc_curves_N12_short.csv')
    par = pd.read_csv(ROOT / 'data' / '06_proxy_vs_mc_parity_N12_short.csv')
    n_ast = int(cv.rows.iloc[0] // cv.budget.iloc[0])
    # the bootstrap sets only the intervals; point values and fits do not depend on it
    c, p = bm.summarize_proxy_benchmark(pd.read_parquet(BENCH), n_ast, n_boot=2)
    assert list(c.method) == list(cv.method) and list(c.budget) == list(cv.budget)
    for col in ['rows', 'rho', 'rho_fit'] + [f'regret_top{k}{s}' for k in (1, 5, 10) for s in ('', '_fit')]:
        np.testing.assert_allclose(c[col], cv[col], rtol=1e-9, atol=1e-12, err_msg=col)
    for col in ('phases', 'rho_am_fit', 'ratio'):
        np.testing.assert_allclose(p[col], par[col], rtol=1e-9, err_msg=col)


# cross-validation run, resume and losing one exposure

@pytest.fixture(scope='module')
def cv(tmp_path_factory):
    d = tmp_path_factory.mktemp('cv') / 'data'
    shutil.copytree(FIX, d)
    recs = corp.load_records(d, 'short')
    fo.write(fo.draw(recs, 2, 42, n_perm=99), recs, d)
    kw = dict(n_obs_values=(8,), data_dir=d, max_fevals=20, n_trials=10, n_random=1, n_reps=1)
    df, first = _out(cval.run_cross_validation, 'short', **kw)
    df2, again = _out(cval.run_cross_validation, 'short', **kw)
    return d, recs, df, df2, first, again


def test_verbose_cross_validation_reports_the_bin_and_each_winner(cv):
    _, recs, df, _, first, _ = cv
    assert f'{len(recs)} short-bin asteroids, 2 folds, 1 replicates per (fold, N)' in first
    assert first.count("rep 0: winner from '") == 2
    win = df[(df.split == 'select') & df.winner.fillna(False).astype(bool)]
    for fi in (0, 1):
        assert f"fold {fi} n=8 rep 0: winner from '{win[win.fold == fi].run.iloc[0]}'" in first


def test_rerun_reuses_every_checkpoint(cv):
    _, _, df, df2, _, again = cv
    assert '4 of 4 fold fits already on disk, reused' in again
    assert 'winner from' not in again
    pd.testing.assert_frame_equal(df, df2)


def test_stale_checkpoint_folder_is_moved_aside(tmp_path):
    (tmp_path / '07_crossfit').mkdir()
    (tmp_path / '07_crossfit' / 'stamp.json').write_text('{"stamp": "old"}')
    (tmp_path / '07_crossfit' / 'x.parquet').write_text('x')
    out, printed = _out(cval._fold_dir, tmp_path, 'new', True)
    old = [p for p in tmp_path.iterdir() if p.name.startswith('07_crossfit_stale_')]
    assert len(old) == 1 and (old[0] / 'x.parquet').exists()
    assert f'checkpoints from other code/config moved to {old[0].name}/' in printed
    assert out == tmp_path / '07_crossfit' and not (out / 'x.parquet').exists()


def test_score_with_nothing_to_score():
    assert cval.score([], {'u': np.linspace(0, 8, 8)}, 10, 0) == ([], None)


def test_dropout_matches_a_direct_alias_rate_of_each_dropped_cadence(cv):
    d, recs, _, _, _, _ = cv
    per, printed = _out(dropout.dropout_curve, 'short', n_trials=6, sigma=0.04, seed=3, data_dir=d)
    wins = ho.fold_winners('short', d)[8]
    fl = fo.load(recs, d)
    assert len(per) == sum(8 * len(fl[f]) for f, _, _ in wins)
    assert 'dropout' in printed
    pos = {r.object_id: j for j, r in enumerate(recs)}
    f, rep, obs = wins[0]
    test = fl[f]
    seeds = [3 + SEED_ASTEROID_STRIDE * pos[r.object_id] for r in test]
    mods, periods = [r._model for r in test], [r.period for r in test]
    k = 2
    want = falc.alias_rate_matrix(mods, periods, np.delete(obs, k)[None], 6, 0.04, seeds)['alias_rate'][0]
    full = falc.alias_rate_matrix(mods, periods, obs[None], 6, 0.04, seeds)['alias_rate'][0]
    g = per[(per.fold == f) & (per.rep == rep) & (per.drop_pos == k)]
    np.testing.assert_array_equal(g.ar_drop.to_numpy(), want)
    np.testing.assert_array_equal(g.ar_full.to_numpy(), full)
    assert g.drop_time_hr.iloc[0] == obs[k] and list(g.seed) == seeds
    s = dropout.summarize_dropout(per)
    assert list(s.drop_pos) == list(range(8)) and s.n_asteroids.eq(len(recs)).all()
    row = s[s.drop_pos == k].iloc[0]
    x = per[per.drop_pos == k].assign(dl=lambda t: t.ar_drop - t.ar_full).groupby('object_id').dl.mean()
    assert row.delta_ar == pytest.approx(x.mean())
    assert row.mean_ar == pytest.approx(row.baseline_ar + row.delta_ar)
    assert row.delta_se == pytest.approx(x.std(ddof=1) / np.sqrt(len(x)))


def test_dropout_summary_has_no_standard_error_for_one_asteroid():
    per = pd.DataFrame({'n_obs': 8, 'drop_pos': [0, 0], 'object_id': ['1', '1'], 'rep': [0, 1],
                        'drop_time_hr': [0.0, 0.0], 'ar_full': [0.1, 0.3], 'ar_drop': [0.2, 0.6]})
    s = dropout.summarize_dropout(per).iloc[0]
    assert np.isnan(s.delta_se) and s.delta_ar == pytest.approx(0.2) and s.n_asteroids == 1


def test_noise_sweep_scores_panel_and_designs_and_harmonic_test_for_one_n(cv):
    d, recs, _, _, _, _ = cv
    per, printed = _out(sl.noise_sweep, n_obs_values=(8,), sigmas=(0.04,), n_trials=4, data_dir=d)
    assert f'{len(recs)} short-bin asteroids x 4 trials, 1 noise levels' in printed
    assert set(per[per.cadence == 'design'].fold) == {0, 1}
    df, st = sl.harmonic_test(n_obs=8, data_dir=d)
    cfr = pd.read_parquet(d / '07_crossfit_short.parquet')
    u = cfr[(cfr.split == 'heldout') & (cfr.role == 'uniform') & (cfr.n_obs == 8) & (cfr.period_hr >= corp.P_SPLIT_HR)]
    assert st['n'] == u.object_id.nunique() == len(df)


# signal limit and calibration edge cases

def test_fixed_phase_magnitudes_repeat_the_clean_curve_every_trial():
    m = {'coeffs': np.array([15.0, 0.2, 0.1, 0.05, 0.0]), 'n_terms': 2}
    t = np.linspace(0.0, 8.0, 7)
    Y = sl._mags([m], [5.0], t, 3, 0.0, False, [1])
    phi = ((t / 24.0) % (5.0 / 24.0)) / (5.0 / 24.0)
    want = fourier.fourier_design(phi, 2) @ m['coeffs']
    np.testing.assert_allclose(Y, np.broadcast_to(want, (3, 7)), rtol=1e-12)


def test_breakpoint_fit_failure_is_kept_with_fit_ok_false(monkeypatch):
    import scipy.optimize

    def fail(*a, **k):
        raise RuntimeError('Optimal parameters not found')
    monkeypatch.setattr(scipy.optimize, 'curve_fit', fail)
    df = pd.DataFrame({'n_obs': 8, 'cadence': 'uniform', 'band': 'all',
                       'sigma': [0.01, 0.02, 0.04, 0.08], 'alias_rate': [0.0, 0.1, 0.5, 0.9]})
    out, printed = _out(sl.fit_breakpoint, df)
    assert 'breakpoint fit failed for n=8 uniform all: Optimal parameters not found' in printed
    row = out.iloc[0]
    assert row.fit_ok is np.False_ or row.fit_ok is False
    assert np.isnan(row.floor) and np.isnan(row.sigma_10)


def test_a4_significance_skips_asteroids_with_few_points(fix):
    ph = pd.read_parquet(fix / '02_filtered_phot.parquet')
    full = sl.a4_significance(data_dir=fix)
    drop = str(full.object_id.iloc[0])
    keep = ph.object_id.astype(str) != drop
    short = ph[~keep].head(49)
    pd.concat([ph[keep], short]).to_parquet(fix / '02_filtered_phot.parquet', index=False)
    part = sl.a4_significance(data_dir=fix)
    assert list(part.object_id) == list(full.object_id.iloc[1:])
    pd.testing.assert_frame_equal(part.reset_index(drop=True), full.iloc[1:].reset_index(drop=True))


def test_calibration_refuses_a_scope_with_few_asteroids(fix):
    with pytest.raises(RuntimeError, match=r"only \d asteroids in scope 'medium'"):
        cal.calibrate(('short', 'medium'), data_dir=fix, verbose=False)


def test_verbose_calibration_reports_each_n(fix, monkeypatch):
    monkeypatch.setattr(cal, 'N_OBS_VALUES', [8])
    shared_ar.run_shared(n_obs_values=(8,), n_cad=6, n_trials=4, data_dir=fix, verbose=False)
    summ, printed = _out(cal.calibrate, ('short',), n_temps=3, n_fine=0, data_dir=fix)
    assert 'n=8: 13 cadences x 20 asteroids, ' in printed and 'n=8 done (' in printed
    assert (fix / '03_calib_summary_short.csv').exists()


# corpus split, folds, generators

def test_load_records_drops_asteroids_without_a_model_and_strata(fix):
    recs = corp.load_records(fix)
    coef = pd.read_parquet(fix / '02_fourier_models.parquet')
    coef.iloc[1:].to_parquet(fix / '02_fourier_models.parquet', index=False)
    fewer = corp.load_records(fix)
    assert len(fewer) == len(recs) - 1
    assert str(coef.object_id.iloc[0]) not in {str(r.object_id) for r in fewer}
    med = [r for r in recs if r._bin == 'medium']
    assert med and all(corp.stratum(r) == 'medium' for r in med)


def test_fold_draw_gives_up_after_max_attempts(fix):
    recs = corp.load_records(fix, 'short')
    with pytest.raises(RuntimeError, match=r'no fold draw passed p > 1.0 in 2 attempts'):
        fo.draw(recs, 2, 42, n_perm=9, alpha_accept=1.0, max_attempts=2)


def test_four_exposure_generators_have_no_fill():
    for t in (cad.make_two_burst(4), cad.make_tripartite(4)):
        assert t[0] == 0.0 and t[-1] == T_BLOCK and len(t) == 4
        assert np.diff(t).min() >= MIN_GAP_HR - 1e-12
    np.testing.assert_array_equal(cad._enforce_min_gap([9.5]), [T_BLOCK])


def test_rewrapping_the_generators_is_a_no_op():
    before = {n: getattr(cad, n) for n in dir(cad) if n.startswith('make_')}
    cad._wrap_archetypes()
    assert all(getattr(cad, n) is f for n, f in before.items())


def test_fixed_phase_mode_has_no_trial_phases(monkeypatch):
    monkeypatch.setattr(config, 'RANDOM_PHASE', False)
    assert falc.trial_phase_offsets(1, 5) is None


# CMA-ES stopping rules

X0 = np.linspace(0.0, T_BLOCK, 8)


def test_cma_base_run_stops_on_stagnation(monkeypatch):
    monkeypatch.setattr(cmaes, 'CMA_EARLY_STOP_WINDOW', 2)
    monkeypatch.setattr(cmaes, 'CMA_EARLY_STOP_DELTA', 1.0)
    hist = []
    # a loss that varies (a constant one trips CMA's own flat-fitness stop after one
    # generation) but improves by far less than CMA_EARLY_STOP_DELTA
    t, loss, fevals, why = cmaes.cma_run(X0, lambda x: 1.0 + 1e-6 * float(np.sum(x)), 8, seed=1, _history=hist)
    assert why == 'stagnation' and len(hist) == 2 and abs(loss - 1.0) < 1e-3
    assert fevals == 2 * len(_population(seed=1))
    assert t[0] == 0.0 and t[-1] == T_BLOCK


def _population(seed):
    gen = cmaes._cma_gen(X0, 8, seed=seed)
    return next(gen)


def test_cma_without_a_finite_loss_has_no_result():
    t, loss, fevals, why = cmaes.cma_run(X0, lambda x: np.inf, 8)
    assert why == 'no_result' and loss == np.inf
    np.testing.assert_allclose(t, cad._project_times(X0))


def _improving():
    calls = [0]

    def f(x):
        calls[0] += 1
        return 100.0 - calls[0]       # every evaluation beats the last
    return f


def test_cma_still_improving_at_the_hard_cap_stops_on_budget(monkeypatch):
    monkeypatch.setattr(cmaes, 'CMA_MAX_FEVALS', 30)
    monkeypatch.setattr(cmaes, 'CMA_MAX_FEVALS_TOTAL', 30)
    monkeypatch.setattr(cmaes, 'CMA_EARLY_STOP_WINDOW', 2)
    monkeypatch.setattr(cmaes, 'CMA_EARLY_STOP_DELTA', -np.inf)
    _, loss, fevals, why = cmaes.cma_run(X0, _improving(), 8)
    assert why == 'budget' and fevals >= 30 and loss == 100.0 - fevals


def test_cma_still_improving_with_room_left_extends_and_keeps_the_better_run(monkeypatch):
    monkeypatch.setattr(cmaes, 'CMA_MAX_FEVALS', 20)
    monkeypatch.setattr(cmaes, 'CMA_MAX_FEVALS_TOTAL', 60)
    monkeypatch.setattr(cmaes, 'CMA_EXTRA_BUDGET', 20)
    monkeypatch.setattr(cmaes, 'CMA_EARLY_STOP_WINDOW', 2)
    monkeypatch.setattr(cmaes, 'CMA_EARLY_STOP_DELTA', -np.inf)
    hist = []
    _, loss, fevals, why = cmaes.cma_run(X0, _improving(), 8, _history=hist)
    assert why == 'extended' and 20 < fevals <= 60
    # the extension's evaluations come later, so they are lower
    assert loss == 100.0 - fevals and hist[-1] == loss


def test_cma_run_many_collects_runs_that_end_at_the_first_population():
    def done_at_once(t0, n_obs, sigma0, seed, hist):
        return (t0, 0.0, 0, 'none')
        yield
    orig = cmaes._cma_gen
    try:
        cmaes._cma_gen = done_at_once
        out = cmaes.cma_run_many({'a': (X0, 0, None)}, lambda x: 1.0, 8)
    finally:
        cmaes._cma_gen = orig
    assert out == {'a': (X0, 0.0, 0, 'none')}


def test_keep_best_refuses_fine_grids_beyond_int16(monkeypatch):
    monkeypatch.setattr(falc, 'N_FREQ_FINE', 40_000)
    m = {'coeffs': np.array([15.0, 0.2, 0.1, 0.05, 0.0]), 'n_terms': 2}
    with pytest.raises(ValueError, match='N_FREQ_FINE = 40000 is too large'):
        falc.alias_rate_matrix([m], [5.0], X0[None], 4, 0.04, [0], keep_best=True)


def test_alias_rates_of_an_empty_corpus_are_empty():
    assert falc.alias_rate_corpus([], [], X0, 4, 0.04, []) == []

    class R:
        _model, period = None, 5.0
    assert falc.alias_rates_for_cadence([R(), R()], X0, 4, 0.04, lambda i: i) == []
