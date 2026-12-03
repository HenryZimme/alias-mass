"""Tests which FALC each Monte Carlo set of the proxy benchmark uses (reference A, read from the
shared set, and reference B the production coarse-to-fine FALC, the trial-count arm the
coarse-grid RSS argmin alone),
that its nested budgets equal separate runs (trial prefixes, phase subsets), and its
timing fit.
"""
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
import config
import alias_mass
import benchmark as bm
import falc
import shared_ar
from config import BASE_SEED, SEED_ASTEROID_STRIDE, SEED_SHARED_NOISE

N_OBS, N_CAD, GT, SEED = 8, 5, 30, 11


@pytest.fixture(scope='module')
def bench(tmp_path_factory):
    d = tmp_path_factory.mktemp('bench') / 'data'
    shutil.copytree(FIX, d)
    shared_ar.run_shared(n_obs_values=(N_OBS,), n_cad=N_CAD, n_trials=GT, data_dir=d, verbose=False)
    mp = pytest.MonkeyPatch()
    mp.setattr(bm, 'DATA_DIR', d)
    calls = []
    real  = falc.alias_rate_matrix

    def spy(*a, **k):
        calls.append((int(a[3]), k.get('refine', True), k.get('fused', True)))
        return real(*a, **k)
    mp.setattr(falc, 'alias_rate_matrix', spy)
    try:
        df, sc = bm.benchmark_proxy_vs_mc(n_obs=N_OBS, n_cad=N_CAD, am_phases=[2, 3], mc_per_octave=1,
                                           mc_max=4, n_rep=1, gt_trials=GT, n_top=(1,), stop_top=1,
                                           seed=SEED, out_csv=d / 'b.csv', out_scores=d / 's.parquet',
                                           out_refs=d / 'r.parquet', verbose=False)
        corpus = bm.load_corpus('short')
    finally:
        mp.undo()
    obs = shared_ar.times(N_OBS, d)[:N_CAD]
    return calls, df, sc, pd.read_parquet(d / 'r.parquet'), corpus, obs


def _matrix(corpus, obs, n_trials, seed, refine, stride=1):
    return falc.alias_rate_matrix(bm._models(corpus), list(corpus['periods']), obs, n_trials,
                                config.NOISE_SIGMA, [seed + stride * i for i in range(len(corpus['oids']))],
                                refine=refine)['alias_rate']


def test_references_use_the_production_refined_falc(bench):
    calls, _, _, refs, corpus, obs = bench
    # reference A is read from the shared set, so the benchmark runs only reference B at GT trials
    assert [c for c in calls if c[0] == GT] == [(GT, True, True)]
    A = len(corpus['oids'])
    np.testing.assert_array_equal(refs.ref_a.to_numpy().reshape(N_CAD, A),
                                  _matrix(corpus, obs, GT, BASE_SEED + SEED_SHARED_NOISE, True,
                                          SEED_ASTEROID_STRIDE))
    np.testing.assert_array_equal(refs.ref_b.to_numpy().reshape(N_CAD, A),
                                  _matrix(corpus, obs, GT, SEED + 19937, True))


def test_trial_count_arm_uses_the_coarse_argmin_and_its_prefixes_equal_separate_runs(bench):
    calls, df, sc, _, corpus, obs = bench
    arm = [c for c in calls if c[0] != GT]
    assert arm and all(not refine for _, refine, _ in arm)
    for k in sorted(df[df.method == 'MC'].budget.unique()):
        got = sc[(sc.method == 'MC') & (sc.budget == k) & (sc.rep == 0)].sort_values('cadence').score
        exp = _matrix(corpus, obs, int(k), SEED + 1, False).mean(1)
        np.testing.assert_array_equal(got.to_numpy(), exp)


def test_trial_range_blocks_add_up_to_a_separate_run():
    m      = [{'coeffs': np.array([15., .2, .05, .04, .02, .01, 0., 0., 0.]), 'n_terms': 4}] * 3
    per, sd, obs = [2.9, 4.6, 6.1], [5, 6, 7], cad.anchored_mingap_cadences(
        N_OBS, 3, config.T_BLOCK, config.MIN_GAP_HR, np.random.default_rng(2))
    kw     = dict(refine=False, keep_best=True)
    whole  = falc.alias_rate_matrix(m, per, obs, 7, 0.04, sd, **kw)
    blocks = [falc.alias_rate_matrix(m, per, obs, 20, 0.04, sd, trial_range=r, **kw) for r in ((0, 3), (3, 7))]
    np.testing.assert_array_equal(np.concatenate([b['best'] for b in blocks], axis=-1), whole['best'])
    np.testing.assert_array_equal(blocks[0]['correct'] + blocks[1]['correct'], whole['correct'])
    with pytest.raises(ValueError, match='trial_range'):
        falc.alias_rate_matrix(m, per, obs, 7, 0.04, sd, trial_range=(3, 9))


def test_raw_and_fitted_timings_are_recorded_per_method(bench):
    _, df, *_ = bench
    for meth, g in df.groupby('method'):
        assert g.fit_overhead_ms.nunique() == 1 and g.fit_slope_ms.nunique() == 1
        np.testing.assert_allclose(g.ms_per_cadence, g.fit_overhead_ms + g.fit_slope_ms * g.budget)
    mc = df[df.method == 'MC']
    assert mc.ms_per_cadence_raw.notna().all()
    # a pass's time up to a budget includes its time up to every smaller budget
    for _, g in mc.groupby('rep'):
        assert np.all(np.diff(g.sort_values('budget').ms_per_cadence_raw) >= 0)


def test_alias_mass_off_the_largest_grid_is_a_separate_timed_run(bench):
    _, df, *_ = bench
    am = df[df.method == 'alias_mass'].set_index('budget')
    assert list(am.index) == [2, 3] and am.ms_per_cadence_raw.notna().all()


def test_device_sync_waits_on_a_gpu_backend(monkeypatch):
    seen = []

    class Dev:
        def synchronize(self):
            seen.append(1)
    gpu = type('gpu', (), {'cuda': type('cuda', (), {'Device': Dev})})
    monkeypatch.setattr(falc, 'xp', gpu)
    bm._sync()
    assert seen == [1]


def test_linear_cost_fit_recovers_a_known_line():
    b = np.array([1, 2, 4, 8, 16, 32, 64] * 3, float)
    t = 3.0 + 0.25 * b + np.tile([0.01, -0.01, 0.0], 7)
    overhead, slope = bm.linear_cost_fit(b, t)
    assert overhead == pytest.approx(3.0, abs=0.01) and slope == pytest.approx(0.25, abs=1e-3)
    assert bm.linear_cost_fit([8, 8], [4.0, 4.0]) == (0.0, 0.5)


def test_nested_phase_grids_equal_separate_alias_mass_runs():
    c   = np.array([[15., .2, .05, .04, .02, .01, 0., 0., 0.], [15., .1, .1, .06, 0., .02, 0., 0., 0.]])
    obs = cad.anchored_mingap_cadences(N_OBS, 2, config.T_BLOCK, config.MIN_GAP_HR, np.random.default_rng(4))
    T   = [2 * config.NOISE_SIGMA ** 2]
    pp  = alias_mass.posterior_proxies(obs, c, [3.3, 5.9], T, n_phi=16, entropy=False, per_phase=True)[0][0]
    for m in (1, 2, 4, 8, 16):
        ref = alias_mass.posterior_proxies(obs, c, [3.3, 5.9], T, n_phi=m, entropy=False)[0][0]
        np.testing.assert_allclose(pp[:, ::16 // m].mean(1), ref, rtol=0, atol=1e-13)


def test_benchmark_reference_exceeds_the_largest_trial_budget():
    assert config.cfg.BENCH_GT_TRIALS > config.cfg.BENCH_MC_MAX


def test_monte_carlo_chunk_fits_the_budget_with_the_coarse_rss(monkeypatch):
    from config import N_FREQ_GRID
    monkeypatch.setattr(falc, 'FALC_MEM_BUDGET', 15_000_000_000 // 4)
    rows = 165 * 58
    c    = bm._coarse_chunk(150, rows, 12)
    assert c * rows * (8 * 4 * 12 + 4 * 8 * N_FREQ_GRID) <= falc.FALC_MEM_BUDGET < (c + 1) * rows * (8 * 4 * 12 + 4 * 8 * N_FREQ_GRID)
    assert bm._coarse_chunk(150, 1, 12) == 150 and bm._coarse_chunk(150, 10 ** 9, 12) == 1


def test_monte_carlo_counts_do_not_depend_on_the_chunk(bench):
    *_, corpus, obs = bench
    run    = lambda c: falc.alias_rate_matrix(bm._models(corpus), list(corpus['periods']), obs, 12,
                                              config.NOISE_SIGMA, list(range(len(corpus['oids']))),
                                              refine=False, trial_range=(4, 12), cad_chunk=c)['correct']
    np.testing.assert_array_equal(run(1), run(None))
