"""Tests the shared reference alias-rate set (shared_ar.py) and the analyses that read it.

Covers: the shared counts equal falc.alias_rate_matrix on the same cadences and seeds;
the resume blocks and their stamp; the int16 and missing-asteroid guards; calibration
rho on a synthetic shared set against a hand-computed value; the proxy benchmark's
reference A against the shared set; and the reference trial counts of the benchmark
and the prior sweep defaulting to the shared trial count.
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

import benchmark as bm
import calibration as cal
import config
import corpus as corp
import falc
import shared_ar
from config import BASE_SEED, NOISE_SIGMA, SEED_ASTEROID_STRIDE, SEED_SHARED_NOISE

N_CAD, N_TRIALS = 6, 10


@pytest.fixture(scope='module')
def shared(tmp_path_factory):
    d = tmp_path_factory.mktemp('shared') / 'data'
    shutil.copytree(FIX, d)
    per = shared_ar.run_shared(n_obs_values=(8, 12), n_cad=N_CAD, n_trials=N_TRIALS, data_dir=d,
                               verbose=False)
    return d, per


def test_shared_counts_equal_alias_rate_matrix_on_the_same_cadences_and_seeds(shared):
    d, per = shared
    recs = corp.bin_records('short', d)
    for n in (8, 12):
        obs = shared_ar.cadences(n, N_CAD)
        np.testing.assert_array_equal(shared_ar.times(n, d), obs)
        seeds = [BASE_SEED + SEED_SHARED_NOISE + SEED_ASTEROID_STRIDE * a for a in range(len(recs))]
        m = falc.alias_rate_matrix([r._model for r in recs], [r.period for r in recs], obs, N_TRIALS,
                                   NOISE_SIGMA, seeds)
        got = shared_ar.matrix(n, [str(r.object_id) for r in recs], d)
        assert got['n_trials'] == N_TRIALS
        for c, k in shared_ar.CLASSES:
            np.testing.assert_array_equal(got[c], m[k])
        np.testing.assert_array_equal(got['alias_rate'], m['alias_rate'])
    assert len(per) == 2 * N_CAD * len(recs)
    assert {str(per[c].dtype) for c in ('cadence', 'correct', 'oneday', 'halfperiod', 'other')} == {'int16'}


def test_matrix_orders_columns_by_the_given_ids_and_refuses_unknown_asteroids(shared):
    d, _ = shared
    ids = [str(r.object_id) for r in corp.bin_records('short', d)]
    fwd, rev = shared_ar.matrix(8, ids, d), shared_ar.matrix(8, ids[::-1], d)
    np.testing.assert_array_equal(fwd['correct'][:, ::-1], rev['correct'])
    with pytest.raises(RuntimeError, match='1 asteroids .first nope. are not in 03_shared_ar.parquet'):
        shared_ar.matrix(8, ids[:2] + ['nope'], d)


def test_resume_reuses_blocks_and_a_changed_run_starts_over(tmp_path, monkeypatch):
    d = tmp_path / 'data'
    shutil.copytree(FIX, d)
    monkeypatch.setattr(shared_ar, 'BLOCK', 2)
    first = shared_ar.run_shared(n_obs_values=(8,), n_cad=3, n_trials=4, data_dir=d, verbose=False)
    assert sorted(p.name for p in (d / '03_shared').glob('*.parquet')) == ['N8_00000.parquet', 'N8_00002.parquet']
    calls = []
    monkeypatch.setattr(shared_ar, 'counts', lambda *a, **k: calls.append(a) or 1 / 0)
    again = shared_ar.run_shared(n_obs_values=(8,), n_cad=3, n_trials=4, data_dir=d, verbose=False)
    assert not calls
    pd.testing.assert_frame_equal(first, again)
    monkeypatch.undo()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        shared_ar.run_shared(n_obs_values=(8,), n_cad=2, n_trials=4, data_dir=d)
    out = buf.getvalue()
    assert 'removed stale shared-set blocks (code or config changed)' in out
    assert '2 cadences per n in (8,) x 20 asteroids, 4 trials' in out


def test_shared_set_refuses_sizes_beyond_int16(tmp_path):
    with pytest.raises(ValueError, match='stored as int16'):
        shared_ar.run_shared(n_cad=40_000, data_dir=tmp_path)


def _synthetic(d, correct, n_trials, ids, n=8):
    """write a shared set at N = n with the given correct counts (n_cad, n_ast)."""
    C, A = correct.shape
    pd.DataFrame({'n_obs': np.int8(n), 'cadence': np.arange(C, dtype=np.int16),
                  'obs_times': [','.join(str(x) for x in np.linspace(0, 8, n) + 0.01 * i)
                                for i in range(C)]}).to_parquet(d / shared_ar.CADENCES, index=False)
    pd.DataFrame({'n_obs': np.int8(n), 'cadence': np.repeat(np.arange(C), A).astype(np.int16),
                  'object_id': np.tile(ids, C), 'correct': correct.ravel().astype(np.int16),
                  'oneday': (n_trials - correct).ravel().astype(np.int16), 'halfperiod': np.int16(0),
                  'other': np.int16(0), 'n_trials': np.int16(n_trials)}).to_parquet(d / shared_ar.COUNTS,
                                                                                   index=False)


def test_calibration_rho_on_a_synthetic_shared_set_matches_a_hand_computed_value(tmp_path, monkeypatch):
    d = tmp_path / 'data'
    shutil.copytree(FIX, d)
    recs = corp.bin_records('short', d)
    ids = [str(r.object_id) for r in recs]
    A = len(ids)
    # mean A_R per cadence 0.1, 0.3, 0.2, 0.4 (n_trials 10, every asteroid alike)
    correct = np.repeat(np.array([[9], [7], [8], [6]]), A, axis=1)
    _synthetic(d, correct, 10, ids)
    named = cal.named_cadences(8)

    def proxies(obs, recs_, T, progress=None):
        # alias mass ranks the random cadences 1, 2, 3, 4 at every temperature
        am = np.r_[1.0, 2.0, 3.0, 4.0, np.zeros(len(named))]
        x = np.broadcast_to(am[None, :, None], (len(T), len(obs), len(recs_))).copy()
        return x, x
    seen = {}

    def counts(obs, recs_, n_trials, seed, progress=None):
        seen.update(n_cad=len(obs), n_trials=n_trials, seed=seed)
        z = np.zeros((len(obs), len(recs_)), dtype=np.int64)
        return {'alias_rate': z.astype(float), 'correct': z + n_trials, 'oneday': z, 'halfperiod': z, 'other': z}
    monkeypatch.setattr(cal, 'proxies', proxies)
    monkeypatch.setattr(shared_ar, 'counts', counts)
    monkeypatch.setattr(cal, 'N_OBS_VALUES', [8])
    sm = cal.calibrate(('short',), n_temps=3, n_fine=0, data_dir=d, verbose=False)
    # ranks 1 2 3 4 against 1 3 2 4: 1 - 6 * 2 / (4 * 15) = 0.8
    assert sm.rho_am_tstar.iloc[0] == pytest.approx(0.8, abs=1e-12)
    assert sm.n_cadences.iloc[0] == 4 and sm.n_trials.iloc[0] == 10
    assert seen == {'n_cad': len(named), 'n_trials': 10, 'seed': BASE_SEED + SEED_SHARED_NOISE}
    pa = pd.read_parquet(d / '03_calib_per_asteroid.parquet')
    np.testing.assert_allclose(pa[pa.label == 'rand_0001'].alias_rate, 0.3, rtol=1e-6)
    assert (pa[pa.label == 'uniform'].correct == 10).all()


def test_reference_trial_counts_default_to_the_shared_trial_count():
    for f in ('BENCH_GT_TRIALS', 'PRIOR_SWEEP_REF_TRIALS'):
        assert config.Config.__dataclass_fields__[f].default == config.Config.__dataclass_fields__['SHARED_N_TRIALS'].default


def test_benchmark_reference_a_is_the_shared_alias_rate_of_its_cadences(shared, tmp_path, monkeypatch):
    d, _ = shared
    monkeypatch.setattr(bm, 'DATA_DIR', d)
    _, sc = bm.benchmark_proxy_vs_mc(n_obs=12, n_cad=4, am_phases=[1], mc_per_octave=1, mc_max=2, n_rep=1,
                                     gt_trials=8, n_top=(1,), stop_top=1, out_csv=tmp_path / 'b.csv',
                                     out_scores=tmp_path / 's.parquet', out_refs=tmp_path / 'r.parquet',
                                     verbose=False)
    corpus = bm.load_corpus('short')
    m = shared_ar.matrix(12, corpus['oids'], d)
    refs = pd.read_parquet(tmp_path / 'r.parquet')
    np.testing.assert_array_equal(refs.ref_a.to_numpy().reshape(4, -1), m['alias_rate'][:4])
    assert refs.n_trials_a.eq(N_TRIALS).all() and refs.n_trials_b.eq(8).all()
    a = sc[sc.method == 'ref_a'].sort_values('cadence')
    np.testing.assert_allclose(a.score, m['alias_rate'][:4].mean(1), rtol=1e-12)
    assert (a.budget == N_TRIALS).all()
    with pytest.raises(ValueError, match='n_cad = 7 exceeds the 6 shared cadences at n=12'):
        bm.benchmark_proxy_vs_mc(n_obs=12, n_cad=7, verbose=False)
