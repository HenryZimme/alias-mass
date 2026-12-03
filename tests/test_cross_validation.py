"""Tests cross-validated design on the 24-asteroid fixture.

Covers CMA-ES (covariance matrix adaptation evolution strategy) seeds, common
random numbers, winner selection, held-out separation, the per-trial log, the
replicate-averaged summary, reruns and resuming from checkpoints.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests' / 'cpu_shim'), str(ROOT / 'lib')]
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import falc
import corpus as corp
import cross_validation as cval
import heldout as ho
import folds as fo
import cadences as cad
from config import TOL_FRAC, N_FREQ_FINE


@pytest.fixture(scope='module')
def cv():
    d = Path(tempfile.mkdtemp()) / 'data'
    shutil.copytree(ROOT / 'tests' / 'golden' / 'fixture', d)
    recs = corp.load_records(d, 'short')
    fo.write(fo.draw(recs, 2, 42, n_perm=99), recs, d)
    df = cval.run_cross_validation('short', n_obs_values=(8,), data_dir=d, verbose=False, max_fevals=40,
                         n_trials=20, n_random=2, n_reps=2)
    yield d, recs, df
    shutil.rmtree(d.parent, ignore_errors=True)


def test_cma_seeds_distinct():
    inits = list(cad.get_archetype_inits(10, np.random.default_rng(0)))
    seeds = [cval.cma_seed(n, i, f, r) for n in (8, 12) for i in inits for f in range(5)
             for r in range(5)]
    assert len(set(seeds)) == len(seeds)


def test_one_winner_per_replicate_with_lowest_training_ar(cv):
    _, _, df = cv
    sel = df[df.split == 'select']
    for (fi, n, rep), g in sel.groupby(['fold', 'n_obs', 'rep']):
        m = g.groupby('run').alias_rate.mean()
        win = g[g.winner].run.unique()
        assert len(win) == 1 and win[0] == m.idxmin()
        assert set(df[(df.fold == fi) & (df.rep == rep) & (df.split == 'heldout') & df.winner.fillna(False).astype(bool)].run) == {win[0]}


def test_all_runs_scored_heldout(cv):
    _, _, df = cv
    h = df[(df.split == 'heldout') & (df.role == 'run')]
    assert h.groupby(['fold', 'rep']).run.nunique().eq(12).all()   # 8 archetype starts + CMA_N_RANDOM (4)


def test_common_random_numbers_heldout(cv):
    _, _, df = cv
    h = df[df.split == 'heldout']
    assert h.groupby('object_id').seed.nunique().eq(1).all()
    assert not (set(df[df.split == 'select'].seed) & set(h.seed))


def test_baselines_scored_once_and_match_single_cadence_path(cv):
    """fold 0 held-out uniform alias rates equal cross_validation._ar_per_asteroid on the same cadence."""
    d, recs, df = cv
    b = df[(df.split == 'heldout') & (df.rep == -1) & (df.role == 'uniform') & (df.fold == 0)]
    pos = {r.object_id: j for j, r in enumerate(recs)}
    test = fo.load(recs, d)[0]
    ref = cval._ar_per_asteroid(test, np.linspace(0, 8, 8), 20, cval.heldout_base(8), pos)
    got = b.set_index('object_id').alias_rate
    assert all(got[str(r.object_id)] == x['alias_rate'] for r, x in ref)


def test_heldout_never_in_training(cv):
    d, recs, df = cv
    fold = {str(r.object_id): f for f, g in enumerate(fo.load(recs, d)) for r in g}
    for split in ('select', 'train'):
        s = df[df.split == split]
        assert (s.object_id.map(fold) != s.fold).all()
    h = df[df.split == 'heldout']
    assert (h.object_id.map(fold) == h.fold).all()


def test_trial_log_reproduces_counts(cv):
    d, recs, df = cv
    period = {str(r.object_id): r.period for r in recs}
    ff = falc.freq_grid(N_FREQ_FINE)
    z = np.load(d / '07_crossfit' / 'short_fold0_N8_rep1.npz')
    h = df[(df.split == 'heldout') & (df.fold == 0) & (df.rep == 1)].set_index(['run', 'object_id'])
    for c, lbl in enumerate(z['labels']):
        for a, oid in enumerate(z['object_id']):
            p_rec = 24.0 / ff[z['best'][c, a]]
            P = period[oid]
            assert int((np.abs(p_rec - P) / P < TOL_FRAC).sum()) == h.loc[(lbl, oid), 'correct']


def test_summary_design_is_replicate_mean(cv):
    _, _, df = cv
    t = ho.heldout_table(df)
    w = df[(df.split == 'heldout') & df.winner.fillna(False).astype(bool)]
    ref = w.groupby('object_id').alias_rate.mean()
    assert np.allclose(t.set_index('object_id').design.loc[ref.index], ref)
    s = ho.summarize(df, n_boot=100)
    a = s[s.band == 'all'].iloc[0]
    assert a.AR_design == pytest.approx(ref.mean())
    assert a.uniform_minus_design_lo2 <= a.uniform_minus_design <= a.uniform_minus_design_hi2
    assert a.n_reps == 2


def test_replicates_rerun_identically(cv, tmp_path):
    d, _, df = cv
    d2 = tmp_path / 'data'
    shutil.copytree(d, d2, ignore=shutil.ignore_patterns('07_crossfit*'))
    again = cval.run_cross_validation('short', n_obs_values=(8,), data_dir=d2, verbose=False, max_fevals=40,
                            n_trials=20, n_random=2, n_reps=2)
    pd.testing.assert_frame_equal(df, again)


def test_design_bin_resumes_from_checkpoints(cv, tmp_path):
    d, _, _ = cv
    d2 = tmp_path / 'data'
    shutil.copytree(d, d2, ignore=shutil.ignore_patterns('07_crossfit*', '10_design*'))
    runs, fin = cval.design_bin('short', n_obs_values=(8,), n_reps=2, data_dir=d2, verbose=False,
                              max_fevals=40, n_trials=20)
    assert sorted(p.name for p in (d2 / '10_design_short').glob('N*.parquet')) == ['N8_rep0.parquet', 'N8_rep1.parquet']
    (d2 / '10_design_short' / 'N8_rep1.parquet').unlink()
    runs2, fin2 = cval.design_bin('short', n_obs_values=(8,), n_reps=2, data_dir=d2, verbose=False,
                                max_fevals=40, n_trials=20)
    pd.testing.assert_frame_equal(runs, runs2)
    pd.testing.assert_frame_equal(fin, fin2)
    assert runs[runs.winner].groupby('rep').run.nunique().eq(1).all()
    assert fin.obs_times.iloc[0] in set(runs[runs.winner].obs_times)


def test_resume_stamp_follows_falc_and_precision_settings(monkeypatch):
    import cross_validation as cval
    from config import cfg
    assert 'cuda_preload.py' in cval.STAMP_MODULES
    base = cval._stamp([], {})
    monkeypatch.setattr(cfg, 'FALC_N_PEAKS', 1)
    one = cval._stamp([], {})
    monkeypatch.setattr(cfg, 'FALC_N_PEAKS', 3)
    monkeypatch.setattr(cfg, 'LSQ_RCOND', 1e-6)
    assert len({base, one, cval._stamp([], {})}) == 3
