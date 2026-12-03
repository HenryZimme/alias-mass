"""Tests reporting.cma_starts and its helpers: the archetype and random picks of one
replicate, the per-asteroid differences, and the reported keys on a synthetic
cross-validation frame with known answers; on the real checkpoints (when
CADENCE_REPORTING_FIXTURE names a data folder), that the lower of the two picks is
the stored replicate winner.
"""
import contextlib
import io
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest

os.environ.setdefault('CADENCE_DATA_DIR', os.path.join(tempfile.gettempdir(), 'cadence_test_data'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))

import config
import reporting
import results

FOLDS, REPS, N_AST = (0, 1), (0, 1, 2), 3
# training A_R (split select) and held-out A_R of each run; rand00 wins at N = 8 only
SELECT = {'uniform': 0.40, 'log': 0.50, 'rand00': 0.45}
SELECT_N8_RAND = 0.35
HELDOUT = {'uniform': 0.30, 'log': 0.20, 'rand00': 0.35}


def _frame():
    rows = []
    for n in reporting.NS:
        for fold in FOLDS:
            sel = dict(SELECT, rand00=SELECT_N8_RAND if n == 8 else SELECT['rand00'])
            win = min(sel, key=sel.get)
            for rep in REPS:
                for run in SELECT:
                    for split, rate, ids in (('select', sel[run], [f'f{1 - fold}a{i}' for i in range(N_AST)]),
                                             ('heldout', HELDOUT[run], [f'f{fold}a{i}' for i in range(N_AST)])):
                        rows += [{'fold': fold, 'n_obs': n, 'rep': rep, 'split': split, 'role': 'run',
                                  'run': run, 'winner': run == win, 'object_id': o, 'alias_rate': rate}
                                 for o in ids]
    return pd.DataFrame(rows)


@pytest.fixture
def d(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(reporting.cfg, 'N_BOOT', 200)
    _frame().to_parquet(tmp_path / reporting.CV, index=False)
    return tmp_path


def test_start_weights_pick_lowest_and_average_over_subsets():
    sel = np.array([0.3, 0.1, 0.2, 0.4, 0.25])
    is_arch = np.array([True, True, True, False, False])
    wa, wr = reporting._start_weights(sel, is_arch, None)
    assert wa.tolist() == [0, 1, 0, 0, 0] and wr.tolist() == [0, 0, 0, 0, 1]
    # pairs of {0, 1, 2}: (0, 1) and (1, 2) pick 1, (0, 2) picks 2
    wa, _ = reporting._start_weights(sel, is_arch, 2)
    assert np.allclose(wa, [0, 2 / 3, 1 / 3, 0, 0])


def test_start_diffs_hold_the_known_differences():
    out = reporting.start_diffs(_frame())
    want = {('heldout', 'best'): HELDOUT['uniform'] - HELDOUT['rand00'],
            ('heldout', 'best4'): (HELDOUT['uniform'] + HELDOUT['log']) / 2 - HELDOUT['rand00'],
            ('train', 'best'): SELECT['uniform'] - SELECT['rand00'],
            ('train', 'best4'): (SELECT['uniform'] + SELECT['log']) / 2 - SELECT['rand00']}
    for key, v in want.items():
        m = out[key][9]
        assert m.shape == (len(FOLDS) * N_AST, len(REPS))
        assert np.allclose(m.to_numpy(), v), key
    assert np.allclose(out[('train', 'best')][8].to_numpy(), SELECT['uniform'] - SELECT_N8_RAND)


def test_cma_starts_reports_known_shares_differences_and_top_archetype(d):
    with contextlib.redirect_stdout(io.StringIO()):
        reporting.run(['cma_starts'], d)
    r = results.latest(d)
    m = len(FOLDS) * len(REPS)
    assert r['starts.n8.arch_win_frac']['value'] == 0 and r['starts.n9.arch_win_frac']['value'] == 1
    k, mp = (len(reporting.NS) - 1) * m, len(reporting.NS) * m
    assert r['starts.pooled.arch_win_frac']['value'] == pytest.approx(k / mp)
    assert r['starts.pooled.arch_win_frac']['n'] == mp
    assert r['starts.pooled.arch_win_p']['value'] == pytest.approx(binomtest(k, mp, 2 / 3).pvalue)
    h = r['starts.n10.heldout_best_diff']
    assert h['value'] == pytest.approx(-0.05) and h['lo'] == pytest.approx(-0.05) and h['n'] == len(FOLDS) * N_AST
    assert r['starts.n10.heldout_best4_diff']['value'] == pytest.approx(-0.10)
    assert r['starts.n10.train_best4_diff']['value'] == pytest.approx(0.0)
    n8 = SELECT['uniform'] - SELECT_N8_RAND
    pooled = (n8 + (len(reporting.NS) - 1) * (SELECT['uniform'] - SELECT['rand00'])) / len(reporting.NS)
    assert r['starts.pooled.train_best_diff']['value'] == pytest.approx(pooled)
    assert r['starts.pooled.top_archetype']['value'] == 'uniform'
    assert r['starts.pooled.top_archetype_wins']['value'] == k


def test_lower_pick_is_the_stored_winner_on_the_checkpoints():
    fixture = os.environ.get('CADENCE_REPORTING_FIXTURE')
    if not fixture:
        pytest.skip('CADENCE_REPORTING_FIXTURE not set')
    df = pd.read_parquet(os.path.join(fixture, reporting.CV))
    s = df[(df.role == 'run') & (df.split == 'select')]
    mean = s.groupby(['n_obs', 'fold', 'rep', 'run']).alias_rate.mean().reset_index()
    best = mean.loc[mean.groupby(['n_obs', 'fold', 'rep']).alias_rate.idxmin()].set_index(['n_obs', 'fold', 'rep']).run
    win = s[s.winner.fillna(False).astype(bool)].drop_duplicates(['n_obs', 'fold', 'rep'])
    assert (win.set_index(['n_obs', 'fold', 'rep']).run.loc[best.index] == best).all()
