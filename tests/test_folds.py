"""Tests fold drawing and its DISCO (k-sample energy test) balance check.

Also checks that folds.assign is the round-robin-within-strata rule and that
folds.disco gives the F, S and W of the DISCO definition.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import kstest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests' / 'cpu_shim'), str(ROOT / 'lib')]


import folds
from corpus import P_SPLIT_HR


class _Rec:
    def __init__(self, i, period, amp, a21, a41):
        self.object_id = f'obj{i}'
        self.period = period
        c = np.zeros(9); c[1] = 1.0; c[2] = 0.0; c[7] = a41; c[8] = 0.0
        self._model = {'coeffs': c, 'amplitude': amp, 'A2_over_A1': a21}


def _recs(seed=0, n_lo=44, n_hi=121):
    """return synthetic records whose period and A4/A1 differ between strata, as in the corpus."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_lo + n_hi):
        lo = i < n_lo
        P = rng.uniform(2.2, P_SPLIT_HR) if lo else rng.uniform(P_SPLIT_HR, 8.0)
        out.append(_Rec(i, P, rng.lognormal(-1, 0.4), rng.uniform(0.1, 1.0),
                        rng.gamma(2, 0.15 if lo else 0.3)))
    return out


def _round_robin(recs, k, seed):
    """k folds, round-robin within each sub-band (P below or above P_SPLIT_HR) after a seeded shuffle."""
    rng = np.random.default_rng(seed)
    out = [[] for _ in range(k)]
    for stratum in (True, False):
        grp = [r for r in recs if (r.period < P_SPLIT_HR) == stratum]
        for j, i in enumerate(rng.permutation(len(grp))):
            out[j % k].append(grp[i])
    return out


def test_assignment_is_round_robin_within_strata():
    recs = _recs()
    for seed in (42, 43, 99):
        lab = folds.assign(recs, 5, seed)
        ref = _round_robin(recs, 5, seed)
        assert [sorted(r.object_id for r, f in zip(recs, lab) if f == k) for k in range(5)] == \
               [sorted(r.object_id for r in g) for g in ref]


def _brute(Z, lab):
    """(F, S, W) of the DISCO definition, by explicit loops over pairs."""
    K, N = lab.max() + 1, len(lab)
    d = lambda A, B: np.mean([np.linalg.norm(a - b) for a in A for b in B])
    G = [Z[lab == k] for k in range(K)]
    W = sum(len(g) / 2 * d(g, g) for g in G)
    T = N / 2 * d(Z, Z)
    return ((T - W) / (K - 1)) / (W / (N - K)), T - W, W


def _brute_F(Z, lab):
    return _brute(Z, lab)[0]


def test_F_matches_definition():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(30, 3)); lab = np.arange(30) % 4
    assert folds.disco(Z, lab, n_perm=1)['F'] == pytest.approx(_brute_F(Z, lab), rel=1e-12)


def test_S_and_W_match_definition_for_unequal_groups():
    rng = np.random.default_rng(3)
    G = [rng.normal(i * 0.3, 1, (n, 2)) for i, n in enumerate((8, 12, 15, 20))]
    lab = np.concatenate([np.full(len(g), k) for k, g in enumerate(G)])
    res = folds.disco(np.vstack(G), lab, n_perm=1)
    F, S, W = _brute(np.vstack(G), lab)
    assert (res['F'], res['S'], res['W']) == pytest.approx((F, S, W), rel=1e-12)


def test_one_dimensional_features_are_one_column():
    rng = np.random.default_rng(2)
    x = rng.normal(size=40); lab = np.arange(40) % 2
    assert folds.disco(x, lab, n_perm=1)['F'] == folds.disco(x[:, None], lab, n_perm=1)['F']


def _null_p(strata_on, draws=200, n_perm=199):
    recs = _recs(3)
    Z, _, _ = folds.zscore(folds.features(recs))
    st = np.array([r.period < P_SPLIT_HR for r in recs])
    return np.array([folds.disco(Z, folds.assign(recs, 5, s), n_perm, seed=[s, 1],
                                 strata=st if strata_on else None)['p'] for s in range(draws)])


def test_within_strata_p_is_uniform_under_the_draw():
    assert kstest(_null_p(True), 'uniform').pvalue > 0.01


def test_unstratified_p_is_biased_high():
    # stratified draws balance period by construction, so an unstratified null
    # overstates the spread of F and the p-values pile up near 1
    p = _null_p(False)
    assert kstest(p, 'uniform').pvalue < 0.01 and np.median(p) > 0.6


def test_sorted_assignment_is_rejected():
    recs = _recs(4)
    Z, _, _ = folds.zscore(folds.features(recs))
    st = np.array([r.period < P_SPLIT_HR for r in recs])
    lab = np.empty(len(recs), int)
    for s in (True, False):
        idx = np.flatnonzero(st == s)
        order = idx[np.argsort(Z[idx, 3])]
        lab[order] = np.arange(len(order)) * 5 // len(order)
    assert folds.disco(Z, lab, 499, seed=0, strata=st)['p'] < 0.01


def test_draw_write_load(tmp_path):
    recs = _recs(5)
    r1 = folds.draw(recs, 5, 42, n_perm=99)
    r2 = folds.draw(recs, 5, 42, n_perm=99)
    assert (r1['labels'] == r2['labels']).all() and r1['attempts'] == r2['attempts']
    assert r1['attempts'][-1]['p'] > folds.ACCEPT_ALPHA
    assert all(a['p'] <= folds.ACCEPT_ALPHA for a in r1['attempts'][:-1])
    out = folds.write(r1, recs, tmp_path)
    got = folds.load(recs, tmp_path)
    assert [len(g) for g in got] == list(np.bincount(r1['labels']))
    assert set(out['z']) == {r.object_id for r in recs}
    bal = (tmp_path / folds.BALANCE_FILE).read_text().splitlines()
    assert len(bal) == 1 + 5 * len(folds.FEATURES)
    with pytest.raises(RuntimeError):
        folds.load(recs[:-1], tmp_path)
