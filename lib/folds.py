"""Draws the cross-validation folds of a period bin and tests their balance with DISCO.

The folds are drawn by rerandomisation (Morgan & Rubin 2012) against DISCO, the
k-sample energy test of Rizzo & Szekely (2010). Attempt a assigns folds round-robin
within the two sub-bands (P below and above P_SPLIT_HR) with seed seed0 + a; the
first attempt whose DISCO F over the k folds gives p > ACCEPT_ALPHA is kept. Labels
are permuted within the sub-bands, because that is how the folds are drawn. The
features are period, truth-model amplitude, A2/A1 and A4/A1
(signal_limit.harmonic_test relates the harmonic content to the P/2 failure rate),
z-scored over the records. The accepted p is above ACCEPT_ALPHA by construction, so
it describes the acceptance rule, not evidence of balance. The design runs use the
short bin.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from config import DATA_DIR, BASE_SEED
from corpus import P_SPLIT_HR

# output labels for the columns of features(), written to 07_folds.json and the balance table
FEATURES     = ('period_hr', 'amplitude_model', 'A2_over_A1_model', 'A4_over_A1_model')
ACCEPT_PERM  = 999    # permutation p resolves to 0.001
ACCEPT_ALPHA = 0.05   # acceptance level for the DISCO p of one attempt
MAX_ATTEMPTS = 1000   # cap on draws before draw() gives up
FOLDS_FILE   = '07_folds.json'
BALANCE_FILE = '07_fold_balance.csv'


def features(recs):
    """unscaled feature matrix, shape (n, 4): period (h), truth-model amplitude (mag),
    A2/A1 and A4/A1, in FEATURES order."""
    rows = []
    for r in recs:
        c = r._model['coeffs']   # [a0, a1, b1, a2, b2, ...]; c[7], c[8] is the 4th harmonic
        a1, a4 = np.hypot(c[1], c[2]), np.hypot(c[7], c[8])
        rows.append([r.period, r._model['amplitude'], r._model['A2_over_A1'], a4 / a1])
    return np.array(rows, dtype=float)


def zscore(X):
    """columns of X standardised to mean 0 and sd 1; returns (Z, mean, sd)."""
    mu, sd = X.mean(0), X.std(0)
    return (X - mu) / sd, mu, sd


def _onehot(labels, K):
    M = np.zeros((len(labels), K))
    M[np.arange(len(labels)), labels] = 1.0
    return M


def disco_decomposition(D, labels):
    """(F, S, W) for a distance matrix D (already raised to alpha) and integer labels:
    W = sum_k n_k/2 * mean_{i,j in k} D_ij, S = N/2 * mean_{i,j} D_ij - W,
    F = [S / (K - 1)] / [W / (N - K)] (Rizzo & Szekely 2010, eqs. 4.3-4.5); F is
    inf when W = 0."""
    labels = np.asarray(labels)
    K, N   = int(labels.max()) + 1, len(labels)
    n      = np.bincount(labels, minlength=K).astype(float)
    M      = _onehot(labels, K)
    W      = ((M * (D @ M)).sum(0) / (2 * n)).sum()
    S      = D.sum() / (2 * N) - W
    return ((S / (K - 1)) / (W / (N - K)) if W > 0 else np.inf), S, W


def disco_permutation(D, labels, n_perm, seed=0, strata=None):
    """F for the observed labels and for n_perm permutations of them; returns (F, null).

    strata (one label per row): permute within each stratum, which keeps every
    group's size. seed is an int or a sequence of ints, passed to default_rng.
    """
    labels = np.asarray(labels)
    N      = len(labels)
    groups = ([np.arange(N)] if strata is None
              else [np.flatnonzero(np.asarray(strata) == s) for s in np.unique(strata)])
    rng    = np.random.default_rng(seed)
    f_obs  = disco_decomposition(D, labels)[0]
    null   = np.empty(n_perm)
    for j in range(n_perm):
        p = labels.copy()
        for g in groups:
            p[g] = rng.permutation(labels[g])
        null[j] = disco_decomposition(D, p)[0]
    return f_obs, null


def disco(Z, labels, n_perm=ACCEPT_PERM, seed=0, strata=None, alpha=1.0):
    """DISCO F of the labels on Euclidean distances ** alpha, with p from n_perm permutations.

    Z is (n, d) or (n,); labels are integer groups 0..K-1. F = [S / (K - 1)] /
    [W / (N - K)] splits the pairwise-distance dispersion into between-group (S) and
    within-group (W) parts; the null hypothesis is that all groups come from one
    distribution. The permutation null comes from disco_permutation (within strata
    when given). alpha is the distance exponent in (0, 2], not a significance level.
    Returns {'F', 'p', 'S', 'W', 'null'}.
    """
    Z = np.asarray(Z, float).reshape(len(labels), -1)
    D = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)) ** alpha
    f_obs, S, W = disco_decomposition(D, labels)
    _, null     = disco_permutation(D, labels, n_perm, seed, strata)
    return {'F': float(f_obs), 'p': float((np.sum(null >= f_obs) + 1) / (n_perm + 1)),
            'S': float(S), 'W': float(W), 'null': null}


def assign(recs, k, seed):
    """fold index per record: round-robin within each sub-band after a seeded shuffle."""
    rng = np.random.default_rng(seed)
    lab = np.empty(len(recs), int)
    for stratum in (True, False):
        idx = [i for i, r in enumerate(recs) if (r.period < P_SPLIT_HR) == stratum]
        for j, i in enumerate(rng.permutation(len(idx))):
            lab[idx[i]] = j % k
    return lab


def draw(recs, k=5, seed0=BASE_SEED, n_perm=ACCEPT_PERM, alpha_accept=ACCEPT_ALPHA,
         max_attempts=MAX_ATTEMPTS):
    """first fold assignment over k folds whose DISCO p exceeds alpha_accept.

    Returns a dict with labels (fold index per record), attempts (attempt, seed, F,
    p for every draw tried), k, n_perm, alpha (= alpha_accept), mu and sd (feature
    means and sds) and Z (the z-scored features). Raises RuntimeError if no draw
    passes in max_attempts.
    """
    Z, mu, sd = zscore(features(recs))
    strata = np.array([r.period < P_SPLIT_HR for r in recs])
    attempts = []
    for a in range(max_attempts):
        lab = assign(recs, k, seed0 + a)
        # a stream of its own: reusing the assignment seed would start the null from
        # the same draws that made the assignment
        t = disco(Z, lab, n_perm, seed=[seed0 + a, 1], strata=strata)
        attempts.append({'attempt': a, 'seed': seed0 + a, 'F': t['F'], 'p': t['p']})
        if t['p'] > alpha_accept:
            return {'labels': lab, 'attempts': attempts, 'k': k, 'n_perm': n_perm,
                    'alpha': alpha_accept, 'mu': mu, 'sd': sd, 'Z': Z}
    raise RuntimeError(f'no fold draw passed p > {alpha_accept} in {max_attempts} attempts')


def _holm(p):
    """Holm (1979) step-down adjusted p-values."""
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o]).clip(max=1.0)
    out = np.empty(m); out[o] = adj
    return out


def balance_table(recs, labels):
    """each feature, each fold against the rest: two-sample KS, Holm-adjusted over all
    feature-fold pairs."""
    X = features(recs)
    rows = []
    for f in range(labels.max() + 1):
        m = labels == f
        for j, name in enumerate(FEATURES):
            s = ks_2samp(X[m, j], X[~m, j])
            rows.append({'fold': f, 'feature': name, 'n_fold': int(m.sum()),
                         'median_fold': float(np.median(X[m, j])),
                         'median_rest': float(np.median(X[~m, j])),
                         'ks_stat': float(s.statistic), 'ks_p': float(s.pvalue)})
    df = pd.DataFrame(rows)
    df['ks_p_holm'] = _holm(df.ks_p)
    return df


def write(result, recs, data_dir=None):
    """write a draw() result to FOLDS_FILE and its balance_table to BALANCE_FILE in
    data_dir; returns the dict written to FOLDS_FILE."""
    d = Path(data_dir or DATA_DIR)
    d.mkdir(parents=True, exist_ok=True)
    out = {'k': result['k'], 'n_perm': result['n_perm'], 'alpha': result['alpha'],
           'split_hr': P_SPLIT_HR, 'features': list(FEATURES),
           'feature_mean': result['mu'].tolist(), 'feature_sd': result['sd'].tolist(),
           'attempts': result['attempts'],
           'assignment': {str(r.object_id): int(f) for r, f in zip(recs, result['labels'])},
           'z': {str(r.object_id): z.tolist() for r, z in zip(recs, result['Z'])}}
    (d / FOLDS_FILE).write_text(json.dumps(out, indent=1))
    balance_table(recs, result['labels']).to_csv(d / BALANCE_FILE, index=False)
    return out


def load(recs, data_dir=None):
    """the folds in FOLDS_FILE as k lists of records; raises RuntimeError unless
    the file assigns exactly these records."""
    d = Path(data_dir or DATA_DIR)
    a = json.loads((d / FOLDS_FILE).read_text())
    fold = a['assignment']
    missing = [r.object_id for r in recs if str(r.object_id) not in fold]
    if missing or len(fold) != len(recs):
        raise RuntimeError(f'{FOLDS_FILE} does not match the records '
                           f'({len(missing)} unassigned, {len(fold)} vs {len(recs)})')
    out = [[] for _ in range(a['k'])]
    for r in recs:
        out[fold[str(r.object_id)]].append(r)
    return out
