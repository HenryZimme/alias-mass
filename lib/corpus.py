"""Loads the corpus records with their truth models and assigns period bins and the short-bin sub-bands.

P_SPLIT_HR = 2 p_min. FALC (two-harmonic least-squares period search, Harris et al.
1989) searches periods down to p_min, so for P < P_SPLIT_HR the P/2 alias lies below
the search range and only the 1-day alias remains for cadence to break.
Cross-validation folds are stratified on the sub-band (folds.py).

Reads 02_filtered_meta.parquet and 02_fourier_models.parquet.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))   # sibling lib/ imports when loaded from elsewhere

from config import cfg, PERIOD_BINS, DATA_DIR
from alcdef import ALCDEFRecord

P_SPLIT_HR = 2.0 * cfg.p_min_hr   # h; boundary between the short-bin sub-bands


def bin_label(p):
    """name of the period bin holding period p (h); 'unknown' for None.

    Only the upper edges are tested, so a period below the lowest edge is labelled
    with the first bin and one above the highest with the last.
    """
    if p is None:
        return 'unknown'
    for name, _, hi in PERIOD_BINS[:-1]:
        if p < hi:
            return name
    return PERIOD_BINS[-1][0]


def load_records(data_dir=None, period_bin=None):
    """corpus asteroids with a truth model, in 02_filtered_meta order; optionally one period bin.

    Each ALCDEFRecord carries ._bin (bin_label of its period) and ._model, a dict
    with keys coeffs, n_terms, amplitude, rms, A1, A2, A2_over_A1 and m0 from
    02_fourier_models.parquet. Asteroids without a model are skipped.
    """
    d    = Path(data_dir or DATA_DIR)
    meta = pd.read_parquet(d / '02_filtered_meta.parquet')
    coef = pd.read_parquet(d / '02_fourier_models.parquet')
    models = {r.object_id: {'coeffs': np.array([float(c) for c in r.coeffs.split(',')]),
                            'n_terms': int(r.n_terms), 'amplitude': float(r.amplitude),
                            'rms': float(r.rms), 'A1': float(r.A1), 'A2': float(r.A2),
                            'A2_over_A1': float(r.A2_over_A1), 'm0': float(r.m0)}
              for r in coef.itertuples(index=False)}
    out = []
    for r in meta.itertuples(index=False):
        rec = ALCDEFRecord(object_number=getattr(r, 'object_number', None),
                           object_name=getattr(r, 'object_name', None),
                           mpcdesig=getattr(r, 'mpcdesig', None),
                           period=getattr(r, 'period_hr', None),
                           amplitude=getattr(r, 'amplitude_mag', None),
                           quality=getattr(r, 'quality', None))
        rec._model = models.get(rec.object_id)
        if rec._model is None:
            continue
        rec._bin = bin_label(rec.period)
        if period_bin is None or rec._bin == period_bin:
            out.append(rec)
    return out


def stratum(rec):
    """the record's sub-band, 'short_lo' or 'short_hi' (P below or at least P_SPLIT_HR),
    for the first period bin; the bin name otherwise."""
    if rec._bin == PERIOD_BINS[0][0]:
        return f'{rec._bin}_lo' if rec.period < P_SPLIT_HR else f'{rec._bin}_hi'
    return rec._bin


def bin_records(scope='short', data_dir=None):
    """records of a scope with their truth models: a period bin, or a sub-band '<bin>_lo' / '<bin>_hi' (stratum)."""
    recs = load_records(data_dir, scope.split('_')[0])
    return [r for r in recs if stratum(r) == scope] if '_' in scope else recs
