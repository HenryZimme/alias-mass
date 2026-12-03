"""Check that no checkpoint read by a figure or a number scores a design on its own training asteroids.

    python tests/heldout_check.py DATA_DIR      exit 1 on any violation
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


def violations(data_dir):
    d = Path(data_dir)
    fold = {k: v for k, v in json.loads((d / '07_folds.json').read_text())['assignment'].items()}
    out = []

    def own(df, mask, what, want_same):
        x = df[mask]
        bad = (x.object_id.astype(str).map(fold) == x.fold) != want_same
        if bad.any():
            out.append(f'{what}: {int(bad.sum())} rows')

    cv = d / '07_crossfit_short.parquet'
    if cv.exists():
        df = pd.read_parquet(cv)
        own(df, df.split == 'heldout', '07_crossfit heldout rows outside their fold', True)
        own(df, df.split.isin(['train', 'select']), '07_crossfit training rows inside their fold', False)
    for name in ('08_signal_limit_per_asteroid.parquet', '09_degradation_per_asteroid.parquet'):
        p = d / name
        if p.exists():
            df = pd.read_parquet(p)
            m = (df.cadence == 'design') if 'cadence' in df else pd.Series(True, index=df.index)
            own(df, m, f'{name} design rows outside their fold', True)
    return out


if __name__ == '__main__':
    v = violations(sys.argv[1])
    for line in v:
        print('VIOLATION', line)
    print('held-out rule: ' + ('FAIL' if v else 'PASS'))
    sys.exit(1 if v else 0)
