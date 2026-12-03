"""Fail if any current registry value is null (NaN).

A null means a computation found no rows (an empty join, an empty band).

    python tests/registry_nan_check.py DATA_DIR      exit 1 on any null value
"""
import os
import sys
from pathlib import Path

d = Path(sys.argv[1])
os.environ.setdefault('CADENCE_DATA_DIR', str(d))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
import results

null = sorted(k for k, r in results.latest(d).items() if r['value'] is None)
for k in null:
    print('null', k)
print(f'registry values computed: {"FAIL" if null else "PASS"} ({len(null)} null)')
sys.exit(1 if null else 0)
