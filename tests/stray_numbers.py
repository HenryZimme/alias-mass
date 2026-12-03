"""Check that every number an executed cadence.ipynb printed came from results.report or a progress item.

Uses results.stray_numbers. Tables shown with display() are views of
checkpoints and are not checked.

    python tests/stray_numbers.py PROJECT_DIR EXECUTED_NOTEBOOK     exit 1 on any stray line
"""
import json
import os
import sys
from pathlib import Path

proj, nb_path = Path(sys.argv[1]), Path(sys.argv[2])
os.environ.setdefault('CADENCE_DATA_DIR', str(proj / 'data'))
sys.path.insert(0, str(proj / 'lib'))
import results

stray = []
for i, c in enumerate(json.loads(nb_path.read_text())['cells']):
    for o in c.get('outputs', []):
        if o.get('output_type') == 'stream':
            t = ''.join(o['text']) if isinstance(o['text'], list) else o['text']
            stray += [(i, ln) for ln in results.stray_numbers(t, os.environ['CADENCE_DATA_DIR'])]
for i, ln in stray:
    print(f'cell {i}: {ln}')
print('numbers outside the registry: ' + ('FAIL' if stray else 'PASS'))
sys.exit(1 if stray else 0)
