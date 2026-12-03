"""Tests that cadence.ipynb builds every checkpoint before any cell reads it.

The build order agrees with stages.STAGES, and every checkpoint a figure or a
reporting function reads is built. Both notebooks are committed without
outputs. Also checks the precision settings and versions stages fingerprints.
"""
import ast
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests' / 'cpu_shim'), str(ROOT / 'lib')]

import reporting
import stages

NAME = r"['\"]((?:0\d|10)_[\w.{}]+\.(?:parquet|csv|json))['\"]"
SEEDED = {'01_gated_meta.parquet', '01_gated_phot.parquet', '01_gate_log.csv', '01_gate_values.parquet',
          '01_rejection_log.csv', '01_merge_drop_log.csv', '01_pipeline_counts.json'}


def _cells(nb):
    return [(i, ''.join(c['source'])) for i, c in enumerate(json.loads((ROOT / nb).read_text())['cells'])
            if c['cell_type'] == 'code']


def _expand(names):
    out = set()
    for n in names:
        if '{_b}' in n:
            out |= {n.replace('{_b}', b) for b in ('medium', 'long')}
        elif '{_s}' in n:
            out |= {n.replace('{_s}', s) for s in ('short', 'short_lo', 'short_hi')}
        else:
            out.add(n)
    return out


def _built_at():
    at = {}
    for i, src in _cells('cadence.ipynb'):
        for call in re.findall(r'built\(([^)]*)\)', src):
            for n in _expand(re.findall(NAME, call)):
                at.setdefault(n, i)
        # the calibration cell builds its names in a comprehension the regex cannot read
        if 'built(*[f for _s in cal.SCOPES' in src:
            for s in ('short', 'short_lo', 'short_hi'):
                for k, e in (('curve', 'csv'), ('summary', 'csv'), ('scatter', 'parquet')):
                    at.setdefault(f'03_calib_{k}_{s}.{e}', i)
    return at


def test_every_stage_is_built():
    assert set(stages.STAGES) - SEEDED <= set(_built_at())


def test_reads_follow_builds():
    at = _built_at()
    for i, src in _cells('cadence.ipynb'):
        reads = _expand(set(re.findall(r'read_\w+\(ckpt\(f?' + NAME, src))
                        | set(re.findall(r'ckpt\(f?' + NAME + r'\)\.read_text', src)))
        for n in reads:
            if n in SEEDED or n not in stages.STAGES:
                continue
            assert at[n] <= i, f'cell {i} reads {n}, built in cell {at[n]}'


def test_upstream_built_no_later():
    at = _built_at()
    for n, (ups, _, _) in stages.STAGES.items():
        for u in ups:
            if u in SEEDED or n in SEEDED:
                continue
            assert at[u] <= at[n], f'{n} (cell {at[n]}) before its upstream {u} (cell {at[u]})'


def test_reporting_runs_after_its_inputs():
    at = _built_at()
    for i, src in _cells('cadence.ipynb'):
        for call in re.findall(r"reporting\.run\(\[([^\]]*)\]", src):
            if ' for ' in call:
                continue
            for name in ast.literal_eval('[' + call + ']'):
                for n in reporting.FUNCS[name].needs:
                    if n not in SEEDED:
                        assert at[n] <= i, f'cell {i} reports {name} before {n} (cell {at[n]}) is built'


def test_every_reporting_function_is_called():
    called = set()
    for _, src in _cells('cadence.ipynb'):
        for call in re.findall(r"reporting\.run\(\[([^\]]*)\]", src):
            if ' for ' not in call:
                called |= set(ast.literal_eval('[' + call + ']'))
    assert called == set(reporting.FUNCS)


# written by the visual-inspection cell for people to look at, not stamped
UNSTAMPED = {'01_inspect_page001.png'}


def test_figures_read_only_built_checkpoints():
    import paper_figures as pf
    at = _built_at()
    src = '\n'.join(s for _, s in _cells('cadence.ipynb'))
    assert all(n.rsplit('page', 1)[0] + 'page' in src for n in UNSTAMPED)
    for f, ins in pf.FIG_INPUTS.items():
        for n in ins:
            assert n in at or n in SEEDED or n in UNSTAMPED, f'{f} reads {n}, which no cell builds'


@pytest.mark.parametrize('nb', ['cadence.ipynb', 'plotting.ipynb'])
def test_committed_without_outputs(nb):
    cells = json.loads((ROOT / nb).read_text())['cells']
    assert not any(c.get('outputs') or c.get('execution_count') for c in cells if c['cell_type'] == 'code')


def test_reversed_notebook_fails(monkeypatch):
    real = _cells('cadence.ipynb')
    n = len(json.loads((ROOT / 'cadence.ipynb').read_text())['cells'])
    monkeypatch.setitem(globals(), '_cells', lambda nb: [(n - 1 - i, s) for i, s in real])
    with pytest.raises(AssertionError):
        test_reads_follow_builds()


def test_gpu_stages_fingerprint_the_precision_settings():
    import stages
    gpu = [n for n, (_, mods, _) in stages.STAGES.items() if 'falc.py' in mods]
    assert gpu and all('cuda_preload.py' in stages.STAGES[n][1] for n in gpu)


def test_environment_records_the_imported_versions():
    import numpy, pandas, stages
    env = stages.environment()
    assert env['numpy'] == numpy.__version__ and env['pandas'] == pandas.__version__
