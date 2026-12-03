"""cells of cadence.ipynb run on their own, against stub checkpoints."""
import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

NB = Path(__file__).resolve().parents[1] / 'cadence.ipynb'


def _cell(marker):
    cells = [''.join(c['source']) for c in json.loads(NB.read_text())['cells'] if c['cell_type'] == 'code']
    hit = [c for c in cells if marker in c]
    assert len(hit) == 1, f'{len(hit)} cells hold {marker!r}'
    return hit[0]


def _funnel_ns(tmp_path, monkeypatch, n_gated, n_final):
    data = tmp_path / 'data'
    data.mkdir()
    ids = [str(i) for i in range(n_gated)]
    pd.DataFrame({'object_id': ids}).to_parquet(data / '01_gated_meta.parquet')
    pd.DataFrame({'object_id': ids[:n_final]}).to_parquet(data / '02_filtered_meta.parquet')
    pd.DataFrame({'gate': ['A1']}).to_csv(data / '01_gate_log.csv', index=False)
    pd.DataFrame({'reason_category': ['period']}).to_csv(data / '01_rejection_log.csv', index=False)
    monkeypatch.setitem(sys.modules, 'reporting', types.SimpleNamespace(run=lambda *a, **k: None))
    written = []
    return {'pd': pd, 'json': json, 'ckpt': lambda n: data / n, 'DATA': data,
            'EXCL': tmp_path / 'exclusions.csv', 'built': lambda *n: written.extend(n),
            'display': lambda *a: None}, written


def test_funnel_without_exclusions(tmp_path, monkeypatch):
    ns, written = _funnel_ns(tmp_path, monkeypatch, n_gated=5, n_final=5)
    exec(_cell("_rl      = pd.read_csv(ckpt('01_rejection_log.csv'))"), ns)
    assert written == ['00_pipeline_funnel.csv']
    f = ns['funnel_df'].set_index('stage').n
    assert f['3_after_prog_gates'] == f['4_final'] == 5
    assert 'visual_excluded' not in ns['funnel_df'].stage.str.strip().tolist()


def test_funnel_with_exclusions(tmp_path, monkeypatch):
    ns, _ = _funnel_ns(tmp_path, monkeypatch, n_gated=5, n_final=4)
    pd.DataFrame({'object_id': ['4'], 'reason': ['blend']}).to_csv(ns['EXCL'], index=False)
    exec(_cell("_rl      = pd.read_csv(ckpt('01_rejection_log.csv'))"), ns)
    v = ns['funnel_df'][ns['funnel_df'].stage.str.strip() == 'visual_excluded']
    assert v.n.tolist() == [1] and v.detail.tolist() == ['blend']


def test_funnel_rejects_disagreeing_exclusions(tmp_path, monkeypatch):
    ns, _ = _funnel_ns(tmp_path, monkeypatch, n_gated=5, n_final=4)
    with pytest.raises(AssertionError, match='disagree'):
        exec(_cell("_rl      = pd.read_csv(ckpt('01_rejection_log.csv'))"), ns)
