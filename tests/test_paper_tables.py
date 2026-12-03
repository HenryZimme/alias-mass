"""Tests paper_tables number formatting, missing-key refusal, the cross-validation dagger and that every table writes."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
import paper_tables as pt  # noqa: E402


def reg(recs):
    r = pt._Reg.__new__(pt._Reg)
    r.r = {k: {'value': v[0], 'lo': v[1], 'hi': v[2], 'n': v[3]} if isinstance(v, tuple) else
           {'value': v, 'lo': None, 'hi': None, 'n': None} for k, v in recs.items()}
    return r


def test_number_formats():
    assert pt.signed(0.1149) == '+0.115'
    assert pt.signed(-0.00034) == '$-$0.0003'      # one more decimal keeps the sign visible
    assert pt.signed(0.0) == '0.000'
    assert pt.signed(None) == '--'
    assert pt.plain(float('inf')) == r'$\infty$'


def test_missing_key_refuses():
    with pytest.raises(KeyError, match='no current record'):
        reg({})('cv.all.n8.uniform_minus_design')


def _cv_recs(tl_lo):
    recs = {}
    for b in ('all', 'lo', 'hi'):
        for n in pt.NS:
            for ref in ('uniform', 'log'):
                k = f'cv.{b}.n{n}.{ref}_minus_design'
                recs[k] = (0.05, 0.01, 0.09, 165)
                recs[k + '_tl'] = (0.05, tl_lo, 0.10, 165)
    return recs


def test_crossval_dagger_follows_two_level_interval(tmp_path):
    # the paired interval excludes 0 in both cases; only the two-level one decides the dagger
    pt.tab_crossval(reg(_cv_recs(-0.01)), tmp_path)
    assert r'+0.050$^\dagger$' in (tmp_path / 'tab_crossval.tex').read_text()
    pt.tab_crossval(reg(_cv_recs(0.02)), tmp_path)
    text = (tmp_path / 'tab_crossval.tex').read_text()
    assert r'$^\dagger$' not in text and '[+0.020, +0.100]' in text


def test_every_table_writes_from_a_complete_registry(tmp_path):
    class Stub:
        def __call__(self, key):
            if key.startswith('design.short.') and key.endswith('.times'):
                n = int(key.split('.n')[1].split('.')[0])
                return {'value': ','.join(f'{8 * i / (n - 1):.2f}' for i in range(n)), 'n': 165}
            return {'value': 0.1, 'lo': 0.05, 'hi': 0.15, 'n': 69}

        def v(self, key):
            return self(key)['value']
    for t in pt.TABLES:
        assert t(Stub(), tmp_path).read_text().count(r'\end{tabular')
