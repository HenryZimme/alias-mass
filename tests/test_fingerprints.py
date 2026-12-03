"""Tests that checkpoint fingerprints and cross-validation resume stamps follow code and
string literals but not comments or docstrings."""
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests' / 'cpu_shim'), str(ROOT / 'lib')]

import cross_validation as cval
import stages

# depends on falc.py, among others
FALC_STAGE = '03_calib_per_asteroid.parquet'


@pytest.fixture
def lib(tmp_path, monkeypatch):
    out = tmp_path / 'lib'
    shutil.copytree(ROOT / 'lib', out, ignore=shutil.ignore_patterns('__pycache__'))
    monkeypatch.setattr(stages, 'LIB', out)
    monkeypatch.setattr(cval, '__file__', str(out / 'cross_validation.py'))
    return out


def _edit(path, old, new):
    text = path.read_text()
    assert text.count(old) == 1, old
    path.write_text(text.replace(old, new))


def _keys():
    return stages.fingerprint(FALC_STAGE), cval._stamp([], {})


def test_comment_and_layout_edits_keep_the_fingerprint_and_stamp(lib):
    before = _keys()
    _edit(lib / 'falc.py', 'def freq_grid(n=None):',
          '# a comment the fingerprint ignores\n\n\ndef freq_grid(n=None):  # and another')
    assert _keys() == before


def test_docstring_edits_keep_the_fingerprint_and_stamp(lib):
    before = _keys()
    _edit(lib / 'falc.py', '"""linear trial-frequency grid', '"""reworded linear trial-frequency grid')
    _edit(lib / 'falc.py', '"""Runs FALC, the least-squares', '"""Reworded: runs FALC, the least-squares')
    assert _keys() == before


def test_code_edits_change_the_fingerprint_and_stamp(lib):
    before = _keys()
    _edit(lib / 'falc.py', 'def freq_grid(n=None):', 'def freq_grid(n=None, unused=0):')
    after = _keys()
    assert after[0] != before[0] and after[1] != before[1]


def test_string_literal_edits_change_the_fingerprint_and_stamp(lib):
    before = _keys()
    _edit(lib / 'falc.py', 'if (i < rows) falc_row(', 'if (i < rows)  falc_row(')
    after = _keys()
    assert after[0] != before[0] and after[1] != before[1]


def test_code_text_drops_only_leading_strings_of_module_class_and_function(tmp_path):
    src = tmp_path / 'm.py'
    src.write_text('"""doc."""\nclass A:\n    """doc."""\n    def f(self):\n        """doc."""\n'
                   '        return "kept"\n')
    text = stages.code_text(src)
    assert b'doc.' not in text and b"'kept'" in text
