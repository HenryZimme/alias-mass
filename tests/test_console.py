"""Tests the console's plain-text copy in data/_console.log and its closing session line."""
import contextlib
import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests' / 'cpu_shim'), str(ROOT / 'lib')]

import config
import console


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(console, '_SESSION', {})
    return tmp_path


def _quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        f(*a, **k)
    return buf.getvalue()


def _logged(d):
    # drop the clock time each line starts with
    return [ln.split(' ', 1)[1] for ln in (d / '_console.log').read_text().splitlines()]


def test_console_log_keeps_stage_lines_and_steps_but_not_bars(data_dir):
    def run():
        with console.stage('§5 x'):
            b = console.bar(range(3), desc='loop', miniters=1)
            for _ in b:
                console.item('step: 1 of 3')
        console.item('result outside a stage: 7')
        console.skip('§6 y')
    _quiet(run)
    logged = _logged(data_dir)
    assert logged[0] == '§5 x: running'
    assert logged[1:4] == ['  step: 1 of 3'] * 3
    assert logged[4].startswith('§5 x: done in ')
    assert logged[5:] == ['  result outside a stage: 7', '§6 y: current, skipped']


def test_console_log_records_a_failed_stage(data_dir):
    def run():
        with console.stage('§5 x'):
            print('inside')
            raise ValueError()
    with pytest.raises(ValueError):
        _quiet(run)
    assert _logged(data_dir)[:2] == ['§5 x: running', 'inside']
    assert _logged(data_dir)[2].startswith('§5 x: failed after ')


def test_summary_counts_each_stage_once_with_its_last_outcome(data_dir):
    def run():
        with console.stage('§1 a'):
            pass
        console.skip('§2 b')
        console.skip('§1 a')
        with console.stage('§2 b'):
            pass
        console.skip('§3 c')
        console.summary('§10 this session', written=4)
    last = _quiet(run).splitlines()[-1]
    assert last.startswith('§10 this session: 1 stages run in ')
    assert last.endswith(', 2 skipped, 4 checkpoints written')
