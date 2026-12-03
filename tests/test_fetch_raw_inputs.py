"""Tests fetch_raw_inputs.py: download, checksum check, reuse of a good copy, rejection of a bad one."""
import hashlib
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fetch_raw_inputs as fr   # noqa: E402

BODY = {'a.zip': b'alcdef bytes' * 1000, 'b.csv': b'lcdb,bytes\n'}
PIN  = {k: (len(v), hashlib.sha256(v).hexdigest()) for k, v in BODY.items()}


@pytest.fixture
def served(monkeypatch):
    calls = []

    def urlopen(url):
        calls.append(url)
        return io.BytesIO(BODY[url.split('/files/')[1].split('?')[0]])
    monkeypatch.setattr(fr.urllib.request, 'urlopen', urlopen)
    return calls


def test_downloads_and_checks(tmp_path, served):
    assert fr.fetch(tmp_path, record='42', files=PIN) == []
    assert {p.name for p in tmp_path.iterdir()} == set(BODY)
    assert served[0] == 'https://zenodo.org/records/42/files/a.zip?download=1'


def test_keeps_a_good_copy_and_replaces_a_bad_one(tmp_path, served):
    (tmp_path / 'a.zip').write_bytes(BODY['a.zip'])
    (tmp_path / 'b.csv').write_bytes(b'stale')
    assert fr.fetch(tmp_path, record='42', files=PIN) == []
    assert len(served) == 1 and (tmp_path / 'b.csv').read_bytes() == BODY['b.csv']


def test_mismatch_is_reported_and_not_installed(tmp_path, served):
    pin = {'b.csv': (PIN['b.csv'][0], '0' * 64)}
    assert fr.fetch(tmp_path, record='42', files=pin) == ['b.csv']
    assert not (tmp_path / 'b.csv').exists() and (tmp_path / 'b.csv.part').exists()


def test_main_exit_code(tmp_path, served, monkeypatch):
    monkeypatch.setattr(fr, 'FILES', PIN)
    assert fr.main([str(tmp_path)]) == 0
    monkeypatch.setattr(fr, 'FILES', {'b.csv': (1, '0' * 64)})
    assert fr.main([str(tmp_path / 'x')]) == 1
