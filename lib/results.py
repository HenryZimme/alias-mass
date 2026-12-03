"""Results registry: each reported number and the checkpoints it came from, in <data_dir>/results.jsonl.

A record is current while every source file still carries the stage stamp (or, for an
unstamped file, the md5) it had when the number was reported; numbers from a rebuilt
stage stop counting as current.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import re
from pathlib import Path

import console
import stages

RESULTS  = 'results.jsonl'
PROGRESS = '_progress_lines.jsonl'


def _data_dir(data_dir):
    if data_dir is not None:
        return Path(data_dir)
    from config import DATA_DIR
    return Path(DATA_DIR)


def _plain(x):
    if x is None:
        return None
    if hasattr(x, 'item'):
        x = x.item()
    # NaN means "not computed" and is stored as null; +-inf is a result (a censored ratio)
    if isinstance(x, float) and math.isnan(x):
        return None
    return x


def _source_ids(sources, d):
    stamps = stages._load(d)
    out = {}
    for s in sources:
        p = d / s
        if not p.exists():
            raise FileNotFoundError(f'report: source {s} is not in {d}')
        if s in stamps:
            out[s] = stamps[s]
        elif p.is_file():
            out[s] = 'md5:' + hashlib.md5(p.read_bytes()).hexdigest()[:12]
        else:
            raise ValueError(f'report: {s} is a directory with no stage stamp')
    return out


def _fmt(v, fmt):
    if v is None:
        return 'nan'
    if isinstance(v, str):
        return v
    if fmt:
        return format(v, fmt)
    if isinstance(v, bool) or isinstance(v, int):
        return str(v)
    return format(v, '.4g')


def line_for(label, value, lo=None, hi=None, n=None, unit='', fmt=None):
    """the console line of a record: 'label: value [lo, hi] unit (n = n)'."""
    s = f'{label}: {_fmt(value, fmt)}'
    if lo is not None or hi is not None:
        s += f' [{_fmt(lo, fmt)}, {_fmt(hi, fmt)}]'
    if unit:
        s += f' {unit}'
    if n is not None:
        s += f' (n = {n})'
    return s


def report(key, value, lo=None, hi=None, n=None, unit='', how='', sources=(), seed=None,
           label=None, fmt=None, data_dir=None, echo=True):
    """append one record to <data_dir>/results.jsonl and, if echo, print its line; return the record.

    Args:
        lo, hi:  interval ends; give both or neither. An interval requires `how`.
        n:       sample size behind the value (asteroids, cadences or draws, per key).
        how:     the estimator and, for an interval, its method, level and draws,
                 e.g. 'paired asteroid bootstrap, 5000 draws, 95% percentile'.
        sources: checkpoint names under data_dir (required); their stamps decide
                 whether the record is current.
        label:   printed in place of the key; fmt: format spec for value, lo and hi.
    """
    if (lo is None) != (hi is None):
        raise ValueError(f'report {key}: give both ends of the interval or neither')
    if lo is not None and not how:
        raise ValueError(f'report {key}: an interval needs `how`')
    if not sources:
        raise ValueError(f'report {key}: no source checkpoints')
    d = _data_dir(data_dir)
    value, lo, hi, n = (_plain(v) for v in (value, lo, hi, n))
    text = line_for(label or key, value, lo, hi, n, unit, fmt)
    rec = {'key': key, 'value': value, 'lo': lo, 'hi': hi, 'n': n, 'unit': unit,
           'how': how, 'seed': _plain(seed), 'sources': _source_ids(sources, d),
           'code': stages.CODE_VERSION,
           'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
           'line': text}
    with open(d / RESULTS, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')
    if echo:
        console.item(text)
    return rec


def _read_jsonl(p):
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]


def records(data_dir=None):
    """every record in results.jsonl, oldest first."""
    return _read_jsonl(_data_dir(data_dir) / RESULTS)


def is_current(rec, data_dir=None):
    """whether every source of `rec` exists and still has the stamp it was reported with."""
    d = _data_dir(data_dir)
    try:
        return _source_ids(rec['sources'], d) == rec['sources']
    except (FileNotFoundError, ValueError):
        return False


def latest(data_dir=None, current_only=True):
    """{key: newest record}, restricted to current records unless current_only is False."""
    d, out = _data_dir(data_dir), {}
    for r in records(d):
        out[r['key']] = r
    if current_only:
        out = {k: r for k, r in out.items() if is_current(r, d)}
    return out


def get(key, data_dir=None):
    """the newest current record of `key`; KeyError if there is none."""
    r = latest(data_dir).get(key)
    if r is None:
        raise KeyError(f'{key}: no current record in {RESULTS}; run its reporting function')
    return r


def export(data_dir=None):
    """write <data_dir>/results_latest.csv, one row per current key; return the DataFrame."""
    import pandas as pd
    d = _data_dir(data_dir)
    rows = [{**{k: v for k, v in r.items() if k != 'sources'},
             'sources': ';'.join(f'{s}@{h}' for s, h in sorted(r['sources'].items()))}
            for r in latest(d).values()]
    df = pd.DataFrame(rows).sort_values('key') if rows else pd.DataFrame()
    df.to_csv(d / 'results_latest.csv', index=False)
    return df


def progress_line(text, data_dir=None):
    """record a printed progress line, so stray_numbers accepts it."""
    # progress output must never stop a run; an unwritable data_dir only loses the record
    try:
        d = _data_dir(data_dir)
        with open(d / PROGRESS, 'a') as f:
            f.write(json.dumps({'line': text.strip()}) + '\n')
    except OSError:
        pass


_NUM = re.compile(r'(?<![A-Za-z_])\d')
# parts of a console line that hold digits but no result: notebook section labels,
# stage durations in parentheses, 'done in', 'stopped/failed after', and file names
_FRAME = (re.compile(r'§\d+[a-z]?'),
          re.compile(r' \((?:\d+(?:\.\d)? s|\d+m \d{2}s|\d+h \d{2}m)\)'),
          re.compile(r'done in (?:\d+(?:\.\d)? s|\d+m \d{2}s|\d+h \d{2}m)'),
          re.compile(r'(?:stopped|failed) after (?:\d+(?:\.\d)? s|\d+m \d{2}s|\d+h \d{2}m)'),
          re.compile(r'[\w./-]*\.(?:parquet|csv|json|jsonl|npz|pdf|png|tex|zip)\b'))
from console import _BARLINE  # noqa: E402  a tqdm bar line; one definition, in console


def stray_numbers(text, data_dir=None):
    """lines of console `text` holding a number that neither report() nor a progress line wrote."""
    d = _data_dir(data_dir)
    known = {r['line'] for r in records(d)} | {r['line'] for r in _read_jsonl(d / PROGRESS)}
    out = []
    for ln in text.splitlines():
        ln = ln.rsplit('\r', 1)[-1].strip()
        if not ln or ln in known or _BARLINE.match(ln):
            continue
        rest = ln
        for rx in _FRAME:
            rest = rx.sub('', rest)
        if _NUM.search(rest):
            out.append(ln)
    return out
