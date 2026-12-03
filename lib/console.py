"""Prints the run's console lines (stage headers, steps, text progress bars, timings) in one format.

The format is described in CODEBASE.md, section Console output, so a long log reads the
same in every stage. The module only prints (no logging module). Stage lines and steps
are also appended, with the clock time, to <DATA_DIR>/_console.log, so the progress of a
session whose browser tab disconnected can be read afterwards. Nothing here changes a
number, so stages.py does not fingerprint it.
"""
import json
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from tqdm import tqdm as _tqdm

# no monitor thread: the proxy benchmark times GPU calls between bar updates
_tqdm.monitor_interval = 0

# text bar, not the notebook widget: it survives in a saved notebook and in plain logs
_BAR = ('  {desc}: {percentage:3.0f}%|{bar:20}| {n_fmt}/{total_fmt} '
        '[{elapsed}<{remaining}, {rate_fmt}{postfix}]')


def fmt_dt(s):
    """duration `s` (seconds) as '4.2 s', '42 s', '4m 12s' or '1h 05m'."""
    if s < 10:
        return f'{s:.1f} s'
    if s < 60:
        return f'{s:.0f} s'
    m, s = divmod(int(round(s)), 60)
    if m < 60:
        return f'{m}m {s:02d}s'
    h, m = divmod(m, 60)
    return f'{h}h {m:02d}m'


class timer:
    """elapsed time since construction: float() in seconds, str() through fmt_dt."""
    def __init__(self):
        self.t0 = time.perf_counter()

    def __float__(self):
        return time.perf_counter() - self.t0

    def __str__(self):
        return fmt_dt(float(self))


def item(msg, depth=1, progress=False):
    """print `msg` indented two spaces per depth, without breaking a live bar.

    progress=True marks a count or status line that is not a result; it is recorded
    so results.stray_numbers accepts it."""
    _tqdm.write('  ' * depth + msg, file=sys.stdout)
    sys.stdout.flush()
    if not isinstance(sys.stdout, _Tee):
        _append('  ' * depth + msg)
    if progress:
        import results
        results.progress_line(msg)


def bar(iterable=None, desc='', total=None, unit='it', disable=False, **kw):
    """text tqdm bar on stdout: percentage, n/total, elapsed<remaining, rate."""
    return _tqdm(iterable, desc=desc, total=total, unit=unit, disable=disable,
                 file=sys.stdout, ascii=' #', mininterval=0.5, bar_format=_BAR, **kw)


def postfix(b, text, every=1.0):
    """show `text` after the bar's rate; redraw at most every `every` s, so a
    bar whose count moves slowly still shows elapsed time and where it is."""
    b.set_postfix_str(text, refresh=False)
    if not b.disable and time.time() - b.last_print_t >= every:
        b.refresh()


# a skipped stage replays what it printed when it ran, so a resumed notebook reads the
# same as a full run. Bars and timings are dropped: they describe that run, not the result
_TIME = re.compile(r' \((?:\d+(?:\.\d)? s|\d+m \d{2}s|\d+h \d{2}m)\)')
_BARLINE = re.compile(r'^\s*[^|]*: *\d+%\|')


def _log_path():
    # console output must never stop a run: without a config or a readable log the
    # stage is not recorded or replayed
    try:
        from config import DATA_DIR
        return Path(DATA_DIR) / '_stage_logs.json'
    except Exception:
        return None


def _append(line):
    path = _log_path()
    if path is None:
        return
    try:
        with open(path.with_name('_console.log'), 'a', encoding='utf-8') as f:
            f.write(f"{time.strftime('%H:%M:%S')} {line}\n")
    except OSError:
        pass


def _say(line):
    print(line, flush=True)
    _append(line)


def _read_logs(path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


class _Tee:
    def __init__(self, inner):
        self.inner, self.parts, self.pending = inner, [], ''

    def write(self, s):
        self.parts.append(s)
        # complete lines go to _console.log as they arrive; a bar redraw replaces the
        # unfinished line, so pending stays one line long. A stage inside a stage leaves
        # the logging to the outer one
        *done, self.pending = (self.pending + s).split('\n')
        self.pending = self.pending.rsplit('\r', 1)[-1]
        for ln in done if not isinstance(self.inner, _Tee) else ():
            ln = ln.rsplit('\r', 1)[-1].rstrip()
            if ln and not _BARLINE.match(ln):
                _append(ln)
        return self.inner.write(s)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def lines(self):
        out = []
        for ln in ''.join(self.parts).split('\n'):
            ln = ln.rsplit('\r', 1)[-1].rstrip()
            if ln and not _BARLINE.match(ln):
                out.append(_TIME.sub('', ln))
        return out


# seconds each stage took in this session, None for a skipped stage; read by summary
_SESSION = {}


def skip(label, why='current'):
    """print '<label>: <why>, skipped', then the lines the stage printed when it last ran."""
    _say(f'{label}: {why}, skipped')
    _SESSION[label] = None
    path = _log_path()
    for ln in (_read_logs(path).get(label, []) if path else []):
        print(ln)
    sys.stdout.flush()


@contextmanager
def stage(label):
    """context manager: print '<label>: running', then 'done in', 'stopped after' or 'failed after'.

    On success the stage's printed lines (bars and timings removed) and its duration are
    saved to <DATA_DIR>/_stage_logs.json for skip to replay."""
    _say(f'{label}: running')
    clock = timer()
    tee = _Tee(sys.stdout)
    sys.stdout = tee
    try:
        yield
    except KeyboardInterrupt:
        sys.stdout = tee.inner
        _say(f'{label}: stopped after {clock}')
        raise
    except BaseException:
        sys.stdout = tee.inner
        _say(f'{label}: failed after {clock}')
        raise
    sys.stdout = tee.inner
    path = _log_path()
    if path is not None:
        try:
            logs = _read_logs(path); logs[label] = tee.lines()
            logs.setdefault('_seconds', {})[label] = round(float(clock), 1)
            path.write_text(json.dumps(logs, indent=1, ensure_ascii=False))
        except Exception:
            pass
    _SESSION[label] = float(clock)
    _say(f'{label}: done in {clock}')


def summary(label, written):
    """print '<label>: <n> stages run in <time>, <m> skipped, <written> checkpoints written' for this session.

    A stage label seen twice (a cell run again) counts once, with its last outcome."""
    ran = [t for t in _SESSION.values() if t is not None]
    item(f'{label}: {len(ran)} stages run in {fmt_dt(sum(ran))}, {len(_SESSION) - len(ran)} skipped, '
         f'{written} checkpoints written', depth=0, progress=True)
