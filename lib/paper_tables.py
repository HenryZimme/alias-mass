"""The paper's tables as LaTeX tabular bodies, with numbers from the current results-registry records.

No float, caption or label: the paper wraps each file in its own table environment and
\\input{}s it. Symbols use the paper's macros (\\Psplit, \\AR). Every table reads only
registry keys, so `write_all` fails on a missing or stale key instead of printing an old
number.
"""
import math
from pathlib import Path

import results
from config import N_OBS_VALUES

NS    = tuple(N_OBS_VALUES)
DP    = 3   # decimal places
BANDS = (('all', 'All'), ('lo', r'$P<\Psplit$'), ('hi', r'$P\geq \Psplit$'))
REFS  = (('uniform', 'vs uniform'), ('log', 'vs log'))


class _Reg:
    def __init__(self, data_dir):
        self.r = results.latest(data_dir)

    def __call__(self, key):
        if key not in self.r:
            raise KeyError(f'{key}: no current record in results.jsonl; rerun cadence.ipynb')
        return self.r[key]

    def v(self, key):
        return self(key)['value']


def signed(x, dp=DP):
    """x with an explicit sign and dp decimals, '--' for None or NaN."""
    # one more decimal where rounding would print +0.000 and hide the sign
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return '--'
    if x == 0:
        return f'{0:.{dp}f}'
    d = dp if round(x, dp) != 0 else dp + 1
    return f'{x:+.{d}f}'.replace('-', '$-$')


def plain(x, dp=DP):
    """x with dp decimals, '--' for None or NaN, infinity as a LaTeX symbol."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return '--'
    if math.isinf(x):
        return r'$\infty$'
    return f'{x:.{dp}f}'.replace('-', '$-$')


def _interval(r, fmt):
    return rf'[{fmt(r["lo"])}, {fmt(r["hi"])}]'


def _write(out, name, lines):
    p = Path(out) / f'{name}.tex'
    p.write_text(f'% {name} from data/results.jsonl by lib/paper_tables.py; regenerate, do not edit\n'
                 + '\n'.join(lines) + '\n')
    return p


def tab_crossval(reg, out):
    """held-out A_R (Monte Carlo alias rate) of uniform and of log minus the design's, per N and band.

    Each N has an estimate row and a row with the two-level bootstrap 95% interval; a
    dagger marks an estimate whose interval includes 0."""
    n_ast = {b: int(reg(f'cv.{b}.n{NS[0]}.uniform_minus_design_tl')['n']) for b, _ in BANDS}
    lines = [r'\setlength{\tabcolsep}{3pt}',
             r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}c' + 'r' * (2 * len(BANDS)) + '@{}}',
             r'\toprule',
             ' & ' + ' & '.join(rf'\multicolumn{{2}}{{c}}{{{lab} ($n={n_ast[b]}$)}}' for b, lab in BANDS) + r' \\',
             ' '.join(rf'\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(len(BANDS))),
             r'$N$ & ' + ' & '.join([lab for _, lab in REFS] * len(BANDS)) + r' \\',
             r'\midrule']
    for n in NS:
        est, ci = [str(n)], ['']
        for b, _ in BANDS:
            for ref, _ in REFS:
                k = f'cv.{b}.n{n}.{ref}_minus_design'
                tl = reg(k + '_tl')
                dag = r'$^\dagger$' if tl['lo'] <= 0 <= tl['hi'] else ''
                est.append(signed(reg.v(k)) + dag)
                ci.append(rf'{{\footnotesize{_interval(tl, signed)}}}')
        lines += [' & '.join(est) + r' \\', ' & '.join(ci) + r' \\[2pt]']
    lines += [r'\bottomrule', r'\end{tabular*}']
    return _write(out, 'tab_crossval', lines)




P6_CADS  = (('uniform', 'uniform'), ('log', 'log'), ('design', 'design'), ('random', 'random'))
P6_SETS  = (('a4_gt_a1', r'$A_4>A_1$'), ('a4_le_a1', r'$A_4\leq A_1$'))


def tab_halfperiod(reg, out):
    """held-out, P >= P_split, by A4 > A1 and A4 <= A1: per cadence the P/2 share and other failures.

    The two columns of a cadence sum to its A_R."""
    ncol = 2 * len(P6_CADS)
    lines = [r'\setlength{\tabcolsep}{3pt}',
             r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}c' + 'r' * ncol + '@{}}', r'\toprule',
             ' & ' + ' & '.join(rf'\multicolumn{{2}}{{c}}{{{lab}}}' for _, lab in P6_CADS) + r' \\',
             ' '.join(rf'\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(len(P6_CADS))),
             r'$N$ & ' + ' & '.join([r'$P/2$', 'other'] * len(P6_CADS)) + r' \\']
    for s, lab in P6_SETS:
        n_ast = int(reg(f'p6.{s}.n{NS[0]}.uniform.p2')['n'])
        lines += [r'\midrule', rf'\multicolumn{{{ncol + 1}}}{{@{{}}l}}{{{lab} ($n={n_ast}$)}} \\']
        for n in NS:
            cells = [str(n)]
            for c, _ in P6_CADS:
                cells += [plain(reg.v(f'p6.{s}.n{n}.{c}.p2')), plain(reg.v(f'p6.{s}.n{n}.{c}.other'))]
            lines.append(' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular*}']
    return _write(out, 'tab_halfperiod', lines)


def tab_recommended(reg, out):
    """recommended exposure times (h), one column per N so the table fits one text column; in-sample."""
    times = {}
    for n in NS:
        t = [float(x) for x in str(reg.v(f'design.short.n{n}.times')).split(',')]
        assert len(t) == n and t == sorted(t), (n, t)
        times[n] = t
    lines = [r'\begin{tabular}{@{}c' + 'r' * len(NS) + '@{}}', r'\toprule',
             r' & \multicolumn{%d}{c}{$N$} \\' % len(NS), r'\cmidrule(l){2-%d}' % (len(NS) + 1),
             r'Exposure & ' + ' & '.join(str(n) for n in NS) + r' \\', r'\midrule']
    for k in range(max(NS)):
        cells = [plain(times[n][k], 2) if k < n else '' for n in NS]
        lines.append(f'{k + 1} & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return _write(out, 'tab_recommended', lines)


TABLES = (tab_crossval, tab_halfperiod, tab_recommended)


def write_all(data_dir, out):
    """delete every tab_*.tex in `out`, write each table in TABLES there, and return the file names."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for p in out.glob('tab_*.tex'):
        p.unlink()
    reg = _Reg(data_dir)
    return [t(reg, out).name for t in TABLES]
