#!/usr/bin/env python3
"""Writes plotting.ipynb, the notebook that draws the paper's figures and tables from data/.

plotting.ipynb is a build output: edit this script, then regenerate it from
the project folder with
    python generate_plotting_notebook.py
It is the only notebook that writes figures: it empties figs/ first and refuses to
draw from a checkpoint that is missing or not current (lib/stages.py).
"""
import hashlib
import nbformat
from pathlib import Path


_SEEN = set()


def _id(src):
    # from the source, so a regenerated notebook differs only in cells whose text changed
    h = hashlib.md5(src.encode()).hexdigest()
    while h in _SEEN:
        h = hashlib.md5(h.encode()).hexdigest()
    _SEEN.add(h)
    return h


def _fmt(src: str) -> list:
    lines = src.split('\n')
    return [line + '\n' if i < len(lines) - 1 else line for i, line in enumerate(lines)]


def md(text):
    c = nbformat.v4.new_markdown_cell(source=_fmt(text)); c['id'] = _id(text); return c


def code(text):
    c = nbformat.v4.new_code_cell(source=_fmt(text)); c['id'] = _id(text); return c


cells = []

cells.append(md(r'''# Figures for "Efficient Bayesian Cadence Design for Single-Night Asteroid Rotation-Period Recovery" by Henry Zimmerman

With this notebook, you can draw the paper's figures and write its tables from the checkpoints in `data/` (or
`$CADENCE_DATA_DIR`). It runs on CPU, with no GPU needed, so Run All without worrying about your chip. `figs/` is emptied, and
figures only draw from current checkpoints. All the code is in
`lib/paper_figures.py`, with one function and PDF per figure. You can find all of the captions in
[the paper](https://arxiv.org/abs/2612.07100).'''))

cells.append(code(r"""import os, subprocess, sys, shutil
from pathlib import Path

IN_COLAB = 'google.colab' in sys.modules
# 'auto' picks the project folder (lib/, data/) by the rules below; 'github', 'drive' or 'local' forces one
SOURCE = 'auto'
REPO, REF = 'https://github.com/HenryZimme/alias-mass', os.environ.get('CADENCE_REF', 'v1.1.0')
DRIVE_PROJECT = Path('/content/drive/MyDrive/alias-mass')
if SOURCE not in ('auto', 'github', 'drive', 'local'):
    raise ValueError(f"SOURCE = {SOURCE!r}; use 'auto', 'github', 'drive' or 'local'")
# the repository the notebook was opened from: the nearest folder at or above the
# working directory that holds lib/ and data/
_opened_from = next((p for p in (Path.cwd(), *Path.cwd().parents)
                     if (p / 'lib').is_dir() and (p / 'data').is_dir()), None)
if 'CADENCE_PROJECT' in os.environ:
    PROJECT, _why = Path(os.environ['CADENCE_PROJECT']), 'CADENCE_PROJECT is set'
elif SOURCE == 'drive':
    if not IN_COLAB:
        raise RuntimeError("SOURCE = 'drive' needs Colab; set SOURCE to 'auto' to use this repository")
    if not DRIVE_PROJECT.parent.is_dir():
        from google.colab import drive
        drive.mount('/content/drive')
    PROJECT, _why = DRIVE_PROJECT, "SOURCE = 'drive'"
elif SOURCE == 'auto' and IN_COLAB and DRIVE_PROJECT.is_dir():
    PROJECT, _why = DRIVE_PROJECT, 'Drive is mounted and holds the project'
elif SOURCE == 'local' or (SOURCE == 'auto' and not IN_COLAB and _opened_from):
    if _opened_from is None:
        raise FileNotFoundError(f'no folder with lib/ and data/ at or above {Path.cwd()}; '
                                "open the notebook inside the project or set SOURCE to 'auto'")
    PROJECT, _why = _opened_from, 'the repository this notebook was opened from'
else:
    PROJECT = Path('/content/alias-mass') if IN_COLAB else Path.cwd() / 'alias-mass'
    if not (PROJECT / 'lib').is_dir():
        subprocess.run(['git', 'clone', '--depth', '1', '--branch', REF, REPO, str(PROJECT)], check=True)
    _why = f'clone of {REPO} at {REF}'
print(f'project: {PROJECT} ({_why})')
LIB  = Path(os.environ.get('CADENCE_LIB', str(PROJECT / 'lib')))
DATA = Path(os.environ.get('CADENCE_DATA_DIR', str(PROJECT / 'data')))
os.environ.setdefault('CADENCE_LIB', str(LIB))
os.environ.setdefault('CADENCE_DATA_DIR', str(DATA))
sys.path.insert(0, str(LIB))

import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore', message='.*Glyph.*missing from.*font.*')
# pandas 2.x announces that fillna on object columns will stop downcasting; the bool
# columns it is used on give the same result either way
warnings.filterwarnings('ignore', category=FutureWarning, message='.*Downcasting object dtype arrays.*')
# this notebook runs on CPU by design, so falc's notice that CuPy is missing says nothing
warnings.filterwarnings('ignore', category=UserWarning, message='falc: cupy unavailable')
import stages
import paper_figures as pf
pf.style()

FIGS = Path(os.environ.get('CADENCE_FIGS', str(PROJECT / 'figs')))
if FIGS.exists():
    shutil.rmtree(FIGS)
FIGS.mkdir(parents=True)
WRITTEN = []

def draw(fn, *inputs, **kw):
    stages.require(inputs, DATA)
    getattr(pf, fn)(DATA, FIGS, **kw)
    WRITTEN.append(kw.get('name', fn)); plt.show()

print(f'setup: data {DATA}, figures -> {FIGS}')"""))

def _literal(path, name):
    import ast
    for n in ast.parse(Path(path).read_text()).body:
        if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) == name:
            return ast.literal_eval(n.value)
    raise KeyError(name)


_PF = Path(__file__).resolve().parent / 'lib' / 'paper_figures.py'
FIG_INPUTS = _literal(_PF, 'FIG_INPUTS')
FIG_NAMES  = set(_literal(_PF, 'MAIN')) | set(_literal(_PF, 'APPENDIX'))

TITLES = {
    'fig_corpus':         'The corpus',
    'fig_proxy':          'Ranking cost',
    'fig_calibration':    'Proxy calibration',
    'fig_tradeoff':       'Trade-off across $P_\\mathrm{split}$',
    'fig_mechanism':      'Mechanism: the sampling reflection and the half-period alias',
    'fig_cadences':       'The designs',
    'fig_harmonic':       'Half-period alias and harmonic content',
    'fig_pipeline':       'Corpus construction',
    'fig_generalization': 'Generalization',
    'fig_prior_size':     'Prior size',
    'fig_dropout':        'Dropout: losing one exposure',
    'fig_signal':         'Alias-limited and noise-limited regimes',
}
# sections and order follow MAIN and APPENDIX in lib/paper_figures.py (the paper's order)
FIGS = ([('Main text', None)] + [(TITLES[f], f) for f in _literal(_PF, 'MAIN')]
        + [('Appendix', None)] + [(TITLES[f], f) for f in _literal(_PF, 'APPENDIX')])
assert set(TITLES) == set(FIG_INPUTS) == FIG_NAMES
for title, fn in FIGS:
    if fn is None:
        cells.append(md(f'## {title}'))
        continue
    cells.append(md(f'### {title} (`{fn}`)'))
    cells.append(code(f'draw({fn!r}, ' + ', '.join(repr(i) for i in FIG_INPUTS[fn]) + ')'))

cells.append(code(r"""EXPECTED = list(pf.MAIN) + list(pf.APPENDIX)
_miss    = sorted(set(EXPECTED) - set(WRITTEN))
assert not _miss, f'figures not drawn: {_miss}'
print(f'{len(WRITTEN)} figures in {FIGS}:', ', '.join(WRITTEN))"""))

cells.append(md(r'''## Manifest and tables

`figs/manifest.json` records, for every figure, the stamps of the checkpoints it was
drawn from and the code that drew it. `tests/figure_data_check.py` redraws each figure
from `data/` and then compares them. `tables/` gets one LaTeX `tabular` per paper table, and all of the numbers are
written in from the current records in `data/results.jsonl` by `lib/paper_tables.py`.
The very nice looking tables themselves are not here, you'll have to look to the paper for the `table` environment and captions for each.'''))

cells.append(code(r"""import json, hashlib, matplotlib, paper_tables
_fp = json.loads((DATA / '_stage_fingerprints.json').read_text())
_man = {'code': stages.CODE_VERSION, 'matplotlib': matplotlib.__version__,
        'paper_figures_md5': hashlib.md5((LIB / 'paper_figures.py').read_bytes()).hexdigest()[:12],
        'figures': {f: {i: _fp.get(i) for i in pf.FIG_INPUTS[f]} for f in WRITTEN}}
(FIGS / 'manifest.json').write_text(json.dumps(_man, indent=1, sort_keys=True))
TABLES = Path(os.environ.get('CADENCE_TABLES', str(PROJECT / 'tables')))
_tabs = paper_tables.write_all(DATA, TABLES)
print(f'manifest: {len(WRITTEN)} figures; {len(_tabs)} tables in {TABLES}:', ', '.join(_tabs))"""))

nb          = nbformat.v4.new_notebook()
nb['cells'] = cells
nb['metadata']['kernelspec'] = {'display_name': 'Python 3 (ipykernel)', 'language': 'python',
                                'name': 'python3'}
nb['metadata']['language_info'] = {'name': 'python', 'version': '3.10.0',
                                   'mimetype': 'text/x-python',
                                   'codemirror_mode': {'name': 'ipython', 'version': 3}}
out = Path('plotting.ipynb')
with open(out, 'w') as f:
    nbformat.write(nb, f)
nbformat.validate(nb)
print(f"wrote {out}  ({len(cells)} cells, valid nbformat {nb['nbformat']}.{nb['nbformat_minor']})")
