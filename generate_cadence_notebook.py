#!/usr/bin/env python3
"""Writes cadence.ipynb, the notebook that computes every result in the paper.

cadence.ipynb is a build output: edit this script, then regenerate it from
the project folder with
    python generate_cadence_notebook.py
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
    """convert raw string to nbformat source list (line-per-element)."""
    # raw-string cells (r"""...""") can end with a lone backslash that is a
    # no-op line-continuation in normal strings but a literal trailing
    # backslash here. stripped here s. t. emitted cell source is valid Python.
    if src.endswith('\\\n'):
        src = src[:-2]
    elif src.endswith('\\') and not src.endswith('\\\\'):
        src = src[:-1]
    lines = src.split('\n')
    return [line + '\n' if i < len(lines) - 1 else line
            for i, line in enumerate(lines)]


def md(text: str) -> nbformat.NotebookNode:
    c       = nbformat.v4.new_markdown_cell(source=_fmt(text))
    c['id'] = _id(text)
    return c


def code(text: str) -> nbformat.NotebookNode:
    c       = nbformat.v4.new_code_cell(source=_fmt(text))
    c['id'] = _id(text)
    return c


# --- cells ---

cells = []

# --- title, stage table ---
cells.append(md(r'''# Results for "Efficient Bayesian Cadence Design for Single-Night Asteroid Rotation-Period Recovery" by Henry Zimmerman

With this notebook, you can reproduce and read out every result
in the main paper from the raw ALCDEF and LCDB files.
If you're looking for the kind of information you'd usually find
in the paper, I recommend you read [the paper](https://arxiv.org/abs/2612.07100), as this notebook
only runs the code that computes the results.

For plots, go to `plotting.ipynb`, which draws the figures from this notebook's computations.

Run All in order. Each stage stamps its checkpoints in `data/` with a fingerprint of the
code, config and inputs that made them (`lib/stages.py`); §0b moves stale ones
to `data/_stale_<timestamp>/`, so a rerun only recomputes the outputs that changed.
A full rebuild takes about two hours on a T4 (~ 2 compute units/hr in Google Colab
as of 11/12/2026, corresponding to a total of ~ 0.50 USD for a full run). All run sizes
and settings are in `lib/config.py`. You can rescale a run with
`CADENCE_CONFIG_OVERRIDES` as the dry run in `tests/` does.

Output: `§n name: running`, then `done in <time>`, or `current, skipped`.
The indented lines are steps and results, and `saved:` names each
checkpoint as it is stamped (see format in CODEBASE.md).

| § | Stage | Writes | Figures |
|---|---|---|---|
| 0 | Bootstrap; every `built()` | `00_environment.json` (versions and GPU behind each checkpoint) | |
| 1a | Parse, merge, quality gates | `01_gated_meta/phot.parquet`, `01_gate_log.csv`, `01_gate_values.parquet`, `01_merge_drop_log.csv`, `01_rejection_log.csv`, `01_pipeline_counts.json` | pipeline |
| 1b | Visual inspection | `01_inspect_page*.png` | pipeline (inset) |
| 1c | Exclusions, truth models, funnel | `02_filtered_meta/phot.parquet`, `02_fourier_models.parquet`, `00_pipeline_funnel.csv` | pipeline, corpus |
| 1d–e | Corpus gate, readout | | |
| 2 | Folds | `07_folds.json`, `07_fold_balance.csv` | pipeline |
| 3a | Shared reference alias rates | `03_shared/`, `03_shared_cadences.parquet`, `03_shared_ar.parquet` | |
| 3b | Proxy validation | `03_calib_{curve,summary,scatter}_{short,short_lo,short_hi}`, `03_calib_per_asteroid.parquet` | calibration |
| 4 | Cross-validated design | `07_crossfit/`, `07_crossfit_short.parquet`, `07_crossfit_summary_short.csv` | mechanism, generalization, cadences |
| 5 | Out-of-sample results, random-cadence cloud | `05_cloud.parquet`, `05_cloud_cadences.parquet` | tradeoff |
| 6a | Ranking cost | `06_proxy_vs_mc_{benchmark,curves,parity}_N12_short.csv`, `06_proxy_vs_mc_{scores,refs}_N12_short.parquet` | proxy |
| 6b | Population size | `06_prior_sweep_short.parquet`, `06_prior_sweep_summary_short.csv`, `06_prior_refs_short.parquet` | prior_size |
| 7 | Recovery limits | `08_signal_limit_{per_asteroid,sweep}.parquet`, `08_signal_limit_fits.csv`, `08_harmonic_test.csv`, `08_a4_significance.csv` | signal, harmonic |
| 8 | Dropout; medium and long bins (not in the paper) | `09_degradation_{per_asteroid,curve}.parquet`, `10_design_{medium,long}.csv`, `10_design_runs_{medium,long}.parquet` | dropout |
| 9 | Recommended cadence | `10_design_short.csv`, `10_design_runs_short.parquet` | cadences |
| 10 | Results registry, checkpoint status | `results.jsonl`, `results_latest.csv` | |

The table shows what's computed and in what order. Each stage only reads what's
computed above it.

Every result in the paper is printed by a function in `lib/reporting.py` and
recorded, with its interval, method, seed and source checkpoints, in
`data/results.jsonl`. `results_latest.csv` has the newest value of each.'''))

# --- §0 bootstrap ---
cells.append(md(r'''## 0 · Bootstrap

This cell gets the run ready: it finds the project, installs the pinned packages and
checks the GPU.

It looks for the project (`lib/`, `data/`) in this order: `CADENCE_PROJECT` if you set it;
outside Colab, the repository you opened this notebook from; on Colab, `MyDrive/alias-mass`
if Drive is mounted and holds it; otherwise it clones the release at `CADENCE_REF`. On Colab
it then installs the pinned cma and jax, checks the GPU, and prints the versions that every
checkpoint records. Everything after §2 needs a GPU.

Settings: `SOURCE` (`'github'`, `'drive'` or `'local'` to force one), `CADENCE_REF` (default `v1.1.0`).'''))

cells.append(code(r"""import os, sys, subprocess, json, shutil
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
os.environ.setdefault('CADENCE_LIB',      str(PROJECT / 'lib'))
os.environ.setdefault('CADENCE_DATA_DIR', str(PROJECT / 'data'))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
sys.path.insert(0, os.environ['CADENCE_LIB'])
LIB = Path(os.environ['CADENCE_LIB'])

import console
from console import stage, skip, item, bar, timer
import cuda_preload

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import cfg

import warnings
# known-benign numerical and font noise. real warnings still show up
warnings.filterwarnings('ignore', message='.*Glyph.*missing from.*font.*')
# pandas 2.x announces that fillna on object columns will stop downcasting; the bool
# columns it is used on give the same result either way
warnings.filterwarnings('ignore', category=FutureWarning, message='.*Downcasting object dtype arrays.*')
warnings.filterwarnings('ignore', category=RuntimeWarning,
                        message='.*invalid value encountered.*')
warnings.filterwarnings('ignore', category=RuntimeWarning,
                        message='.*divide by zero encountered.*')

DATA = Path(cfg.data_dir)
DATA.mkdir(parents=True, exist_ok=True)
cfg.save()

EXCL = Path(os.environ['CADENCE_LIB']).parent / 'exclusions.csv'
EXCL.parent.mkdir(parents=True, exist_ok=True)

def ckpt(n): return DATA / n
def have(*n): return all(ckpt(x).exists() for x in n)

import stages
import results
REBUILT = set()
def built(*names):
    # stamp right after writing, s. t. an interrupted session leaves current stamps
    stages.stamp(names, DATA); REBUILT.update(names)
    stages.record_env(names, DATA, ENV)
    for n in names:
        item(f'saved: {n}', progress=True)

with stage('§0 bootstrap'):
    if IN_COLAB:
        def _pip(*a):
            subprocess.run([sys.executable, '-m', 'pip', *a, '-q'], check=True)
        _clock = timer()
        _pin = stages.PINS
        _pip('install', f"cma=={_pin['cma']}")
        import importlib.util as _u
        # Colab ships a CuPy built for its own CUDA; installing a second one on top
        # leaves two packages writing the same cupy/ directory
        if _u.find_spec('cupy') is None:
            _pip('install', 'cupy-cuda12x')
        # the plugin does not depend on the CUDA 12 libraries it loads; [with_cuda] installs them
        _pip('install', f"jax=={_pin['jax']}", f"jaxlib=={_pin['jaxlib']}",
             f"jax-cuda12-plugin[with_cuda]=={_pin['jax-cuda12-plugin']}",
             '-f', 'https://storage.googleapis.com/jax-releases/jax_cuda_releases.html')
        item(f"pip: cma {_pin['cma']}, cupy, jax {_pin['jax']} with the cuda12 plugin ({_clock})", progress=True)
        # a jax-cuda13 plugin left by the runtime registers the same "cuda" platform,
        # fails against the upgraded jaxlib, and keeps the cuda12 plugin from loading
        _stale = cuda_preload.stale_cuda_plugins()
        if _stale:
            _pip('uninstall', '-y', *_stale)
            item(f"pip: removed {', '.join(_stale)} (other cuda major)", progress=True)
            if 'jax' in sys.modules:
                raise RuntimeError('jax was loaded before the stale plugins were removed; '
                                   'Runtime > Restart session, then rerun this cell')

    _found = lambda p: 'found' if Path(p).exists() else 'missing'
    item(f'data:        {DATA}', progress=True)
    item(f'alcdef zip:  {cfg.alcdef_zip} ({_found(cfg.alcdef_zip)})', progress=True)
    item(f'lcdb csv:    {cfg.lcdb_csv} ({_found(cfg.lcdb_csv)})', progress=True)
    item(f'exclusions:  {EXCL} ({_found(EXCL)})', progress=True)
    item(f'n_obs:       {tuple(cfg.N_OBS_VALUES)}, t_block {cfg.T_BLOCK} h', progress=True)

    # --- GPU pre-flight (§3 onward) ---
    try:
        import cupy as cp
        item(f"cupy:        {cp.cuda.runtime.getDeviceProperties(0)['name'].decode()}", progress=True)
        GPU = True
    except Exception as e:
        item(f'cupy:        not available ({e}); gpu stages fail if reached', progress=True)
        GPU = False
    item(f"jax:         {cuda_preload.jax_check(expect_gpu=shutil.which('nvidia-smi') is not None)}",
         progress=True)
    ENV = stages.environment()
    item('versions:    ' + ', '.join(f'{k} {ENV[k]}' for k in ('python', 'numpy', 'scipy', 'pandas', 'cma'))
         + '; recorded per checkpoint in data/00_environment.json', progress=True)"""))

# --- §0b staleness check ---
cells.append(md(r"""### 0b · Staleness check

This makes sure nothing stale gets reused.

Any checkpoint whose stamp doesn't match the code, config and inputs that make it, or
whose inputs aren't current, is moved to `data/_stale_<timestamp>/` and its stage
recomputes. Nothing is deleted. If a stage that needs the GPU has to run and §0 found no
GPU, you'll get a warning here, before §3.

Settings: `AUDIT_DRY_RUN = True` lists what's stale without moving anything."""))

cells.append(code(r"""AUDIT_DRY_RUN = False
stages.audit(DATA, dry_run=AUDIT_DRY_RUN, header='§0b staleness check')
# every checkpoint built with the FALC code in falc.py needs the GPU; say so
# now rather than when §3 fails
_need_gpu = [n for n, (_, mods, _) in stages.STAGES.items() if 'falc.py' in mods and not ckpt(n).exists()]
if _need_gpu and not GPU:
    item(f'warning: no GPU, and {len(_need_gpu)} checkpoints from §3 onward need one to recompute; '
         'on Colab, Runtime > Change runtime type > T4 GPU, then Run All', depth=0, progress=True)"""))

# --- §1a parse, merge, gates ---
cells.append(md(r'''## 1 · Corpus

### 1a · Parse, merge, quality gates

This builds the gated corpus from the raw ALCDEF and LCDB files.

The release ships this stage's output (`data/01_gated_*.parquet`), so the cell is skipped
unless you delete `01_gated_meta.parquet`. To rerun it, run `python fetch_raw_inputs.py`
first: it downloads both raw files from their Zenodo record into `database/` and checks them.'''))

cells.append(code(r"""if have('01_gated_meta.parquet', '01_gated_phot.parquet'):
    skip('§1a parse, merge, gates')
elif not (Path(cfg.alcdef_zip).exists() and Path(cfg.lcdb_csv).exists()):
    raise FileNotFoundError(
        f'raw inputs not found:\n  {cfg.alcdef_zip}\n  {cfg.lcdb_csv}\n'
        'set cfg.alcdef_zip / cfg.lcdb_csv or provide the 01_gated_*.parquet checkpoints'
    )
else:
    with stage('§1a parse, merge, gates'):
        import gc
        from alcdef import (extract_alcdef_zip, load_alcdef_directory, load_summary,
                               join_summary, merge_by_asteroid, apply_selection, export_parquet)
        from gates import _fourier_on_record, run_gates, gate_values

        recs        = load_alcdef_directory(extract_alcdef_zip(cfg.alcdef_zip), verbose=True)
        recs        = join_summary(recs, load_summary(cfg.lcdb_csv))
        _n_sessions = len(recs)
        merged, merge_drop_log = merge_by_asteroid(recs); del recs; gc.collect()
        _n_merged = len(merged)
        merge_drop_log.to_csv(ckpt('01_merge_drop_log.csv'), index=False)

        selected, rejection_log = apply_selection(
            merged, p_min=cfg.p_min_hr, p_max=cfg.p_max_hr,
            min_points=cfg.min_points, min_amplitude=cfg.min_amplitude,
            required_quality=cfg.required_quality)
        del merged; gc.collect()
        _n_selected = len(selected)
        rejection_log.to_csv(ckpt('01_rejection_log.csv'), index=False)

        gate_log  = []
        gate_rows = []
        surviving = []
        for rec in bar(selected, 'quality gates', unit='ast'):
            ff = _fourier_on_record(rec)
            checks = run_gates(rec, ff)
            gate_rows.append(gate_values(rec, ff, checks))
            failed = next((g for g, (ok, _) in checks if not ok), None)
            if failed:
                _, reason = dict(checks)[failed]
                gate_log.append({'object_id': rec.object_id, 'gate': failed, 'reason': reason,
                                  'period_hr': rec.period, 'n_points': rec.n_points})
            else:
                surviving.append(rec)
        del selected; gc.collect()
        item(f'gates: {len(surviving)} pass, {len(gate_log)} rejected' + (':' if gate_log else ''), progress=True)
        if gate_log:
            for _g, _k in pd.DataFrame(gate_log)['gate'].value_counts().items():
                item(f'{_g:<28} {_k:>5}', depth=2, progress=True)
        pd.DataFrame(gate_log).to_csv(ckpt('01_gate_log.csv'), index=False)
        pd.DataFrame(gate_rows).to_parquet(ckpt('01_gate_values.parquet'), index=False)

        _counts = {'n_raw_sessions': _n_sessions,
                   'n_after_merge': _n_merged,
                   'n_after_selection': _n_selected,
                   'n_after_gates': len(surviving),
                   'n_gate_rejected': len(gate_log)}
        ckpt('01_pipeline_counts.json').write_text(json.dumps(_counts, indent=2))
        export_parquet(surviving, str(ckpt('01_gated_meta.parquet')),
                                  str(ckpt('01_gated_phot.parquet')))
        built('01_gated_meta.parquet', '01_gated_phot.parquet', '01_gate_log.csv',
              '01_gate_values.parquet', '01_rejection_log.csv', '01_merge_drop_log.csv')"""))

# --- §1b visual inspection ---
cells.append(md("### 1b · Visual inspection\n\nThis lets you look at every light curve before it's used.\n\nThey're phased at the LCDB period and sorted worst first by the RMS of their Fourier fit;\nasteroids already in `exclusions.csv` are marked with ✗. To exclude one, add a row to\n`exclusions.csv` (columns `object_id`, `reason`), and §1c reruns."))

cells.append(code(r"""if have('02_filtered_meta.parquet'):
    skip('§1b visual inspection', 'final corpus checkpoint present')
    item('delete 02_filtered_meta.parquet and rerun to re-inspect')
else:
    with stage('§1b visual inspection'):
        import gc
        from alcdef import ALCDEFRecord
        from fourier import phase_fold, fourier_design
        from gates import _fourier_on_record

        gated_meta = pd.read_parquet(ckpt('01_gated_meta.parquet'))
        gated_phot = pd.read_parquet(ckpt('01_gated_phot.parquet'))

        if EXCL.exists():
            _excl_df = pd.read_csv(EXCL, dtype=str)
            excl_ids = set(_excl_df['object_id'].str.strip())
        else:
            excl_ids = set()
        item(f'{len(gated_meta)} gated asteroids, {len(excl_ids)} in exclusions.csv', progress=True)

        phot_by_id = {oid: grp for oid, grp in gated_phot.groupby('object_id')}
        records    = []
        for row in gated_meta.itertuples(index=False):
            rec = ALCDEFRecord(
                object_number=getattr(row, 'object_number', None),
                object_name=getattr(row, 'object_name', None),
                mpcdesig=getattr(row, 'mpcdesig', None),
                mpccode=getattr(row, 'mpccode', None),
                period=getattr(row, 'period_hr', None),
                period_err=getattr(row, 'period_err_hr', None),
                amplitude=getattr(row, 'amplitude_mag', None),
                quality=getattr(row, 'quality', None),
                magband=getattr(row, 'magband', None),
            )
            pts = phot_by_id.get(row.object_id)
            if pts is not None:
                rec.data = pts[['jd', 'mag', 'magerr']].reset_index(drop=True)
            records.append((row.object_id, rec))
        del phot_by_id, gated_phot; gc.collect()

        rms_list = []
        for oid, rec in bar(records, 'rms fits', unit='ast'):
            ff = _fourier_on_record(rec)
            rms_list.append(ff.rms if ff is not None else np.inf)
        order          = np.argsort(rms_list)[::-1]
        sorted_records = [records[i] for i in order]
        del rms_list; gc.collect()

        N_COLS, N_ROWS = 5, 8
        PAGE_SIZE      = N_COLS * N_ROWS
        n_pages        = (len(sorted_records) + PAGE_SIZE - 1) // PAGE_SIZE
        item(f'{len(sorted_records)} asteroids on {n_pages} pages', progress=True)

        for page in range(n_pages):
            batch       = sorted_records[page * PAGE_SIZE:(page + 1) * PAGE_SIZE]
            n_rows_this = (len(batch) + N_COLS - 1) // N_COLS
            fig, axes = plt.subplots(n_rows_this, N_COLS,
                                     figsize=(N_COLS * 2.8, n_rows_this * 2.2))
            axes = np.array(axes).flatten()
            for i, (oid, rec) in enumerate(batch):
                ax = axes[i]
                ff = _fourier_on_record(rec)
                if ff is None or rec.data.empty:
                    ax.set_title(f'{oid}\nno fit', fontsize=6); ax.set_visible(True)
                    continue
                phi = phase_fold(rec.data['jd'].values, rec.period)
                mag = rec.data['mag'].values
                if ff.night_offsets is not None and ff.night_ids is not None:
                    mag = mag - ff.night_offsets[ff.night_ids]
                ax.errorbar(phi, mag,
                            yerr=np.where(np.isfinite(rec.data['magerr'].values),
                                          rec.data['magerr'].values, 0),
                            fmt='.k', ms=2, elinewidth=0.4, alpha=0.45)
                phi_d = np.linspace(0, 1, 300)
                ax.plot(phi_d, fourier_design(phi_d, ff.n_terms) @ ff.coeffs, 'r-', lw=0.9)
                ax.invert_yaxis()
                mark = ' ✗' if oid in excl_ids else ''
                ax.set_title(
                    f'{oid}{mark}\nP={rec.period:.3f}h  rms={ff.rms:.3f}',
                    fontsize=6, pad=2, color='firebrick' if oid in excl_ids else 'black')
                ax.tick_params(labelsize=5)
            for j in range(i + 1, len(axes)):
                axes[j].set_visible(False)
            fig.suptitle(f'Visual inspection page {page+1}/{n_pages}  (sorted by rms, worst first)',
                         y=1.01)
            plt.tight_layout()
            out_png = ckpt(f'01_inspect_page{page+1:03d}.png')
            plt.savefig(out_png, dpi=120, bbox_inches='tight')
            plt.show(); plt.close(fig); gc.collect()
            item(f'saved: {out_png.name}', progress=True)"""))

# --- §1b exclusions listing (read-only; edit exclusions.csv) ---
cells.append(code(r"""_ex = pd.read_csv(EXCL, dtype=str) if EXCL.exists() else pd.DataFrame(columns=['object_id', 'reason'])
item(f'§1b exclusions: {len(_ex)} in {EXCL.name}', depth=0, progress=True)
display(_ex.sort_values('object_id').reset_index(drop=True))"""))

# --- §1c exclusions and truth models ---
cells.append(md(r'''### 1c · Exclusions and truth models

This turns the gated corpus into the truth models every later stage uses.

It drops the asteroids in `exclusions.csv` and fits each remaining one with a
four-harmonic Fourier series at its LCDB period. It reruns by itself whenever
`exclusions.csv` changes.'''))

cells.append(code(r"""if have('02_filtered_meta.parquet', '02_fourier_models.parquet'):
    skip('§1c exclusions and truth models')
else:
    with stage('§1c exclusions and truth models'):
        import gc
        from alcdef import ALCDEFRecord, export_parquet
        from fourier import phase_fold
        from gates import _fourier_on_record

        gated_meta = pd.read_parquet(ckpt('01_gated_meta.parquet'))
        gated_phot = pd.read_parquet(ckpt('01_gated_phot.parquet'))

        if EXCL.exists():
            excl_df  = pd.read_csv(EXCL, dtype=str)
            excl_ids = set(excl_df['object_id'].str.strip())
            item(f'{len(excl_ids)} exclusions from {EXCL.name}', progress=True)
        else:
            excl_ids = set()
            item('no exclusions.csv; exporting all gated asteroids')

        kept_meta = gated_meta[~gated_meta['object_id'].isin(excl_ids)]
        kept_phot = gated_phot[~gated_phot['object_id'].isin(excl_ids)]
        item(f'kept {len(kept_meta)} of {len(gated_meta)} asteroids after exclusions', progress=True)

        phot_by_id    = {oid: grp for oid, grp in kept_phot.groupby('object_id')}
        final_records = []
        for row in kept_meta.itertuples(index=False):
            rec = ALCDEFRecord(
                object_number=getattr(row, 'object_number', None),
                object_name=getattr(row, 'object_name', None),
                mpcdesig=getattr(row, 'mpcdesig', None),
                mpccode=getattr(row, 'mpccode', None),
                period=getattr(row, 'period_hr', None),
                period_err=getattr(row, 'period_err_hr', None),
                amplitude=getattr(row, 'amplitude_mag', None),
                quality=getattr(row, 'quality', None),
                magband=getattr(row, 'magband', None),
            )
            pts = phot_by_id.get(row.object_id)
            if pts is not None:
                rec.data = pts[['jd', 'mag', 'magerr']].reset_index(drop=True)
            final_records.append(rec)
        del phot_by_id, gated_phot; gc.collect()

        export_parquet(final_records, str(ckpt('02_filtered_meta.parquet')),
                                      str(ckpt('02_filtered_phot.parquet')))

        rows = []
        for rec in bar(final_records, 'truth models', unit='ast'):
            ff = _fourier_on_record(rec, n_terms=cfg.fourier_n_terms)
            if ff is None: continue
            c = np.asarray(ff.coeffs, float)
            A = [float(np.hypot(c[2 * k - 1], c[2 * k])) for k in range(1, ff.n_terms + 1)]
            rows.append({'object_id': rec.object_id,
                         'coeffs': ','.join(f'{v:.10g}' for v in c),
                         'n_terms': ff.n_terms, 'amplitude': ff.amplitude, 'rms': ff.rms,
                         **{f'A{k}': A[k - 1] for k in range(1, ff.n_terms + 1)},
                         'A2_over_A1': A[1] / A[0] if A[0] else np.nan,
                         'A4_over_A1': (A[3] / A[0] if A[0] else np.nan) if ff.n_terms >= 4 else np.nan,
                         'm0': float(c[0])})
        pd.DataFrame(rows).to_parquet(ckpt('02_fourier_models.parquet'), index=False)
        item(f'{len(rows)} four-harmonic Fourier truth models', progress=True)
        built('02_filtered_meta.parquet', '02_filtered_phot.parquet', '02_fourier_models.parquet')"""))

# --- §1c funnel ---
cells.append(code(r"""# counts come from the §1a logs, so they are right whether or not §1a ran
# this session: merged = selected + coarse rejects; selected = gated + gate rejects
_gl      = pd.read_csv(ckpt('01_gate_log.csv'))
_rl      = pd.read_csv(ckpt('01_rejection_log.csv'))
_n_gated = len(pd.read_parquet(ckpt('01_gated_meta.parquet')))
_n_final = len(pd.read_parquet(ckpt('02_filtered_meta.parquet')))
_n_sel   = _n_gated + len(_gl)
_ex      = pd.read_csv(EXCL, dtype=str) if EXCL.exists() else pd.DataFrame(columns=['object_id', 'reason'])
_n_vis   = _ex.merge(pd.read_parquet(ckpt('01_gated_meta.parquet'))[['object_id']].astype(str))
_rows = [{'stage': '1_after_merge', 'n': _n_sel + len(_rl), 'detail': 'unique asteroids after session merge'},
         *({'stage': '  coarse_rejected', 'n': int(n), 'detail': k}
           for k, n in _rl.reason_category.value_counts().items()),
         {'stage': '2_after_coarse_sel', 'n': _n_sel, 'detail': 'period/amplitude/quality/n_points'},
         *({'stage': '  gate_rejected', 'n': int(n), 'detail': k}
           for k, n in _gl.gate.value_counts().items()),
         {'stage': '3_after_prog_gates', 'n': _n_gated, 'detail': 'all 5 programmatic gates'},
         *({'stage': '  visual_excluded', 'n': int(n), 'detail': k}
           for k, n in _n_vis.reason.value_counts().items()),
         {'stage': '4_final', 'n': _n_final, 'detail': 'analysis pool'}]
_c = ckpt('01_pipeline_counts.json')
if _c.exists() and json.loads(_c.read_text()).get('n_raw_sessions'):
    _rows.insert(0, {'stage': '0_raw_sessions', 'n': json.loads(_c.read_text())['n_raw_sessions'],
                     'detail': 'parsed ALCDEF sessions'})
funnel_df = pd.DataFrame(_rows)
assert _n_gated - _n_final == len(_n_vis), 'exclusions.csv and 02_filtered_meta disagree'
funnel_df.to_csv(ckpt('00_pipeline_funnel.csv'), index=False)
built('00_pipeline_funnel.csv')
import reporting
reporting.run(['funnel'], DATA)
display(funnel_df)"""))

# --- §1d corpus gate ---
cells.append(md('### 1d · Corpus gate'))

cells.append(code(r"""_models     = pd.read_parquet(ckpt('02_fourier_models.parquet'))
_n          = len(_models)
_meta_check = pd.read_parquet(ckpt('02_filtered_meta.parquet'))
_MIN_CORPUS = 30
if _n < _MIN_CORPUS:
    raise RuntimeError(
        f'only {_n} truth models, below the minimum of {_MIN_CORPUS}. '
        'check the quality-gate thresholds in config.py or review exclusions.csv'
    )
item(f'§1d corpus gate: {len(_meta_check)} asteroids, {_n} truth models '
     f'(minimum {_MIN_CORPUS}), passed', depth=0, progress=True)"""))

# --- §1e corpus readout ---
cells.append(md('### 1e · Corpus readout'))

cells.append(code(r"""meta_df  = pd.read_parquet(ckpt('02_filtered_meta.parquet'))
coeff_df = pd.read_parquet(ckpt('02_fourier_models.parquet'))
item(f'paper scope: short bin ({cfg.p_min_hr:g} <= P < {cfg.T_BLOCK:g} h, P below the night)',
     depth=0, progress=True)
reporting.run(['corpus_readout'], DATA)
display(meta_df[['object_id','period_hr','amplitude_mag','n_points','quality']].describe().round(2))"""))

# --- §2 folds ---
cells.append(md(r'''## 2 · Cross-validation folds

This splits the short bin (2.2 ≤ P < 8 h) into five folds, so every later result can be
scored on asteroids its design never saw.

I deal the asteroids round-robin into folds within two strata, periods below and above
$P_\textrm{split} = 2 P_\textrm{min} = 4.4$ h, and keep the first draw that DISCO (an energy
test, with labels permuted within the strata) accepts as balanced.'''))

cells.append(code(r"""import corpus as _cs
import folds as _fo
if have('07_folds.json', '07_fold_balance.csv'):
    skip('§2 folds')
else:
    with stage('§2 folds'):
        _recs_short = _cs.load_records(DATA, 'short')
        _fo.write(_fo.draw(_recs_short, cfg.CV_K), _recs_short, DATA)
        built('07_folds.json', '07_fold_balance.csv')
reporting.run(['fold_acceptance'], DATA)
display(pd.read_csv(ckpt('07_fold_balance.csv')).round(4))"""))

# --- §3a shared reference alias rates ---
cells.append(md(r'''## 3 · Proxy validation

### 3a · Shared reference alias rates

To judge alias mass, I first need what it stands in for: the alias rate $A_R$, the
fraction of noisy observations for which FALC (a two-harmonic least-squares period
search) recovers the wrong period.

I estimate it by Monte Carlo once, for a shared set of random cadences, on every short-bin
asteroid. Each asteroid gets one noise and phase stream, the same for every cadence, so
the cadences are compared fairly. §3b and the ranking cost (§6a) both read these rates.
An interrupted run picks up where it stopped.

Settings: `SHARED_N_CAD` (cadences per $N$), `SHARED_N_TRIALS` (trials per asteroid).'''))

cells.append(code(r"""import shared_ar
if have('03_shared_cadences.parquet', '03_shared_ar.parquet'):
    skip('§3a shared reference alias rates')
else:
    with stage('§3a shared reference alias rates'):
        shared_ar.run_shared('short')
        built('03_shared_cadences.parquet', '03_shared_ar.parquet')"""))

# --- §3b proxy validation ---
cells.append(md(r'''### 3b · Proxy validation

Does alias mass rank cadences the way the alias rate does, and at what temperature?

Spearman $\rho$ of alias mass and entropy against the shared $A_R$ reference, for the
shared random cadences and the named baselines, per $N$, over a sweep of posterior
temperatures, on every short-bin asteroid. The named baselines are scored here with the
same trials and seeds. Nothing is chosen on the data, so no asteroids need to be held out.
The table shows the short bin and its two sub-bands; the paper calls this the temperature
calibration.'''))

cells.append(code(r"""import calibration as cal
_fs = lambda _s: [f'03_calib_curve_{_s}.csv', f'03_calib_summary_{_s}.csv',
                  f'03_calib_scatter_{_s}.parquet']
_todo = [_s for _s in cal.SCOPES if not have(*_fs(_s))]
if not _todo and have('03_calib_per_asteroid.parquet'):
    skip('§3b proxy validation')
else:
    with stage(f"§3b proxy validation ({', '.join(cal.SCOPES)})"):
        cal.calibrate(cal.SCOPES)
        built(*[f for _s in cal.SCOPES for f in _fs(_s)])
        built('03_calib_per_asteroid.parquet')
reporting.run(['calibration'], DATA)
display(pd.concat([pd.read_csv(ckpt(f'03_calib_summary_{_s}.csv')) for _s in cal.SCOPES])
        [['scope', 'n_obs', 'tau_star', 'rho_am_tstar', 'rho_am_max', 'rho_h_tstar', 'ar_sd', 'n_ast']]
        .round(3))"""))

# --- §4 cross-validated design ---
cells.append(md(r'''## 4 · Cross-validated design

This designs a cadence in each fold without looking at that fold's asteroids.

CMA-ES (an evolution strategy that only needs loss values) minimizes the alias mass of the
other four folds, starting from 12 cadences. The run with the lowest training $A_R$ wins,
and every run is then scored on the held-out fold. I repeat this with different CMA-ES
seeds, keeping the same starting cadences. An interrupted run picks up where it stopped.

Settings: `CV_N_SEEDS` (replicates per fold and $N$).'''))

cells.append(code(r"""import cross_validation as cv
import heldout
if have('07_crossfit_short.parquet'):
    skip('§4 cross-validation')
else:
    with stage('§4 cross-validation'):
        cv.run_cross_validation('short')
        built('07_crossfit_short.parquet')
if have('07_crossfit_summary_short.csv'):
    skip('§4 cross-validation summary')
else:
    with stage('§4 cross-validation summary'):
        heldout.summarize(pd.read_parquet(ckpt('07_crossfit_short.parquet'))).to_csv(
            ckpt('07_crossfit_summary_short.csv'), index=False)
        built('07_crossfit_summary_short.csv')"""))

# --- §5 out-of-sample results ---
cells.append(md(r'''## 5 · Out-of-sample performance

How well do the designs do on asteroids they were never trained on?

An asteroid's held-out $A_R$ for the design is the mean over the replicate winners trained
without it. The intervals come from a paired bootstrap over asteroids, and from a
two-level bootstrap that also resamples the CMA-ES seeds. The random-cadence cloud, scored
with the same held-out seeds, is for the Pareto figure.

Settings: `CLOUD_N`, `CLOUD_N_OBS`.'''))

cells.append(code(r"""import cloud
reporting.run(['cv_headline', 'cv_structure', 'cma_starts', 'mechanism'], DATA)
if have('05_cloud.parquet', '05_cloud_cadences.parquet'):
    skip('§5 random-cadence cloud')
else:
    with stage('§5 random-cadence cloud'):
        cloud.run_cloud('short')
        built('05_cloud.parquet', '05_cloud_cadences.parquet')
reporting.run(['cloud_front'], DATA)
display(pd.read_csv(ckpt('07_crossfit_summary_short.csv')).round(3))"""))

# --- §6 ranking cost and population size ---
cells.append(md(r'''## 6 · Ranking cost and population size

### 6a · Ranking cost

How many Monte Carlo trials does it take to rank cadences as well as alias mass does?

Both are run over a range of budgets on the first shared cadences at $N = 12$, and scored
against an independent Monte Carlo reference. Cost is counted in projection rows: one per
asteroid per alias-mass phase or Monte Carlo trial. The measured GPU times are kept too,
but they depend on the card.

Settings: `BENCH_*`.

### 6b · Population size

How many training asteroids does the prior need? The paper calls this the prior size.

In each fold, subsamples of the training asteroids pick a cadence from a pool, and the pick
is scored on the held-out fold against the pick made with the whole training set.

Settings: `PRIOR_SWEEP_*`.'''))

cells.append(code(r"""import benchmark
import prior_size
_f6a = ['06_proxy_vs_mc_benchmark_N12_short.csv', '06_proxy_vs_mc_scores_N12_short.parquet',
        '06_proxy_vs_mc_refs_N12_short.parquet']
_s6a = ['06_proxy_vs_mc_curves_N12_short.csv', '06_proxy_vs_mc_parity_N12_short.csv']
if have(*_f6a):
    skip('§6a proxy vs monte carlo')
else:
    with stage('§6a proxy vs monte carlo'):
        benchmark.benchmark_proxy_vs_mc(n_obs=12, period_bin='short', n_cad=cfg.BENCH_N_CAD,
                                        am_phases=tuple(cfg.BENCH_AM_PHASES),
                                        mc_per_octave=cfg.BENCH_MC_PER_OCTAVE,
                                        mc_max=cfg.BENCH_MC_MAX, n_rep=cfg.BENCH_N_REP,
                                        gt_trials=cfg.BENCH_GT_TRIALS, n_top=tuple(cfg.BENCH_N_TOP),
                                        stop_top=cfg.BENCH_STOP_TOP)
        built('06_proxy_vs_mc_benchmark_N12_short.csv', '06_proxy_vs_mc_scores_N12_short.parquet',
              '06_proxy_vs_mc_refs_N12_short.parquet')
if have(*_s6a):
    skip('§6a bootstrap and parity')
else:
    with stage('§6a bootstrap and parity'):
        _bm = pd.read_csv(ckpt(_f6a[0]))
        _cv, _par = benchmark.summarize_proxy_benchmark(pd.read_parquet(ckpt(_f6a[1])),
                                                        int(_bm.n_ast.iloc[0]),
                                                        n_top=tuple(cfg.BENCH_N_TOP),
                                                        n_boot=cfg.BENCH_N_BOOT, table=_bm)
        _cv.to_csv(ckpt(_s6a[0]), index=False); _par.to_csv(ckpt(_s6a[1]), index=False)
        built('06_proxy_vs_mc_curves_N12_short.csv', '06_proxy_vs_mc_parity_N12_short.csv')
if have('06_prior_sweep_short.parquet', '06_prior_refs_short.parquet'):
    skip('§6b population size')
else:
    with stage('§6b population size'):
        prior_size.run_prior_sweep(period_bin='short', n_obs_list=(8, 12),
                                   sizes=tuple(cfg.PRIOR_SWEEP_SIZES),
                                   n_boot=cfg.PRIOR_SWEEP_BOOT, n_cad=cfg.BENCH_N_CAD,
                                   n_pools=cfg.PRIOR_SWEEP_POOLS,
                                   ref_trials=cfg.PRIOR_SWEEP_REF_TRIALS)
        built('06_prior_sweep_short.parquet', '06_prior_refs_short.parquet')
if not have('06_prior_sweep_summary_short.csv') or '06_prior_sweep_short.parquet' in REBUILT:
    prior_size.summarize_prior_sweep(pd.read_parquet(ckpt('06_prior_sweep_short.parquet'))).to_csv(
        ckpt('06_prior_sweep_summary_short.csv'), index=False)
    built('06_prior_sweep_summary_short.csv')
reporting.run(['bench', 'prior_size'], DATA)
_cv  = pd.read_csv(ckpt(_s6a[0])); _par = pd.read_csv(ckpt(_s6a[1]))
_r = f'regret_top{cfg.BENCH_STOP_TOP}'
display(_cv[(_cv.budget & (_cv.budget - 1)) == 0][['method', 'budget', 'rows', 'rho', 'rho_lo', 'rho_hi',
                                                   _r, f'{_r}_lo', f'{_r}_hi']].round(4))
display(_par[(_par.what == 'phases') & ((_par.phases & (_par.phases - 1)) == 0)].round(3))
display(pd.read_csv(ckpt('06_prior_sweep_summary_short.csv')).round(3))"""))

# --- §7 recovery limits ---
cells.append(md(r'''## 7 · Recovery limits

Where does design stop helping?

The noise sweep scores each cross-validation winner on its own held-out fold as the noise
grows. Then come the link between half-period failures and an asteroid's harmonic content,
and a test of whether the fourth harmonic ($A_4$) is significant in each asteroid's own
photometry.'''))

cells.append(code(r"""import signal_limit as sl
if have('08_signal_limit_per_asteroid.parquet'):
    skip('§7 noise sweep')
else:
    with stage('§7 noise sweep'):
        sl.noise_sweep((8, 12), n_trials=cfg.SIGNAL_N_TRIALS).to_parquet(
            ckpt('08_signal_limit_per_asteroid.parquet'), index=False)
        built('08_signal_limit_per_asteroid.parquet')
if not have('08_signal_limit_sweep.parquet', '08_signal_limit_fits.csv') \
        or '08_signal_limit_per_asteroid.parquet' in REBUILT:
    _sw = sl.summarize_noise(pd.read_parquet(ckpt('08_signal_limit_per_asteroid.parquet')))
    _sw.to_parquet(ckpt('08_signal_limit_sweep.parquet'), index=False)
    sl.fit_breakpoint(_sw[_sw.random_phase]).to_csv(ckpt('08_signal_limit_fits.csv'), index=False)
    built('08_signal_limit_sweep.parquet', '08_signal_limit_fits.csv')
if have('08_harmonic_test.csv'):
    skip('§7 harmonic correlation')
else:
    with stage('§7 harmonic correlation'):
        sl.harmonic_test()[0].to_csv(ckpt('08_harmonic_test.csv'), index=False)
        built('08_harmonic_test.csv')
if have('08_a4_significance.csv'):
    skip('§7 A4 significance')
else:
    with stage('§7 A4 significance'):
        sl.a4_significance().to_csv(ckpt('08_a4_significance.csv'), index=False)
        built('08_a4_significance.csv')
reporting.run(['noise_floor', 'half_period', 'a4_detection', 'p6_tables'], DATA)
display(pd.read_csv(ckpt('08_signal_limit_fits.csv'))
        .query("cadence in ['uniform', 'log', 'design']").round(3))"""))

# --- §8 appendix ---
cells.append(md(r'''## 8 · Dropout and the other period bins

### 8a · Dropout

What does losing one exposure cost? Each cross-validation winner is rescored on its
held-out fold with one exposure removed.

### 8b · Long periods

This isn't in the paper. It runs the design procedure on the medium and long bins
($P \ge 8$ h), where the night covers less than one rotation and most cadences alias. The
scores are on the asteroids the designs were chosen on, so treat the gains as upper bounds.'''))

cells.append(code(r"""from dropout import dropout_curve, summarize_dropout
if have('09_degradation_per_asteroid.parquet'):
    skip('§8a losing one exposure')
else:
    with stage('§8a losing one exposure'):
        dropout_curve('short', n_trials=cfg.DROPOUT_N_TRIALS).to_parquet(
            ckpt('09_degradation_per_asteroid.parquet'), index=False)
        built('09_degradation_per_asteroid.parquet')
if not have('09_degradation_curve.parquet') or '09_degradation_per_asteroid.parquet' in REBUILT:
    summarize_dropout(pd.read_parquet(ckpt('09_degradation_per_asteroid.parquet'))).to_parquet(
        ckpt('09_degradation_curve.parquet'), index=False)
    built('09_degradation_curve.parquet')
for _b in ('medium', 'long'):
    if have(f'10_design_{_b}.csv', f'10_design_runs_{_b}.parquet'):
        skip(f'§8b {_b}-bin design')
        continue
    with stage(f'§8b {_b}-bin design'):
        _runs, _fin = cv.design_bin(_b, n_reps=cfg.APPENDIX_N_SEEDS)
        _runs.to_parquet(ckpt(f'10_design_runs_{_b}.parquet'), index=False)
        _fin.to_csv(ckpt(f'10_design_{_b}.csv'), index=False)
        built(f'10_design_runs_{_b}.parquet', f'10_design_{_b}.csv')
reporting.run(['dropout'], DATA)"""))

# --- §9 recommended cadence ---
cells.append(md(r'''## 9 · Recommended cadence

This gives one cadence per $N$ to recommend, trained on every short-bin asteroid with the
same procedure. It's in-sample, so I never score it as evidence; the evidence is §5.'''))

cells.append(code(r"""if have('10_design_short.csv', '10_design_runs_short.parquet'):
    skip('§9 recommended cadence')
else:
    with stage('§9 recommended cadence'):
        _runs, _fin = cv.design_bin('short')
        _runs.to_parquet(ckpt('10_design_runs_short.parquet'), index=False)
        _fin.to_csv(ckpt('10_design_short.csv'), index=False)
        built('10_design_runs_short.parquet', '10_design_short.csv')
reporting.run(['bin_designs', 'excluded_alias', 'loss_precision'], DATA)
display(pd.read_csv(ckpt('10_design_short.csv')))"""))

# --- §10 registry and checkpoint status ---
cells.append(md(r'''## 10 · Results registry and checkpoint status

This makes sure every number in the paper is on record and current.

It fills any missing registry keys from current checkpoints, writes `results_latest.csv`,
and lists anything on disk that isn't current, which `plotting.ipynb` won't draw from. Every
stage line is also written, with the time, to `data/_console.log`, so you can follow a run
from the file if you lose the browser tab.'''))

cells.append(code(r"""_mk = stages.missing_keys(DATA)
if _mk:
    reporting.run([f.__name__ for f in reporting.FUNCS.values() if set(f.needs) & set(_mk)], DATA)
results.export(DATA)
_st     = stages.status(DATA)
_bad    = {n: w for n, w in _st.items() if w}
missing = [n for n in stages.STAGES if not ckpt(n).exists()]
item(f'§10 checkpoint status: {sum(w is None for w in _st.values())} current, {len(_bad)} not current, '
     f'{len(missing)} missing; {len(REBUILT)} rebuilt this session; '
     f'{len(results.latest(DATA))} current registry keys', depth=0, progress=True)
for _n, _w in _bad.items():
    item(f'not current: {_n} ({_w})', progress=True)
for _n in missing:
    item(f'missing: {_n}', progress=True)
for _n, _k in stages.missing_keys(DATA).items():
    item(f'registry keys still missing for {_n}: {len(_k)}', progress=True)
console.summary('§10 this session', written=len(REBUILT))"""))

cells.append(md(r'''## Done

Open `plotting.ipynb` and Run All to write the figures.'''))

# --- build notebook ---
nb          = nbformat.v4.new_notebook()
nb['cells'] = cells
nb['metadata']['kernelspec'] = {
    'display_name': 'Python 3 (ipykernel)',
    'language': 'python',
    'name': 'python3',
}
nb['metadata']['language_info'] = {
    'name': 'python',
    'version': '3.10.0',
    'mimetype': 'text/x-python',
    'codemirror_mode': {'name': 'ipython', 'version': 3},
}

out = Path('cadence.ipynb')
with open(out, 'w') as f:
    nbformat.write(nb, f)

import nbformat as _nbf
_nbf.validate(nb)
print(f"wrote {out}  ({len(cells)} cells, valid nbformat {nb['nbformat']}.{nb['nbformat_minor']})")
