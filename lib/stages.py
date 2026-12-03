"""Decides which checkpoints in data/ are current, moves stale ones aside and records the build environment.

Each checkpoint is stamped, when it is written, with a fingerprint of the config and
of the lib modules and input files that produce it. A module enters the fingerprint as
its syntax tree without docstrings (code_text), so editing a comment or a docstring
leaves every checkpoint current. A checkpoint is current only if its stamp matches the
fingerprint computed now and no upstream checkpoint on disk is stale; staleness
propagates down the dependency graph.
"""
from __future__ import annotations

import ast
import datetime
import hashlib
import json
import shutil
from pathlib import Path

LIB  = Path(__file__).resolve().parent
ROOT = LIB.parent

# the lib modules whose code computes each group of checkpoints
_CORPUS   = ('config.py', 'alcdef.py', 'fourier.py', 'gates.py')
_RECORDS  = ('config.py', 'alcdef.py', 'corpus.py')
_FOLDS    = _RECORDS + ('folds.py',)
# cuda_preload picks the array backend and sets the JAX precision of the loss
_FALC     = ('config.py', 'falc.py', 'cuda_preload.py')
_PROXY    = _FALC + ('alias_mass.py',)
_SHARED   = _RECORDS + _FALC + ('cadences.py', 'shared_ar.py')
_CALIB    = _SHARED + _PROXY + ('calibration.py',)
_DESIGN   = _RECORDS + _PROXY + ('cadences.py', 'cmaes.py', 'cross_validation.py')
_CV       = _DESIGN + ('folds.py',)
_CLOUD    = _RECORDS + _FALC + ('cadences.py', 'cross_validation.py', 'cloud.py')
_BENCH    = _SHARED + _PROXY + ('benchmark.py',)
_PRIOR    = _FOLDS + _PROXY + ('cadences.py', 'benchmark.py', 'prior_size.py')
_SIGNAL   = _RECORDS + _FALC + ('fourier.py', 'cadences.py', 'heldout.py', 'signal_limit.py')
_DROPOUT  = _FOLDS + _FALC + ('heldout.py', 'dropout.py')

# the shared reference set (shared_ar.py), read by the calibration and the proxy benchmark
_SHARED_OUT = ['02_fourier_models.parquet', '03_shared_cadences.parquet', '03_shared_ar.parquet']

# artifact -> (upstream artifacts, lib modules, extra input files under ROOT)
STAGES = {
    '01_gated_meta.parquet':        ([], _CORPUS, ()),
    '01_gated_phot.parquet':        ([], _CORPUS, ()),
    '01_gate_log.csv':              ([], _CORPUS, ()),
    '01_gate_values.parquet':       ([], _CORPUS, ()),
    '01_rejection_log.csv':         ([], _CORPUS, ()),
    '01_merge_drop_log.csv':        ([], _CORPUS, ()),
    '02_filtered_meta.parquet':     (['01_gated_meta.parquet'], _CORPUS, ('exclusions.csv',)),
    '02_filtered_phot.parquet':     (['01_gated_phot.parquet'], _CORPUS, ('exclusions.csv',)),
    '02_fourier_models.parquet':    (['02_filtered_meta.parquet', '02_filtered_phot.parquet'],
                                     _CORPUS, ('exclusions.csv',)),
    '00_pipeline_funnel.csv':       (['01_gate_log.csv', '01_rejection_log.csv',
                                      '02_filtered_meta.parquet'], _CORPUS, ('exclusions.csv',)),
    '07_folds.json':                (['02_fourier_models.parquet'], _FOLDS, ()),
    '07_fold_balance.csv':          (['07_folds.json'], _FOLDS, ()),
    '03_shared_cadences.parquet':   (['02_fourier_models.parquet'], _SHARED, ()),
    '03_shared_ar.parquet':         (['02_fourier_models.parquet'], _SHARED, ()),
    **{f'03_calib_{k}_{s}.{e}': (_SHARED_OUT, _CALIB, ())
       for s in ('short', 'short_lo', 'short_hi')
       for k, e in (('curve', 'csv'), ('summary', 'csv'), ('scatter', 'parquet'))},
    '03_calib_per_asteroid.parquet': (_SHARED_OUT, _CALIB, ()),
    '07_crossfit_short.parquet':    (['07_folds.json'], _CV, ()),
    '07_crossfit_summary_short.csv': (['07_crossfit_short.parquet'], _CV + ('heldout.py',), ()),
    '05_cloud.parquet':             (['02_fourier_models.parquet'], _CLOUD, ()),
    '05_cloud_cadences.parquet':    (['02_fourier_models.parquet'], _CLOUD, ()),
    **{f'06_proxy_vs_mc_{k}_N12_short.{e}': (_SHARED_OUT, _BENCH, ())
       for k, e in (('benchmark', 'csv'), ('scores', 'parquet'), ('refs', 'parquet'))},
    **{f'06_proxy_vs_mc_{k}_N12_short.csv': (['06_proxy_vs_mc_scores_N12_short.parquet'],
                                            ('config.py', 'benchmark.py'), ())
       for k in ('curves', 'parity')},
    '06_prior_sweep_short.parquet': (['07_folds.json'], _PRIOR, ()),
    '06_prior_refs_short.parquet':  (['07_folds.json'], _PRIOR, ()),
    '06_prior_sweep_summary_short.csv': (['06_prior_sweep_short.parquet'], ('config.py', 'prior_size.py'), ()),
    '08_signal_limit_per_asteroid.parquet': (['07_crossfit_short.parquet'], _SIGNAL, ()),
    '08_signal_limit_sweep.parquet': (['08_signal_limit_per_asteroid.parquet'], _SIGNAL, ()),
    '08_signal_limit_fits.csv':     (['08_signal_limit_sweep.parquet'], _SIGNAL, ()),
    '08_harmonic_test.csv':         (['07_crossfit_short.parquet'], _SIGNAL, ()),
    '08_a4_significance.csv':       (['02_filtered_phot.parquet'], _SIGNAL, ()),
    '09_degradation_per_asteroid.parquet': (['07_crossfit_short.parquet'], _DROPOUT, ()),
    '09_degradation_curve.parquet': (['09_degradation_per_asteroid.parquet'], _DROPOUT, ()),
    **{f'10_design_{k}_{b}.{e}': (['02_fourier_models.parquet'], _DESIGN, ())
       for b in ('short', 'medium', 'long') for k, e in (('runs', 'parquet'),)},
    **{f'10_design_{b}.csv': ([f'10_design_runs_{b}.parquet'], _DESIGN, ())
       for b in ('short', 'medium', 'long')},
}

# results-registry keys made from each checkpoint; filled by reporting.quantity
KEYS: dict[str, tuple[str, ...]] = {}

# stored with every registry record
CODE_VERSION = '1.0.0'

_PATH_KEYS = ('data_dir', 'alcdef_zip', 'lcdb_csv')
# per-run resume folders: consolidated into checkpoints above, not shipped
CACHE_DIRS = ('03_shared', '05_cloud', '07_crossfit', '10_design_short', '10_design_medium', '10_design_long')
_FP_FILE   = '_stage_fingerprints.json'
_ENV_FILE  = '00_environment.json'

# versions cadence.ipynb installs on Colab; requirements.txt mirrors them. CMA-ES and
# the alias-mass loss run through these packages, so a different version can change
# the designs
PINS = {'cma': '4.5.0', 'jax': '0.11.2', 'jaxlib': '0.11.2', 'jax-cuda12-plugin': '0.11.2'}


def _order():
    out, seen = [], set()

    def visit(n):
        if n in seen:
            return
        seen.add(n)
        for d in STAGES[n][0]:
            visit(d)
        out.append(n)
    for n in STAGES:
        visit(n)
    return out


def _cfg_blob():
    from dataclasses import asdict
    from config import cfg
    d = {k: v for k, v in asdict(cfg).items() if k not in _PATH_KEYS}
    return json.dumps(d, sort_keys=True, default=str).encode()


def _tree_text(node):
    # fields that are None or empty are left out, so the text does not depend on which
    # optional fields a Python version adds to a node (type_params in 3.12, for one)
    if isinstance(node, ast.AST):
        parts = [f'{k}={_tree_text(v)}' for k, v in ast.iter_fields(node)
                 if not (v is None or (isinstance(v, list) and not v))]
        return f"{type(node).__name__}({', '.join(parts)})"
    if isinstance(node, list):
        return '[' + ', '.join(map(_tree_text, node)) + ']'
    return repr(node)


def code_text(path):
    """the Python module at `path` as text of its syntax tree, without comments, docstrings or layout.

    A docstring is the leading string statement of the module, a class or a function;
    every other string literal (the FALC CUDA kernel source among them) stays in."""
    tree = ast.parse(Path(path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            first = node.body[0] if node.body else None
            if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                node.body = node.body[1:]
    return _tree_text(tree).encode()


def fingerprint(name):
    """12-hex-digit md5 of the config (paths excluded), the code of the modules of `name` (code_text) and its inputs."""
    _, mods, extra = STAGES[name]
    h = hashlib.md5(_cfg_blob())
    for m in sorted(set(mods)):
        h.update(m.encode()); h.update(code_text(LIB / m))
    for f in extra:
        p = ROOT / f
        h.update(f.encode()); h.update(p.read_bytes() if p.exists() else b'<missing>')
    return h.hexdigest()[:12]


def _load(data_dir):
    f = Path(data_dir) / _FP_FILE
    return json.loads(f.read_text()) if f.exists() else {}


def stamp(names, data_dir):
    """record the current fingerprint of each checkpoint in `names`; call right after writing them."""
    fps = _load(data_dir)
    for n in names:
        if not (Path(data_dir) / n).exists():
            raise FileNotFoundError(f'stamp: {n} was not written; run the cell that writes it first')
        fps[n] = fingerprint(n)
    (Path(data_dir) / _FP_FILE).write_text(json.dumps(fps, indent=1, sort_keys=True))


def status(data_dir):
    """{name: None (current) | reason} for every checkpoint on disk."""
    d, fps, out = Path(data_dir), _load(data_dir), {}
    for n in _order():
        if not (d / n).exists():
            continue
        ups, _, _ = STAGES[n]
        if n not in fps:
            out[n] = 'no stamp'
        elif fps[n] != fingerprint(n):
            out[n] = 'built by other code/config/inputs'
        else:
            bad    = [u for u in ups if out.get(u)]
            out[n] = f'upstream {bad[0]} stale' if bad else None
    return out


def audit(data_dir, dry_run=False, verbose=True, header='staleness audit'):
    """move every stale or unstamped checkpoint to <data_dir>/_stale_<timestamp>/ and drop its stamp.

    Staleness is transitive, so everything downstream of a stale checkpoint moves too.
    Returns {name: reason} of the stale checkpoints."""
    st = {n: why for n, why in status(data_dir).items() if why}
    if verbose:
        from console import item
        item(f'{header}: ' + (f'{len(st)} stale' + (' (dry run, nothing moved)' if dry_run else '')
                              if st else 'no stale checkpoints'), depth=0, progress=True)
        for n, why in st.items():
            item(f'{n}: {why}', progress=True)
    if st and not dry_run:
        q = Path(data_dir) / f'_stale_{datetime.datetime.now():%Y%m%dT%H%M%S}'
        q.mkdir(parents=True, exist_ok=True)
        for n in st:
            shutil.move(str(Path(data_dir) / n), str(q / n))
        fps = _load(data_dir)
        for n in st:
            fps.pop(n, None)
        (Path(data_dir) / _FP_FILE).write_text(json.dumps(fps, indent=1, sort_keys=True))
        if verbose:
            item(f'moved to {q.name}/; their stages recompute', progress=True)
    return st


def _loaded_version(name, have):
    """version of the module this process imports, falling back to package metadata.

    Metadata alone can report a stale second copy of a package (seen on Colab images)."""
    import importlib
    try:
        return importlib.import_module(name).__version__
    except Exception:
        return have.get(name)


def environment():
    """the Python and package versions and the GPU a run's numbers depend on.

    Package versions are those of the imported modules where importable; cupy and
    jax-cuda plugin versions come from package metadata; gpu is nvidia-smi's name and
    driver version, or None."""
    import platform
    import subprocess
    from importlib.metadata import distributions
    have = {(d.metadata['Name'] or '').lower().replace('_', '-'): d.version for d in distributions()}
    keep = ('numpy', 'scipy', 'pandas', 'pyarrow', 'matplotlib', 'cma', 'jax', 'jaxlib', 'tqdm', 'nbformat')
    env  = {'python': platform.python_version(), **{k: _loaded_version(k, have) for k in keep},
            **{k: v for k, v in sorted(have.items()) if k.startswith(('cupy', 'jax-cuda'))}}
    smi  = shutil.which('nvidia-smi')
    env['gpu'] = (subprocess.run([smi, '--query-gpu=name,driver_version', '--format=csv,noheader'],
                                 capture_output=True, text=True).stdout.strip() or None) if smi else None
    return env


def _code_paths():
    """array backend and FALC kernel used so far in this process."""
    import sys
    out = {}
    falc = sys.modules.get('falc')
    if falc is not None:
        out['array_backend'] = 'cupy' if falc.cp is not None else 'numpy'
        ok = getattr(falc, '_FUSED_OK', {}).get(falc.FALC_DTYPE)
        out['falc_kernel'] = 'unused' if ok is None else ('fused' if ok else 'gemm')
        out['falc_dtype']  = falc.FALC_DTYPE
    return out


def record_env(names, data_dir, env):
    """write <data_dir>/00_environment.json: each distinct environment once, and for every
    checkpoint in `names` the environment that last built it, with the code paths taken.

    Returns the 8-hex-digit key of `env`."""
    env = {**env, **_code_paths()}
    f   = Path(data_dir) / _ENV_FILE
    rec = json.loads(f.read_text()) if f.exists() else {'environments': {}, 'built_by': {}}
    key = hashlib.md5(json.dumps(env, sort_keys=True).encode()).hexdigest()[:8]
    rec['environments'][key] = env
    rec['built_by'].update({n: key for n in names})
    f.write_text(json.dumps(rec, indent=1, sort_keys=True))
    return key


def require(names, data_dir):
    """raise RuntimeError unless every checkpoint in `names` exists and is current."""
    st  = status(data_dir)
    bad = [(n, 'missing') for n in names if not (Path(data_dir) / n).exists()]
    bad += [(n, st[n]) for n in names if st.get(n)]
    if bad:
        raise RuntimeError('inputs not current; rerun cadence.ipynb:\n' +
                           '\n'.join(f'   {n}: {w}' for n, w in bad))


def missing_keys(data_dir):
    """{checkpoint: [registry keys]} for current checkpoints whose keys results.jsonl lacks.

    Their reporting functions fill these keys from the checkpoints without rerunning a stage."""
    import reporting  # noqa: F401  (its decorators fill KEYS)
    import results
    st, have = status(data_dir), results.latest(data_dir)
    return {n: [k for k in ks if k not in have] for n, ks in KEYS.items()
            if n in st and st[n] is None and any(k not in have for k in ks)}
