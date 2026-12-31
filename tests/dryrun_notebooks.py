"""Run cadence.ipynb then plotting.ipynb top to bottom, cold, at reduced scale, in an isolated copy of the project.

    python tests/dryrun_notebooks.py [--n-ast 150] [--keep] [--cell-timeout 5400]

Checks: every cell of both notebooks executes in authored order, seeded only
with the gating outputs (01_gated_* subsampled, plus the gate logs, stamped as
current); when data/ has no 01_* files, the seed is 02_filtered_* with empty
gate logs. Afterwards every checkpoint in lib/stages.py exists and is current.
Figure PDFs are counted; the count against the paper figure list is asserted
inside plotting.ipynb. Then runs figure_audit.py, heldout_check.py,
figure_data_check.py, registry_nan_check.py, stray_numbers.py and the CPU
reporting test in test_results.py, and re-runs both notebooks without the
resume caches to check that no checkpoint changes.

Does not check production memory or runtime. Sizes come from
CADENCE_CONFIG_OVERRIDES; without a GPU, tests/cpu_shim stands in for CuPy and
JAX runs on CPU. Needs nbformat and nbclient. Production data/ and
exclusions.csv are never touched.
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, sys, time, traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ap   = argparse.ArgumentParser()
ap.add_argument('--n-ast', type=int, default=150, help='gated asteroids to seed')
ap.add_argument('--keep', action='store_true')
ap.add_argument('--cell-timeout', type=int, default=5400)
ap.add_argument('--prod-data', default=str(ROOT / 'data'))
ARGS = ap.parse_args()

SCR  = ROOT / 'data_dryrun_nb'
DATA = SCR / 'data'
LOG  = ROOT / 'dryrun_logs' / f"dryrun_nb_{time.strftime('%Y%m%dT%H%M%S')}.log"
LOG.parent.mkdir(exist_ok=True)
_fh = LOG.open('w')


def log(msg=''):
    print(msg, flush=True); _fh.write(msg + '\n'); _fh.flush()


OVERRIDES = {
    'N_OBS_VALUES': [8, 12],
    'N_TRIALS': 20,
    'CMA_MAX_FEVALS': 80, 'CMA_MAX_FEVALS_TOTAL': 100,
    'CMA_EXTRA_BUDGET': 20, 'CMA_N_RANDOM': 1,
    'SHARED_N_CAD': 40, 'SHARED_N_TRIALS': 60, 'DROPOUT_N_TRIALS': 4,
    'BENCH_N_CAD': 12, 'BENCH_MC_PER_OCTAVE': 1, 'BENCH_MC_MAX': 4, 'BENCH_AM_PHASES': [1, 2, 8, 16], 'BENCH_N_REP': 2, 'BENCH_N_BOOT': 20,
    'BENCH_GT_TRIALS': 60,
    'PRIOR_SWEEP_SIZES': [5, 10], 'PRIOR_SWEEP_BOOT': 5,
    'CV_K': 3, 'CV_N_RANDOM': 4, 'SIGNAL_N_TRIALS': 4, 'SIGNAL_LOG2_SIGMA': [-7.0, -3.0, 1.0], 'PRIOR_SWEEP_POOLS': 2, 'PRIOR_SWEEP_REF_TRIALS': 30,
    'CV_N_SEEDS': 2, 'APPENDIX_N_SEEDS': 1, 'CLOUD_N': 40, 'N_BOOT': 100,
}
SEEDED = ['01_gated_meta.parquet', '01_gated_phot.parquet', '01_gate_log.csv',
          '01_gate_values.parquet', '01_rejection_log.csv', '01_merge_drop_log.csv']

# a data folder that has only the 02_* checkpoints: seed from 02_filtered_* with empty
# gate logs, so every later step still runs for real
EMPTY_LOGS = {'01_gate_log.csv': ['object_id', 'gate', 'reason', 'period_hr', 'n_points'],
              '01_rejection_log.csv': ['object_id', 'reason_category', 'reason'],
              '01_merge_drop_log.csv': ['object_id', 'reason']}


def build_scratch():
    if SCR.exists():
        shutil.rmtree(SCR)
    SCR.mkdir()
    for d in ('lib', 'tests'):
        shutil.copytree(ROOT / d, SCR / d, ignore=shutil.ignore_patterns(
            '__pycache__', 'golden', 'data_dryrun*'))
    for f in ('exclusions.csv', 'lcdb_family.csv', 'generate_cadence_notebook.py', 'generate_plotting_notebook.py'):
        shutil.copy2(ROOT / f, SCR / f)
    import subprocess
    for g in ('generate_cadence_notebook.py', 'generate_plotting_notebook.py'):
        subprocess.run([sys.executable, g], cwd=SCR, check=True, capture_output=True)
    DATA.mkdir()
    prod = Path(ARGS.prod_data)
    gated = (prod / '01_gated_meta.parquet').exists()
    meta = pd.read_parquet(prod / ('01_gated_meta.parquet' if gated else '02_filtered_meta.parquet'))
    phot = pd.read_parquet(prod / ('01_gated_phot.parquet' if gated else '02_filtered_phot.parquet'))
    rng  = np.random.default_rng(0)
    bins = pd.cut(meta.period_hr, [0, 8, 16, 1e9], labels=['short', 'medium', 'long'])
    keep = []
    for b, g in meta.groupby(bins, observed=True):
        n = max(12, int(round(ARGS.n_ast * len(g) / len(meta))))
        keep += list(rng.choice(g.object_id.to_numpy(), min(n, len(g)), replace=False))
    meta[meta.object_id.isin(keep)].to_parquet(DATA / '01_gated_meta.parquet', index=False)
    phot[phot.object_id.isin(keep)].to_parquet(DATA / '01_gated_phot.parquet', index=False)
    for f in SEEDED[2:]:
        if (prod / f).exists():
            shutil.copy2(prod / f, DATA / f)
        elif f.endswith('.csv'):
            pd.DataFrame(columns=EMPTY_LOGS[f]).to_csv(DATA / f, index=False)
        else:
            pd.DataFrame({'object_id': meta[meta.object_id.isin(keep)].object_id.astype(str)}).to_parquet(
                DATA / f, index=False)
    # the gating step writes the session count, which puts a raw-sessions row at the top
    # of the funnel; seed it so fig_pipeline draws that row here too
    cnt = prod / '01_pipeline_counts.json'
    (DATA / cnt.name).write_text(cnt.read_text() if cnt.exists() else
                                 json.dumps({'n_raw_sessions': 10 * len(keep)}))
    e, _ = env()
    subprocess.run([sys.executable, '-c', 'import sys, stages; stages.stamp(sys.argv[1:], '
                    f'{str(DATA)!r})', *SEEDED], cwd=SCR / 'lib', env=e, check=True)
    log(f'scratch {SCR}: seeded {len(keep)} gated asteroids '
        f'({bins[meta.object_id.isin(keep)].value_counts().to_dict()})')


def env():
    e = dict(os.environ)
    e.update(CADENCE_PROJECT=str(SCR), CADENCE_DATA_DIR=str(DATA),
             CADENCE_LIB=str(SCR / 'lib'), CADENCE_FIGS=str(SCR / 'figs'),
             CADENCE_CONFIG_OVERRIDES=json.dumps(OVERRIDES), MPLBACKEND='Agg',
             XLA_PYTHON_CLIENT_PREALLOCATE='false')
    try:
        import cupy  # noqa: F401  (probe only)
        gpu = 'cupy'
    except Exception:
        e['PYTHONPATH'] = os.pathsep.join(
            [str(SCR / 'tests' / 'cpu_shim'), e.get('PYTHONPATH', '')]).rstrip(os.pathsep)
        gpu = 'cpu_shim'
    return e, gpu


def run_nb(name, e):
    import nbformat
    from nbclient import NotebookClient
    nb  = nbformat.read(SCR / name, as_version=4)
    old = dict(os.environ)
    os.environ.clear(); os.environ.update(e)
    client = NotebookClient(nb, timeout=ARGS.cell_timeout, kernel_name='python3',
                            resources={'metadata': {'path': str(SCR)}})
    rows, failed = [], None
    try:
        with client.setup_kernel():
            section = 'title'
            for i, cell in enumerate(nb.cells):
                if cell.cell_type == 'markdown':
                    first = cell.source.split('\n')[0]
                    if first.startswith('#'):
                        section = first.lstrip('# ').strip()[:48]
                    continue
                t0 = time.time()
                try:
                    client.execute_cell(cell, i)
                    status = 'PASS'
                except Exception as exc:
                    status, failed = 'FAIL', (i, section, exc)
                rows.append((i, section, status, time.time() - t0))
                log(f'  [{status}] {name[:-6]:<8} cell {i:>3}  {rows[-1][3]:8.1f}s  {section}')
                if failed:
                    break
    finally:
        os.environ.clear(); os.environ.update(old)
    nbformat.write(nb, SCR / name.replace('.ipynb', '_dryrun_executed.ipynb'))
    if failed:
        i, sec, exc = failed
        log(f'FAILED {name} at cell {i} ({sec}):')
        log(''.join(traceback.format_exception_only(type(exc), exc))[-4000:])
    return rows, failed


STATUS = """
import json, sys, stages
from pathlib import Path
d = Path(sys.argv[1]); st = stages.status(d)
print(json.dumps({n: ("missing" if not (d / n).exists() else st.get(n)) for n in stages.STAGES}))
"""


def main():
    import subprocess
    build_scratch()
    e, gpu = env()
    log(f'GPU path: {gpu}; overrides: {len(OVERRIDES)} keys')
    t_all        = time.time()
    rows, failed = run_nb('cadence.ipynb', e)
    if not failed:
        r2, failed = run_nb('plotting.ipynb', e)
        rows += r2
    log('-' * 78)
    st = json.loads(subprocess.run([sys.executable, '-c', STATUS, str(DATA)], cwd=SCR / 'lib',
                                   env=e, capture_output=True, text=True, check=True).stdout)
    bad  = {n: w for n, w in st.items() if w}
    figs = sorted(p.name for p in (SCR / 'figs').glob('*.pdf')) if (SCR / 'figs').exists() else []
    log(f"cells run: {len(rows)}  passed: {sum(r[2] == 'PASS' for r in rows)}  "
        f'wall: {time.time() - t_all:.0f}s')
    log(f'checkpoints current: {len(st) - len(bad)}/{len(st)}   figures: {len(figs)}')
    for n, w in bad.items():
        log(f'   NOT CURRENT {n}: {w}')
    slow = sorted(rows, key=lambda r: -r[3])[:8]
    log('slowest cells: ' + ', '.join(f'{r[0]}({r[1][:20]}) {r[3]:.0f}s' for r in slow))
    audit_ok = True
    if failed is None:
        au = subprocess.run([sys.executable, str(ROOT / 'tests' / 'figure_audit.py'), str(DATA),
                             str(SCR / 'figs_audit')], env=e, capture_output=True, text=True)
        audit_ok = au.returncode == 0
        log('figure audit (size, contrast, titles, width): ' + ('PASS' if audit_ok else 'FAIL'))
        for line in au.stdout.splitlines():
            if not line.startswith('ok'):
                log('   ' + line)
    post_ok = True
    if failed is None:
        for label, cmd in (
                ('held-out rule', [sys.executable, str(ROOT / 'tests' / 'heldout_check.py'), str(DATA)]),
                ('figure data check', [sys.executable, str(ROOT / 'tests' / 'figure_data_check.py'), str(DATA),
                                       str(SCR / 'figs')]),
                ('registry values computed', [sys.executable, str(ROOT / 'tests' / 'registry_nan_check.py'), str(DATA)]),
                ('numbers outside the registry', [sys.executable, str(ROOT / 'tests' / 'stray_numbers.py'),
                                                  str(SCR), str(SCR / 'cadence_dryrun_executed.ipynb')]),
                ('reporting on CPU from checkpoints', [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                                                       str(SCR / 'tests' / 'test_results.py'),
                                                       '-k', 'every_function_runs'])):
            r = subprocess.run(cmd, env={**e, 'CADENCE_REPORTING_FIXTURE': str(DATA)}, capture_output=True,
                               text=True, cwd=SCR)
            post_ok &= r.returncode == 0
            log(f"{label}: {'PASS' if r.returncode == 0 else 'FAIL'}")
            if r.returncode:
                for line in (r.stdout + r.stderr).splitlines()[-15:]:
                    log('   ' + line)
    release_ok = True
    if failed is None:
        listing = json.loads(subprocess.run(
            [sys.executable, '-c', 'import json, stages; print(json.dumps([list(stages.STAGES), stages.CACHE_DIRS]))'],
            cwd=SCR / 'lib', env=e, capture_output=True, text=True, check=True).stdout)
        names, _ = listing
        import release_data
        # keep only what the release ships (tests/release_data.py)
        for p in list(DATA.iterdir()):
            if not release_data.shipped(p.name, names):
                shutil.rmtree(p) if p.is_dir() else p.unlink()
        digest = lambda n: hashlib.sha256((DATA / n).read_bytes()).hexdigest()
        before = {n: digest(n) for n in names if (DATA / n).exists()}
        _, f3 = run_nb('cadence.ipynb', e)
        _, f4 = (None, None) if f3 else run_nb('plotting.ipynb', e)
        rewritten = [n for n, h in before.items() if digest(n) != h]
        release_ok = not (f3 or f4 or rewritten)
        log('release data only (tests/release_data.py): ' + ('PASS' if release_ok else 'FAIL'))
        for n in rewritten:
            log(f'   changed {n}')
    ok = failed is None and not bad and audit_ok and post_ok and release_ok
    log('DRY RUN ' + ('PASSED' if ok else 'FAILED') + f'   log: {LOG}')
    if not ARGS.keep and ok:
        shutil.rmtree(SCR)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
