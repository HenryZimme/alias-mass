"""Fast CPU checks of pipeline invariants; golden_numbers.py locks the numbers themselves.

Run directly (not collected by pytest):  python tests/smoke.py   (uses tests/golden/fixture as data)

  1  fit_fourier       weights 1/sigma^2: matches an explicit weighted least-squares solve
  2  phase offsets     own stream, uniform, reproducible
  3  one estimator     per-asteroid alias_rate_model equals the batched corpus estimator; counts add up
  4  fixed-phase mode  RANDOM_PHASE=False fixes the phase by t mod P
  5  proxy agreement   JAX alias-mass loss equals array alias mass; alias mass in [0, 1]
  6  stages            stamp, transitive staleness, audit, require
  7  config overrides  CADENCE_CONFIG_OVERRIDES applies; unknown key raises
  8  sub-bands and cadences  P_SPLIT_HR = 2 x p_min_hr; anchored sampler respects the gap
"""
import os, sys, subprocess, json
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get('CADENCE_ROOT', Path(__file__).resolve().parent.parent))
os.environ.setdefault('CADENCE_DATA_DIR', str(ROOT / 'tests' / 'golden' / 'fixture'))
sys.path.insert(0, str(ROOT / 'tests' / 'cpu_shim'))
sys.path.insert(0, os.environ.get('CADENCE_LIB', str(ROOT / 'lib')))

import config
import alias_mass
import cadences as cad
import falc
import fourier

fails = []
def check(name, ok, msg=''):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {msg}")
    if not ok:
        fails.append(name)

print('1 fit_fourier')
rng = np.random.default_rng(0)
phi = rng.uniform(0, 1, 300); s = rng.uniform(0.005, 0.05, 300)
y = fourier.fourier_design(phi, 4) @ rng.normal(0, 0.1, 9) + rng.normal(0, s)
A = fourier.fourier_design(phi, 4); W = np.diag(1 / s ** 2)
ref = np.linalg.solve(A.T @ W @ A, A.T @ W @ y)
got = fourier.fit_fourier(phi, y, 4, sigma=s).coeffs
check('WLS 1/sigma^2', np.allclose(got, ref, atol=1e-10), f'max |d| = {np.abs(got-ref).max():.1e}')

print('2 phase offsets')
o1 = falc.trial_phase_offsets(5, 4000); o2 = falc.trial_phase_offsets(5, 4000)
check('reproducible', np.array_equal(o1, o2))
check('uniform on [0,1)', 0 <= o1.min() and o1.max() < 1 and abs(o1.mean() - 0.5) < 0.02)
check('independent of the noise stream',
      not np.allclose(o1[:10, 0], np.random.default_rng(5).uniform(0, 1, 10)))
check('RANDOM_PHASE default on', config.RANDOM_PHASE is True)

print('3 one estimator')
m = {'coeffs': np.array([0, .1, .05, .08, 0, 0, .02, .01, .03]), 'n_terms': 4}
for P, t in ((3.1, np.linspace(0, 8, 9)), (5.5, np.sort(rng.uniform(0, 8, 12)))):
    a = falc.alias_rate_model(m, P, t, 60, 0.04, 11)
    b = falc.alias_rate_corpus([m], [P], t, 60, 0.04, [11])[0]
    check(f'P={P}', a == b and a['correct'] + a['1day'] + a['halfperiod'] + a['other'] == 60,
          f"{a['alias_rate']:.3f}")

print('4 fixed-phase mode')
code = ('import numpy as np, falc, alias_mass;'
        'print(falc.trial_phase_offsets(1, 3) is None, alias_mass.proxy_phase_offsets().ravel().tolist())')
env = dict(os.environ, CADENCE_CONFIG_OVERRIDES=json.dumps({'RANDOM_PHASE': False}))
out = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True,
                     cwd=os.environ.get('CADENCE_LIB', str(ROOT / 'lib'))).stdout.strip()
check('offsets None, proxy at phase 0', out == 'True [0.0]', out)
jd = np.linspace(0, 8, 10) / 24
check('rotation_phase(None) == jd mod P', np.allclose(fourier.rotation_phase(jd, 5.0),
                                                      (jd % (5 / 24)) / (5 / 24)))

print('5 proxy agreement')
import benchmark as bm
import corpus as corp
import stages
import tempfile
recs = corp.bin_records('short')[:8]
models = [r._model for r in recs]; per = np.array([r.period for r in recs])
t    = np.linspace(0, 8, 10)
v, g = alias_mass.make_alias_mass_loss_fn(models, per, temperature=0.0032)(t.astype(np.float32))
corpus = {'oids': [r.object_id for r in recs], 'coeffs': np.stack([x['coeffs'] for x in models]),
          'periods': per, 'n_terms': 4}
am_ext = bm.proxy_matrix(t[None], corpus, 'am', temperature=0.0032)[0].mean()
check('JAX == array', abs(float(v) - am_ext) < 2e-3, f'{float(v):.5f} vs {am_ext:.5f}')
check('alias mass in [0, 1]', 0.0 <= float(v) <= 1.0)
check('gradient finite', bool(np.all(np.isfinite(np.asarray(g)))))

print('6 stages')
d = Path(tempfile.mkdtemp())
for n in ('02_fourier_models.parquet', '07_folds.json', '07_crossfit_short.parquet'):
    (d / n).write_text('x')
stages.stamp(['02_fourier_models.parquet', '07_folds.json', '07_crossfit_short.parquet'], d)
check('fresh stamps current', not any(stages.status(d).values()))
fp = json.loads((d / '_stage_fingerprints.json').read_text())
fp['02_fourier_models.parquet'] = 'other'
(d / '_stage_fingerprints.json').write_text(json.dumps(fp))
st = stages.status(d)
check('mismatch propagates downstream', bool(st['02_fourier_models.parquet'])
      and bool(st['07_folds.json']) and bool(st['07_crossfit_short.parquet']), str(st))
moved = stages.audit(d, verbose=False)
check('audit moves all three', len(moved) == 3 and not (d / '07_crossfit_short.parquet').exists())
try:
    stages.require(['07_crossfit_short.parquet'], d); check('require raises on missing', False)
except RuntimeError:
    check('require raises on missing', True)
check('fingerprint ignores paths', 'data_dir' in stages._PATH_KEYS)

print('7 config overrides')
code = 'import config; print(config.N_TRIALS, config.cfg.N_OBS_VALUES)'
env  = dict(os.environ, CADENCE_CONFIG_OVERRIDES=json.dumps({'N_TRIALS': 7, 'N_OBS_VALUES': [8, 12]}))
out = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True,
                     cwd=os.environ.get('CADENCE_LIB', str(ROOT / 'lib'))).stdout.strip()
check('applied', out == '7 (8, 12)', out)
env = dict(os.environ, CADENCE_CONFIG_OVERRIDES=json.dumps({'NOT_A_KEY': 1}))
r = subprocess.run([sys.executable, '-c', 'import config'], env=env, capture_output=True, text=True,
                   cwd=os.environ.get('CADENCE_LIB', str(ROOT / 'lib')))
check('unknown key raises', r.returncode != 0 and 'unknown config key' in r.stderr)

print('8 sub-bands and cadences')
check('P_SPLIT_HR = 2 x p_min_hr', abs(corp.P_SPLIT_HR - 2 * config.cfg.p_min_hr) < 1e-12, str(corp.P_SPLIT_HR))
c = cad.anchored_mingap_cadences(12, 500, 8.0, 0.25, np.random.default_rng(1))
check('anchored, gap >= 15 min', np.all(c[:, 0] == 0) and np.all(c[:, -1] == 8.0)
      and np.diff(c, axis=1).min() >= 0.25 - 1e-12)

print(f"\n{'ALL PASS' if not fails else 'FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
