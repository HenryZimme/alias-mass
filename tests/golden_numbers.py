"""Number lock: a change to any number the main analysis paths produce fails this check.

    python tests/golden_numbers.py --build-fixture     # fixture is committed; rebuild only if data/ changes
    python tests/golden_numbers.py --update --reason "why the numbers moved"
    python tests/golden_numbers.py                     # check (exit 1 on any drift)

Runs the main number-producing paths (Fourier fit, FALC two-harmonic
least-squares period search after Harris et al. 1989, alias-mass proxies, the
shared reference set with the proxy calibration, folds, cross-validation, prior
sweep, signal limit) at toy scale, on a
committed 24-asteroid fixture, on CPU (tests/cpu_shim stands in for CuPy). The
cloud, benchmark, dropout and reporting paths are not covered. Integers and
strings must match exactly; floats to the per-key relative tolerance passed to
put(), from 1e-12 (float64 paths) to 1e-4 (JAX gradients). To accept new numbers:
--update --reason '...'.
"""
from __future__ import annotations
import argparse, json, os, shutil, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIX  = ROOT / 'tests' / 'golden' / 'fixture'
REF  = ROOT / 'tests' / 'golden' / 'numbers_v1.json'
LOGF = ROOT / 'tests' / 'golden' / 'numbers_log.md'

ap = argparse.ArgumentParser()
ap.add_argument('--build-fixture', action='store_true')
ap.add_argument('--update', action='store_true')
ap.add_argument('--reason', default='')
ap.add_argument('--only', default='', help='comma list of sections')
ARGS = ap.parse_args()

if ARGS.build_fixture:
    import numpy as np, pandas as pd
    src = ROOT / 'data'
    FIX.mkdir(parents=True, exist_ok=True)
    meta = pd.read_parquet(src / '02_filtered_meta.parquet')
    meta['object_id'] = meta.object_id.astype(str)
    m   = meta
    rng = np.random.default_rng(0)

    def pick(mask, n):
        ids = np.sort(m[mask].object_id.to_numpy())
        return list(rng.choice(ids, n, replace=False))
    # short bin (config.PERIOD_BINS) split at 2 p_min = 4.4 h (calibration sub-bands), plus 4 medium
    sh   = m.period_hr.between(2.2, 8.0, inclusive='left')
    keep = (pick(sh & (m.period_hr < 4.4), 9) + pick(sh & (m.period_hr >= 4.4), 11)
            + pick(m.period_hr.between(8.0, 16.0, inclusive='left'), 4))
    for f in ('02_filtered_meta.parquet', '02_fourier_models.parquet', '02_filtered_phot.parquet'):
        d = pd.read_parquet(src / f)
        d[d.object_id.astype(str).isin(keep)].to_parquet(FIX / f, index=False)
    print(f'fixture: {len(keep)} asteroids -> {FIX}')
    sys.exit(0)

# environment: must precede every lib import
WORK = Path(tempfile.mkdtemp(prefix='golden_'))
shutil.copytree(FIX, WORK / 'data')
os.environ.update(
    CADENCE_DATA_DIR=str(WORK / 'data'), CADENCE_LIB=str(ROOT / 'lib'), MPLBACKEND='Agg',
    CADENCE_CONFIG_OVERRIDES=json.dumps({
        'N_TRIALS': 20, 'CMA_N_RANDOM': 1, 'CMA_MAX_FEVALS': 40,
        'CMA_MAX_FEVALS_TOTAL': 50, 'CMA_EXTRA_BUDGET': 10}),
    JAX_PLATFORMS='cpu')
sys.path[:0] = [str(ROOT / 'tests' / 'cpu_shim'), str(ROOT / 'lib')]

import numpy as np
import pandas as pd

OUT: dict = {}


def put(key, val, tol=1e-12):
    """record a value under key; tol=None means exact match, otherwise rtol."""
    if isinstance(val, np.ndarray):
        val = val.tolist()
    elif isinstance(val, (np.floating, np.integer, np.bool_)):
        val = val.item()
    OUT[key] = {'v': val, 'tol': tol}


def cadences(n):
    from cadences import make_log, anchored_mingap_cadences
    r = anchored_mingap_cadences(n, 2, 8.0, 0.25, np.random.default_rng(n))
    return {'uniform': np.linspace(0, 8.0, n), 'log': make_log(n), 'rand0': r[0], 'rand1': r[1]}


def sec_fit():
    from fourier import fit_fourier
    ph   = pd.read_parquet(WORK / 'data' / '02_filtered_phot.parquet')
    meta = pd.read_parquet(WORK / 'data' / '02_filtered_meta.parquet')
    for oid in sorted(meta.object_id.astype(str))[:3]:
        g     = ph[ph.object_id.astype(str) == oid]
        P     = float(meta[meta.object_id.astype(str) == oid].period_hr.iloc[0])
        jd    = g.jd.to_numpy()
        phase = (jd % (P / 24.0)) / (P / 24.0)
        f     = fit_fourier(phase, g.mag.to_numpy(), 4, sigma=g.magerr.to_numpy(), jd=jd)
        put(f'fit/{oid}/coeffs', np.asarray(f.coeffs, float), 1e-9)


def sec_falc():
    import falc
    from corpus import bin_records
    recs = bin_records('short')
    put('falc/n_short', len(recs), None)
    for n in (8, 12):
        for name, t in cadences(n).items():
            ser = [falc.alias_rate_model(r._model, r.period, t, 20, 0.04, 100 + i)
                   for i, r in enumerate(recs)]
            bat = falc.alias_rate_corpus([r._model for r in recs], [r.period for r in recs],
                                         t, 20, 0.04, [100 + i for i in range(len(recs))])
            for k in ('alias_rate', 'halfperiod', '1day'):
                s = [d[k] for d in ser]
                assert s == [d[k] for d in bat], f'serial != batched: {name} N={n} {k}'
                put(f'falc/N{n}/{name}/{k}', s, None)


def sec_proxy():
    import alias_mass
    import benchmark as bm
    corpus = bm.load_corpus('short')
    put('proxy/oids', list(corpus['oids']), None)
    mods = [{'coeffs': c.astype(np.float64), 'n_terms': corpus['n_terms']} for c in corpus['coeffs']]
    for n in (8, 12):
        cs  = cadences(n)
        obs = np.stack(list(cs.values()))
        AMm = bm.proxy_matrix(obs, corpus, 'am')
        put(f'proxy/N{n}/am_matrix', AMm, 1e-10)
        put(f'proxy/N{n}/h_matrix', bm.proxy_matrix(obs, corpus, 'h'), 1e-10)
        fn = alias_mass.make_alias_mass_loss_fn(mods, corpus['periods'], temperature=0.0032)
        for j, (name, t) in enumerate(cs.items()):
            v, g = fn(np.asarray(t, np.float32))
            put(f'proxy/N{n}/{name}/jax_am', float(v), 1e-6)
            put(f'proxy/N{n}/{name}/jax_grad', np.asarray(g, float), 1e-4)
            assert abs(float(v) - AMm[j].mean()) < 2e-3, \
                f'JAX vs array alias mass disagree: {name} N={n} {float(v)} {AMm[j].mean()}'


def sec_calib():
    import calibration as cal
    import corpus as corp
    import shared_ar
    recs = corp.bin_records('short')
    put('calib/oids', [str(r.object_id) for r in recs], None)
    for n in (8, 12):
        obs = np.stack(list(cadences(n).values()))
        put(f'calib/N{n}/alias_rate', shared_ar.counts(obs, recs, 10, 3)['alias_rate'].mean(1), 1e-12)
        AM, H = cal.proxies(obs, recs, [0.0032, 0.01])
        put(f'calib/N{n}/AM', AM.mean(-1), 1e-9)
        put(f'calib/N{n}/H', H.mean(-1), 1e-9)
    shared_ar.run_shared(n_cad=24, n_trials=8, data_dir=WORK / 'data', verbose=False)
    sm = cal.calibrate(('short', 'short_lo'), n_temps=6, n_fine=0, data_dir=WORK / 'data', verbose=False)
    for scope in ('short', 'short_lo'):
        for c in ('tau_star', 'T_star', 'rho_am_tstar', 'rho_am_max', 'rho_h_tstar', 'n_ast'):
            put(f'calib/{scope}/{c}', sm[sm.scope == scope][c].to_numpy(float), 1e-6)


def _folds():
    import corpus as corp
    import folds as fo
    if not (WORK / 'data' / '07_folds.json').exists():
        recs = corp.load_records(WORK / 'data', 'short')
        fo.write(fo.draw(recs, 2, 42, n_perm=99), recs, WORK / 'data')


def sec_folds():
    import json
    _folds()
    j = json.loads((WORK / 'data' / '07_folds.json').read_text())
    put('folds/assignment', sorted([k, v] for k, v in j['assignment'].items()), None)
    put('folds/attempts', [a['p'] for a in j['attempts']], 1e-12)


def sec_crossfit():
    import cross_validation as cval
    import heldout as ho
    _folds()
    df = cval.run_cross_validation('short', n_obs_values=(8,), data_dir=WORK / 'data', verbose=False,
                                   max_fevals=40, n_trials=20, n_reps=2)
    df = df.sort_values(['fold', 'n_obs', 'rep', 'split', 'role', 'run', 'object_id'])
    w = df[df.winner.fillna(False).astype(bool) & (df.split == 'heldout')]
    put('crossfit/winner_init', sorted(set(w.run)), None)
    # exposure times of the winners as numbers: the last bits differ between numpy versions
    put('crossfit/obs_times', [[float(x) for x in t.split(',')] for t in sorted(set(w.obs_times))], 1e-12)
    put('crossfit/alias_rate', df[df.split == 'heldout'].alias_rate.to_numpy(float), 1e-12)
    put('crossfit/alias_rate_train', df[df.split == 'train'].alias_rate.to_numpy(float), 1e-12)
    put('crossfit/alias_rate_select', df[df.split == 'select'].alias_rate.to_numpy(float), 1e-12)
    s = ho.summarize(df, n_boot=200)
    for c in s.columns:
        if c not in ('band',):
            put(f'crossfit/summary/{c}', s[c].to_numpy(float), 1e-9)


def sec_prior():
    import prior_size
    _folds()
    df = prior_size.run_prior_sweep('short', n_obs_list=(8,), sizes=(4, 8), n_boot=5,
                                    n_cad=12, ref_trials=20, n_pools=1, out_path=WORK / 'sweep.parquet',
                                    out_refs=WORK / 'refs.parquet', verbose=False)
    for c in ('frac_lo', 'top1_ar_heldout', 'excess_pp', 'rho_raw'):
        put(f'prior/{c}', df[c].to_numpy(float), 1e-9)
    sm = prior_size.summarize_prior_sweep(df)
    for c in sm.columns:
        if pd.api.types.is_numeric_dtype(sm[c]):
            put(f'prior/summary/{c}', sm[c].to_numpy(float), 1e-9)


def sec_signal():
    import signal_limit as sl
    import cross_validation as cval
    _folds()
    cval.run_cross_validation('short', n_obs_values=(8,), data_dir=WORK / 'data', verbose=False,
                              max_fevals=40, n_trials=20, n_random=0, n_reps=1)
    per = sl.noise_sweep(n_obs_values=(8,), sigmas=(0.04,), n_trials=10, data_dir=WORK / 'data',
                         verbose=False)
    df = sl.summarize_noise(per).sort_values(['cadence', 'random_phase', 'band'])
    put('signal/cadences', list(df.cadence), None)
    put('signal/alias_rate', df.alias_rate.to_numpy(float), 1e-12)
    put('signal/half_share', df.half_share.to_numpy(float), 1e-12)
    put('signal/oneday_share', df.oneday_share.to_numpy(float), 1e-12)
    ht, hs = sl.harmonic_test(data_dir=WORK / 'data')
    put('signal/harmonic/p2_rate', ht.sort_values('object_id').p2_rate_uniform.to_numpy(float), 1e-12)
    put('signal/harmonic/rho', hs['rho'], 1e-9)
    a4 = sl.a4_significance(data_dir=WORK / 'data')
    put('signal/a4_z', a4.sort_values('object_id').z_A4.to_numpy(float), 1e-9)


SECTIONS = dict(fit=sec_fit, falc=sec_falc, proxy=sec_proxy, calib=sec_calib, folds=sec_folds,
                crossfit=sec_crossfit, prior=sec_prior, signal=sec_signal)


def compare(ref, new):
    bad = []
    for k, r in ref.items():
        if k not in new:
            bad.append(f'MISSING {k}'); continue
        a, b, tol = r['v'], new[k]['v'], r['tol']
        if tol is None:
            if a != b:
                bad.append(f'DIFF {k}: {str(a)[:120]} -> {str(b)[:120]}')
            continue
        a, b = np.asarray(a, float), np.asarray(b, float)
        if a.shape != b.shape:
            bad.append(f'SHAPE {k}: {a.shape} -> {b.shape}'); continue
        ok = np.isclose(a, b, rtol=tol, atol=tol * 1e-3, equal_nan=True)
        if not ok.all():
            d = np.nanmax(np.abs(a - b))
            bad.append(f'DIFF {k}: {int((~ok).sum())}/{ok.size} off, max |d|={d:.3g} (tol {tol})')
    bad += [f'NEW {k}' for k in new if k not in ref]
    return bad


def main():
    only = [s for s in ARGS.only.split(',') if s] or list(SECTIONS)
    for s in only:
        t0 = time.time()
        SECTIONS[s]()
        print(f'  {s:<9} {time.time() - t0:6.1f}s', flush=True)
    shutil.rmtree(WORK, ignore_errors=True)
    if ARGS.update:
        if not ARGS.reason:
            sys.exit('--update needs --reason')
        ref   = json.loads(REF.read_text()) if REF.exists() else {}
        drift = compare({k: v for k, v in ref.items() if k.split('/')[0] in only}, OUT) if ref else []
        ref   = {k: v for k, v in ref.items() if k.split('/')[0] not in only}
        ref.update(OUT)
        REF.write_text(json.dumps(ref, indent=0, sort_keys=True))
        with LOGF.open('a') as f:
            f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} [{','.join(only)}] {ARGS.reason}"
                    f' ({len(drift)} keys moved)\n')
            for line in drift:
                f.write(f'    - {line}\n')
        print(f'updated {REF.name}: {len(OUT)} keys, {len(drift)} moved')
        return 0
    ref = json.loads(REF.read_text())
    bad = compare({k: v for k, v in ref.items() if k.split('/')[0] in only}, OUT)
    for line in bad:
        print('  ' + line)
    print('GOLDEN ' + ('FAIL' if bad else 'PASS') + f'  ({len(OUT)} keys)')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
