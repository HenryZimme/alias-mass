"""check the GPU-only code paths against the CPU paths on the short-bin corpus.

Run on a GPU runtime after cadence.ipynb (it reads data/02_* through corpus.bin_records):
    python tests/gpu_check.py
Checks
  1. FALC kernels against the GEMM path on the GPU, for FALC_DTYPE float32 (split
     kernels) and float64 (fused kernel): recovered fine-grid index agreement
     >= GPU_AGREE on every (cadence, asteroid, trial) row, failure-class counts within
     GPU_COUNT_TOL of the trial total;
  2. alias mass from posterior_proxies on CuPy against NumPy, max |difference| <= GPU_PROXY_TOL;
  3. the JAX alias-mass loss and gradient on the GPU against the CPU device, relative
     difference <= GPU_JAX_RTOL;
  4. the float32 GPU path of alias_rate_matrix against the float64 CPU path, with the
     acceptance thresholds of tests/falc_precision.py (failure-class flips and the
     largest change of the mean A_R per cadence).
Exit 0 when every check passes, 1 when one fails, 2 without a usable GPU.
CADENCE_GPU_CHECK_SELFTEST=1 with tests/cpu_shim on the path runs the script's own logic
on CPU, with the kernels compiled by g++.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'lib'))
sys.path.insert(1, str(ROOT / 'tests'))

GPU_AGREE     = 0.999   # the fused kernel sums each projection in another order than the GEMM
GPU_COUNT_TOL = 0.002   # of all trials, per failure class
GPU_PROXY_TOL = 1e-9
GPU_JAX_RTOL  = 1e-8
# float32 against float64: rows per N = PRECISION_N_CAD x PRECISION_TRIALS x corpus size,
# enough that one class flip in CLASS_FLIP_MAX of the rows is resolved
PRECISION_N_CAD  = 8
PRECISION_TRIALS = 100


def main():
    import cuda_preload
    cuda_preload.preload()
    try:
        import cupy as cp
        if os.environ.get('CADENCE_GPU_CHECK_SELFTEST') and getattr(cp, 'SHIM', False):
            print('gpu check: self-test with the NumPy stand-in; kernels built with g++, CPU paths compared with themselves')
            cp.RawKernel = cp.HostRawKernel
        elif getattr(cp, 'SHIM', False) or cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError('no CUDA device')
    except Exception as e:
        print(f'gpu check: no usable GPU ({type(e).__name__}: {e}); nothing checked')
        return 2
    jax = cuda_preload.load_jax()

    import numpy as np
    import alias_mass
    import falc
    from cadences import anchored_mingap_cadences
    from alias_mass import posterior_proxies
    from config import cfg, NOISE_SIGMA, T_BLOCK, MIN_GAP_HR, BASE_SEED
    from corpus import bin_records
    from falc_precision import compare, passes, CLASS_FLIP_MAX, DAR_MAX

    recs    = bin_records('short')
    models  = [r._model for r in recs]
    periods = [r.period for r in recs]
    rng     = np.random.default_rng(BASE_SEED)
    ok      = True

    def report(name, passed, detail):
        nonlocal ok
        ok &= passed
        print(f"  {name}: {'PASS' if passed else 'FAIL'} ({detail})")

    print(f'gpu check: {len(recs)} short-bin asteroids, FALC_N_PEAKS = {cfg.FALC_N_PEAKS}')
    for n in (8, 12):
        cads  = anchored_mingap_cadences(n, 4, T_BLOCK, MIN_GAP_HR, rng)
        seeds = [7 + i for i in range(len(recs))]
        total = 50 * len(recs)
        for dtype in ('float32', 'float64'):
            falc.FALC_DTYPE = dtype
            a = falc.alias_rate_matrix(models, periods, cads, 50, NOISE_SIGMA, seeds, fused=True, keep_best=True)
            b = falc.alias_rate_matrix(models, periods, cads, 50, NOISE_SIGMA, seeds, fused=False, keep_best=True)
            agree = float(np.mean(np.asarray(a['best']) == np.asarray(b['best'])))
            worst = max(float(np.max(np.abs(np.asarray(a[k]) - np.asarray(b[k])))) / 50
                        for k in falc.CLASS_KEYS)
            report(f'FALC kernels ({dtype}) against the GEMM path, N = {n}',
                   agree >= GPU_AGREE and worst <= GPU_COUNT_TOL and falc._FUSED_OK.get(dtype, False),
                   f'index agreement {agree:.5f} over {cads.shape[0] * total:,} rows, '
                   f'largest class-count difference {worst:.4f} of trials')

        pcads = anchored_mingap_cadences(n, PRECISION_N_CAD, T_BLOCK, MIN_GAP_HR, rng)
        falc.FALC_DTYPE = 'float32'
        gpu32 = falc.alias_rate_matrix(models, periods, pcads, PRECISION_TRIALS, NOISE_SIGMA, seeds, keep_best=True)
        falc.FALC_DTYPE, backend, falc.xp = 'float64', falc.xp, np
        falc.falc_clear_draw_cache()
        try:
            cpu64 = falc.alias_rate_matrix(models, periods, pcads, PRECISION_TRIALS, NOISE_SIGMA, seeds,
                                           fused=False, keep_best=True)
        finally:
            falc.xp = backend
            falc.falc_clear_draw_cache()
        idx, cls, dar = compare(gpu32, cpu64, periods)
        report(f'float32 GPU path against the float64 CPU path, N = {n}', passes(cls, dar),
               f'{pcads.shape[0] * PRECISION_TRIALS * len(recs):,} rows: index flips {idx:.2e}, '
               f'class flips {cls:.2e} (<= {CLASS_FLIP_MAX:g}), max |dA_R| per cadence {dar:.2e} (<= {DAR_MAX:g})')

        coeffs = np.stack([m['coeffs'] for m in models])
        T      = [2.0 * NOISE_SIGMA ** 2]
        am_gpu, _ = posterior_proxies(cads, coeffs, periods, T, xp=cp, entropy=False)
        am_cpu, _ = posterior_proxies(cads, coeffs, periods, T, xp=np, entropy=False)
        d = float(np.max(np.abs(am_gpu - am_cpu)))
        report(f'alias mass on CuPy, N = {n}', d <= GPU_PROXY_TOL, f'max |difference| {d:.2e}')

        f     = alias_mass.make_alias_mass_loss_fn(models, periods)
        times = cads[0]
        lg, gg = f(times)
        with jax.default_device(jax.devices('cpu')[0]):
            lc, gc = f(times)
        rel = max(abs(float(lg) - float(lc)) / max(abs(float(lc)), 1e-300),
                  float(np.max(np.abs(np.asarray(gg) - np.asarray(gc))) / max(np.max(np.abs(np.asarray(gc))), 1e-300)))
        report(f'JAX loss and gradient on the GPU, N = {n}', rel <= GPU_JAX_RTOL, f'relative difference {rel:.2e}')
    print('gpu check: ' + ('passed' if ok else 'FAILED'))
    return 0 if ok else 1


if __name__ == '__main__':
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    sys.exit(main())
