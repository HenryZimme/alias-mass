"""Runs FALC, the least-squares Fourier period search, and gives its Monte Carlo alias rate A_R.

FALC is the period search of Harris et al. (1989), here with FALC_N_HARMONICS
harmonics (two by default). A_R is the fraction of noisy trials on synthetic
magnitudes whose FALC period is not correct: alias_rate_matrix scores many cadences
on one corpus, alias_rate_corpus one cadence. The arrays live on CuPy when a GPU
works and on NumPy otherwise (xp).
"""
from __future__ import annotations

import os
import numpy as np

try:
    import cuda_preload; cuda_preload.preload()
    import cupy as cp
    _  = cp.array([1.0])
    xp = cp
except Exception as _e:
    import warnings
    warnings.warn(f'falc: cupy unavailable ({type(_e).__name__}: {_e}); using numpy')
    cp = None
    xp = np

from console import item, bar
from config import N_FREQ_FINE, FALC_N_PEAKS, TOL_FRAC, LSQ_RCOND, FALC_DTYPE


def freq_grid(n=None):
    """linear trial-frequency grid (c/d) on [24/p_max_hr, 24/p_min_hr].

    Every alias-rate and posterior-proxy computation uses it; n defaults to
    N_FREQ_GRID. The upper edge, 24/p_min_hr, is the shortest period searched."""
    from config import cfg, N_FREQ_GRID
    return np.linspace(24.0 / cfg.p_max_hr, 24.0 / cfg.p_min_hr, int(n or N_FREQ_GRID))


def trial_phase_offsets(seed, n_trials):
    """per-trial rotation phases at jd = 0, (n_trials, 1); None when RANDOM_PHASE is off.

    Drawn from a stream separate from the noise, so the noise draw for a seed does
    not depend on RANDOM_PHASE."""
    from config import RANDOM_PHASE
    if not RANDOM_PHASE:
        return None
    # 0x9E3779B9 (golden-ratio hash constant) is a fixed tag that separates this stream
    ss = np.random.SeedSequence([abs(int(seed)), 0x9E3779B9])
    return np.random.default_rng(ss).uniform(0.0, 1.0, (int(n_trials), 1))


# Every FALC periodogram here fits the same p-column design at times t (days),
#     D_f = [1, cos 2*pi*f*t, sin 2*pi*f*t, ..., cos 2*pi*H*f*t, sin 2*pi*H*f*t],
# H = FALC_N_HARMONICS and p = 2H + 1 (falc_n_params).
# At frequencies where columns alias (tight clusters, some regular spacings)
# D^T D is nearly singular. range_operator drops design directions below
# LSQ_RCOND (relative) and keeps an orthonormal basis of the rest, so RSS stays
# unbiased; only the differentiable loss in alias_mass uses LSQ_RCOND as a ridge.
def falc_n_params(n_harmonics=None):
    """parameters p = 2 H + 1 of the FALC recovery model, H = n_harmonics or FALC_N_HARMONICS."""
    from config import FALC_N_HARMONICS
    return 2 * int(FALC_N_HARMONICS if n_harmonics is None else n_harmonics) + 1


# Range-form RSS for row r of the magnitudes:
#     RSS(f, r) = ||y_r||^2 - ||U_f^T y_r||^2 ,   U_f orthonormal, p columns
# U_f comes from classical Gram-Schmidt applied twice (CGS2) to the design
# columns: elementwise kernels only, batched over cadences and frequencies, and
# orthonormal to rounding for the columns it keeps whatever cond(D) is.
# The subtraction cancels (||Yc||^2 against a much smaller RSS, about 25x for
# this corpus), so range_rss is float64 only; in float32 argmins flip. FALC's
# argmax needs only the energy ||U_f^T y_r||^2, a sum of squares without
# cancellation, which falc_argmin can score in float32 (FALC_DTYPE).
def range_operator(jd, freqs, xp=np, rcond=None, n_harmonics=None):
    """orthonormal basis for the column space of the p-column FALC Fourier design.

    p = falc_n_params(n_harmonics); n_harmonics defaults to FALC_N_HARMONICS.
    jd (N,) days -> U (p, N, n_freq); jd (C, N) -> U (C, p, N, n_freq); freqs in
    c/d; rcond defaults to LSQ_RCOND.
    A column whose Gram-Schmidt residual is below rcond * sqrt(N) (the norm of
    the constant column, the largest in the design) is dropped (zeroed), so
    rank-deficient designs keep an orthonormal basis of what survives."""
    rcond = LSQ_RCOND if rcond is None else rcond
    p     = falc_n_params(n_harmonics)
    jd    = xp.asarray(jd, dtype=xp.float64)
    ft    = (2.0 * np.pi) * xp.asarray(np.asarray(freqs, float))[:, None] * jd[..., None, :]
    cols  = [xp.ones_like(ft)]
    for h in range(1, (p - 1) // 2 + 1):
        # 1.0 * ft is exact, so h = 1 needs no special case
        cols += [xp.cos(float(h) * ft), xp.sin(float(h) * ft)]
    D = xp.stack(cols, axis=-2)                                           # (..., F, p, N)
    Q = xp.zeros_like(D)
    for j in range(p):
        d = D[..., j, :]
        v = d
        for _ in range(2 if j else 0):
            Qj = Q[..., :j, :]
            v  = v - xp.einsum('...kn,...k->...n', Qj, xp.einsum('...kn,...n->...k', Qj, v))
        r            = xp.sqrt((v * v).sum(-1))
        keep         = r > rcond * np.sqrt(d.shape[-1])
        Q[..., j, :] = xp.where(keep[..., None], v / xp.where(keep, r, 1.0)[..., None], 0.0)
    return xp.ascontiguousarray(xp.moveaxis(Q, -3, -1))


def device_mem_budget(env, default):
    """memory block size in bytes for chunked GPU work.

    $env if set, else a quarter of the GPU's memory but never below default;
    default without a GPU. Callers size their chunks so their peak use
    stays a small multiple of one block."""
    if os.environ.get(env):
        return int(os.environ[env])
    try:
        import cuda_preload; cuda_preload.preload()
        import cupy
        if getattr(cupy, 'SHIM', False):       # the tests' numpy stand-in for cupy (tests/cpu_shim)
            return default
        return max(default, int(cupy.cuda.Device().mem_info[1]) // 4)
    except Exception:
        return default


# bytes per range_rss output block, at least 1 GiB
RANGE_MEM_BUDGET = device_mem_budget('CADENCE_RANGE_MEM_BUDGET', 1 << 30)


def range_rss(U, Y, xp=np, row_chunk=0, out_dtype=None):
    """RSS (mag^2) for every row of Y against a range basis U, computed in float64.

    U (p, N, F) with Y (R, N) -> (R, F); U (C, p, N, F) with Y (C, R, N) ->
    (C, R, F). Rows are centred internally (the constant column is in the span).
    row_chunk defaults to whatever keeps one output block under
    RANGE_MEM_BUDGET (device_mem_budget). out_dtype sets the output dtype
    (default float64)."""
    n_freq = U.shape[-1]
    if U.dtype != np.float64:
        raise TypeError('range_rss requires a float64 basis: the ||y||^2 - '
                        '||U^T y||^2 subtraction cancels ~25x and float32 '
                        'flips argmins. build U from float64 times')
    Yc   = (Y - Y.mean(axis=-1, keepdims=True)).astype(np.float64)
    lead = int(np.prod(Yc.shape[:-2])) if Yc.ndim > 2 else 1
    rc   = row_chunk or max(1, RANGE_MEM_BUDGET // (n_freq * 8 * lead))
    R    = xp.empty(Yc.shape[:-1] + (n_freq,), dtype=out_dtype or np.float64)
    nr   = Yc.shape[-2]
    for lo in range(0, nr, rc):
        hi  = min(lo + rc, nr)
        yb  = Yc[..., lo:hi, :]
        acc = xp.zeros(yb.shape[:-1] + (n_freq,))
        for k in range(U.shape[-3]):
            z = yb @ U[..., k, :, :]
            acc += z * z
        R[..., lo:hi, :] = (yb * yb).sum(axis=-1)[..., None] - acc
        del acc
    return R


def correct_window(periods_hr, freqs):
    """(n_ast, n_freq) bool mask of the frequencies FALC scores as a correct recovery.

    Correct means |24/f - P| / P < TOL_FRAC, with periods_hr in h and freqs in c/d."""
    from config import TOL_FRAC
    p = np.asarray(periods_hr, float)[:, None]
    return np.abs(24.0 / np.asarray(freqs, float)[None, :] - p) / p < TOL_FRAC


# Batched FALC. For row r (one asteroid and trial) RSS(f, r) = ||y_r||^2 - ||U_f^T y_r||^2,
# U_f an orthonormal basis for the column space of the p-column design D_f
# (range_operator). U_f depends only on the cadence, so every
# asteroid and trial is a GEMM against it, and a chunk of cadences is one batched
# GEMM. Minimising RSS over f is maximising the projected energy ||U_f^T y_r||^2,
# scored in the precision FALC_DTYPE.
# Bytes per FALC chunk: 256 MiB on the CPU; on a GPU device_mem_budget, at least 1 GiB.
FALC_MEM_BUDGET = (int(os.environ.get('CADENCE_FALC_MEM_BUDGET', str(256 << 20))) if xp is np
                   else device_mem_budget('CADENCE_FALC_MEM_BUDGET', 1 << 30))


# FIFO cache of the draws for the last 16 corpora (by default): a corpus scored
# on many cadences draws its noise and rotation phases once.
_DRAW_CACHE      = {}
_DRAW_CACHE_SIZE = int(os.environ.get('CADENCE_FALC_DRAW_CACHE', '16'))


def _falc_draws(models, periods_hr, n_trials, N, sigma, seeds):
    """noise, rotation-phase factors and truth-model arrays for a corpus, on the device, cached.

    rot (n_ast, n_trials, 2K) holds cos(2 pi k u) for k = 1..K, then sin(2 pi k u),
    for each trial's phase offset u (zero when RANDOM_PHASE is off). The draws
    depend on (seeds, n_trials, N, sigma) and the cache key also holds the periods
    and Fourier coefficients, but not the cadence. The oldest entry is evicted once
    _DRAW_CACHE_SIZE entries are held."""
    key = (tuple(int(x) for x in seeds), int(n_trials), int(N), float(sigma),
           tuple(float(x) for x in periods_hr),
           b''.join(np.asarray(m['coeffs'], float).tobytes() for m in models))
    d = _DRAW_CACHE.get(key)
    if d is None:
        A = len(models)
        K = int(models[0]['n_terms'])
        assert all(int(m['n_terms']) == K for m in models)
        off   = np.zeros((A, n_trials, 1))
        noise = np.empty((A, n_trials, N))
        for a, sd in enumerate(seeds):
            o = trial_phase_offsets(sd, n_trials)
            if o is not None:
                off[a] = o
            noise[a] = np.random.default_rng(sd).normal(0.0, sigma, (n_trials, N))
        ang = (2.0 * np.pi) * off * np.arange(1, K + 1)
        d = dict(K=K, noise=xp.asarray(noise),
                 rot=xp.asarray(np.concatenate([np.cos(ang), np.sin(ang)], axis=-1)),
                 per=xp.asarray(np.asarray(periods_hr, float)[:, None] / 24.0),
                 coef=xp.asarray(np.stack([np.asarray(m['coeffs'], float) for m in models])))
        if len(_DRAW_CACHE) >= _DRAW_CACHE_SIZE:
            _DRAW_CACHE.pop(next(iter(_DRAW_CACHE)))
        _DRAW_CACHE[key] = d
    return d


def _falc_magnitudes(models, periods_hr, jd, n_trials, sigma, seeds, trials=None):
    """noisy magnitudes minus the constant term c0, (C, n_ast * n_t, N) in mag, asteroid-major, on the device.

    jd is (C, N) days; sigma is the noise rms (mag). The draws depend on the
    seeds, not on the cadence. FALC fits a constant, so leaving out c0 does not
    change its result. trials = (lo, hi) keeps trials lo..hi-1 of the n_trials
    draws (n_t = hi - lo); default all of them.

    Asteroid a: one default_rng(seed_a).normal(0, sigma, (n_trials, N)) draw and
    trial_phase_offsets(seed_a) phases u; truth model as fourier.fourier_mags at
    phase phi + u, phi = (t mod P) / P. With a_k, b_k the cosine and sine
    coefficients, a_k cos k(theta + w) + b_k sin k(theta + w)
    = cos kw (a_k cos k theta + b_k sin k theta) + sin kw (b_k cos k theta - a_k sin k theta),
    so the trig functions are evaluated per (cadence, asteroid, exposure) and per
    (asteroid, trial), and the magnitudes are one batched GEMM against _falc_draws' rot."""
    C, N = jd.shape
    d    = _falc_draws(models, periods_hr, n_trials, N, sigma, seeds)
    K    = d['K']
    phi  = (xp.asarray(jd)[:, None, :] % d['per']) / d['per']                      # (C, A, N)
    ang  = (2.0 * np.pi) * xp.arange(1, K + 1, dtype=xp.float64)[:, None] * phi[:, :, None, :]
    cos, sin = xp.cos(ang), xp.sin(ang)                                              # (C, A, K, N)
    a, b = d['coef'][:, 1::2][:, :, None], d['coef'][:, 2::2][:, :, None]
    PQ   = xp.concatenate([a * cos + b * sin, b * cos - a * sin], axis=-2)          # (C, A, 2K, N)
    lo, hi = trials or (0, n_trials)
    Y    = xp.matmul(d['rot'][:, lo:hi], PQ)                                         # (C, A, n_t, N)
    Y   += d['noise'][:, lo:hi]
    return Y.reshape(C, -1, N)


def coarse_peaks(acc, k=None):
    """indices (..., k) of the k highest peak candidates of acc along the last axis.

    acc is the projected energy ||U_f^T y||^2 on the coarse grid; k defaults to
    FALC_N_PEAKS. A peak candidate is a point above its left neighbour and not
    below its right neighbour, with -inf beyond both ends: local maxima, plus
    shoulder points on a rising staircase. Candidates are ordered
    highest first, ties to the lower index; with fewer than k candidates the rest
    repeat the highest. Several peaks are refined because the highest coarse peak
    can sit on the wrong lobe when two lobes lie within one coarse step."""
    xp_ = cp if (cp is not None and isinstance(acc, cp.ndarray)) else np
    k    = int(k or FALC_N_PEAKS)
    ninf = xp_.full(acc.shape[:-1] + (1,), -xp_.inf)
    l    = xp_.concatenate([ninf, acc[..., :-1]], axis=-1)
    r    = xp_.concatenate([acc[..., 1:], ninf], axis=-1)
    s    = xp_.where((acc > l) & (acc >= r), acc, -xp_.inf)
    o    = xp_.argsort(-s, axis=-1, kind='stable')[..., :k]
    top  = xp_.take_along_axis(s, o, axis=-1)
    return xp_.where(xp_.isfinite(top), o, o[..., :1])


def falc_window_width(fc, ff):
    """fine-grid frequencies w in each refinement window of falc_argmin.

    fc and ff are the coarse and fine grids (c/d); a window spans two coarse
    steps, plus 2 for the edge points."""
    return int(np.ceil(2 * (fc[1] - fc[0]) / (ff[1] - ff[0]))) + 2


def falc_tie_tol(N, p=None):
    """near-tie margin of the float32 FALC energies, relative to ||y||^2, for N exposures and p columns.

    p defaults to falc_n_params(). With u = 2^-24 the float32 unit roundoff and
    U_f orthonormal, each projection z_k = u_k . y carries an error of at most
    (N + 2) u ||y|| (N products, plus rounding U and y to float32), so the energy
    sum_k z_k^2 is off by at most (2 sqrt(p) (N + 2) + p) u ||y||^2. Twice that
    bounds the error of the difference of two energies: candidates whose float32
    energies differ by more are ordered as in float64."""
    p = int(p or falc_n_params())
    u = float(np.finfo(np.float32).eps) / 2.0
    return 2.0 * (2.0 * np.sqrt(p) * (N + 2) + p) * u


def _rescore_near_ties(e, k, cand, y, UfT, tol):
    """winning candidate per row after float64 re-scoring of the rows whose float32 energies near-tie.

    e (C, r, M) float32 energies of the candidate fine-grid indices cand (C, r, M);
    k (C, r) their float32 argmax; y (C, r, N) centred float64 magnitudes; UfT
    (C, Ff, p, N) float64 fine operators. A row near-ties when a candidate with
    another index has an energy within tol ||y||^2 (falc_tie_tol) of the best; its
    winner is the float64 argmax over the candidates within that margin, first in
    candidate order on equal energies. Every other row keeps k."""
    eb   = xp.take_along_axis(e, k[..., None], axis=-1)
    jb   = xp.take_along_axis(cand, k[..., None], axis=-1)
    near = e >= eb - (tol * (y * y).sum(-1, keepdims=True)).astype(e.dtype)
    c, r = xp.nonzero((near & (cand != jb)).any(-1))
    if len(c):
        g    = cand[c, r]
        proj = xp.einsum('mwkn,mn->mwk', UfT[c[:, None], g], y[c, r])
        e64  = xp.where(near[c, r], xp.sum(proj * proj, axis=-1), -xp.inf)
        k[c, r] = xp.argmax(e64, axis=-1)
    return k


def falc_argmin(Y, jd, refine=True, device=False):
    """fine-grid index of the FALC period for every row of Y.

    The projected energy ||U_f^T y||^2 (maximising it minimises RSS) is computed
    on the coarse grid; the FALC_N_PEAKS highest peak candidates (coarse_peaks) each give
    a window of w fine-grid frequencies spanning one coarse step either side, and
    the candidate of highest energy wins. Ties go to the first candidate in peak
    order, then frequency order. This is the maximum within those windows, not a
    global maximum over the fine grid.

    FALC_DTYPE sets the precision of the energies. With 'float32' the centred
    magnitudes and the operators are rounded to float32 and the rows whose best
    candidates near-tie are re-scored in float64 (_rescore_near_ties), so the
    window winner is the float64 one; the coarse peak candidates come from the
    float32 energies. The energy has no cancellation, unlike the RSS of range_rss.

    Y (C, R, N) magnitudes, jd (C, N) days -> (fine_freqs, (C, R) int64 numpy;
    on the array backend with device=True).

    refine=False skips the refinement: the result is (coarse_freqs, index of the
    float64 range_rss argmin on the coarse grid), the grid the alias-mass proxy
    uses. Only the proxy benchmark's Monte Carlo arm uses it."""
    if not refine:
        fc  = freq_grid()
        jd  = xp.asarray(jd, dtype=xp.float64)
        idx = xp.argmin(range_rss(range_operator(jd, fc, xp), xp.asarray(Y, dtype=xp.float64), xp), axis=-1)
        return fc, (idx if device else _host(idx)).astype(np.int64)
    fc, ff   = freq_grid(), freq_grid(N_FREQ_FINE)
    dfc, dff = fc[1] - fc[0], ff[1] - ff[0]
    jd       = xp.asarray(jd, dtype=xp.float64)
    Uc       = range_operator(jd, fc, xp)                                        # (C, p, N, Fc)
    UfT      = xp.ascontiguousarray(xp.moveaxis(range_operator(jd, ff, xp), -1, 1))  # (C, Ff, p, N)
    Y        = xp.asarray(Y, dtype=xp.float64)
    Y        = Y - Y.mean(axis=-1, keepdims=True)
    C, R, N  = Y.shape
    P        = Uc.shape[1]
    single   = FALC_DTYPE == 'float32'
    wd       = np.float32 if single else np.float64
    Ucw, UfTw, Yw = (a.astype(wd, copy=False) for a in (Uc, UfT, Y))
    tol      = falc_tie_tol(N, P)
    w        = falc_window_width(fc, ff)
    kp       = FALC_N_PEAKS
    offs     = xp.arange(w)
    ci       = xp.arange(C)[:, None, None]
    # values per row: about 3 coarse-grid arrays (energy and coarse_peaks
    # temporaries) or twice the gathered fine operators (gather and einsum),
    # whichever is larger
    rc       = max(1, FALC_MEM_BUDGET // (C * np.dtype(wd).itemsize * max(3 * len(fc), 2 * kp * w * P * N)))
    best     = xp.empty((C, R), dtype=xp.int64)
    for lo in range(0, R, rc):
        hi  = min(lo + rc, R)
        yb  = Yw[:, lo:hi]
        acc = xp.zeros((C, hi - lo, len(fc)), dtype=wd)
        for k in range(P):
            z = yb @ Ucw[:, k]
            acc += z * z
        ic = coarse_peaks(acc, kp)                                           # (C, r, kp)
        del acc
        # window starts one coarse step below the peak; 1e-9 stops an exact grid hit rounding up
        j0   = xp.ceil((fc[0] + (ic - 1) * dfc - ff[0]) / dff - 1e-9).astype(xp.int64)
        cand = xp.clip(j0[..., None] + offs, 0, len(ff) - 1).reshape(C, hi - lo, kp * w)
        proj = xp.einsum('crwkn,crn->crwk', UfTw[ci, cand], yb)
        e    = xp.sum(proj * proj, axis=-1)
        k    = xp.argmax(e, axis=-1)
        if single:
            k = _rescore_near_ties(e, k, cand, Y[:, lo:hi], UfT, tol)
        best[:, lo:hi] = xp.take_along_axis(cand, k[..., None], axis=-1)[..., 0]
    return ff, (best if device else _host(best))


def _host(a):
    """a as a NumPy array."""
    return a.get() if hasattr(a, 'get') else a


# Fused FALC kernel, float64. falc_argmin writes every coarse projection (C, R, p x Fc) and
# every gathered fine operator (C, R, FALC_N_PEAKS * w, p, N) to device memory and
# reads them back, tens of kB per row, so it runs at memory bandwidth. The kernel
# runs one thread per row: y stays in registers, the operators (shared by every
# row of a cadence) are read through cache, and one index is written. Same peak
# selection, arithmetic and tie rule (first in peak order, then frequency order);
# only the summation order inside each projection differs from the GEMM.
FALC_FUSED_SRC = r"""
#define NN %(N)d
#define KP %(K)d
#define NP %(P)d
__device__ __forceinline__ void falc_row(long long i, const double* Y, const double* Uc,
        const double* UfT, long long* best, int R, int Fc, int Ff, int W,
        double fc0, double dfc, double ff0, double dff)
{
    int c = (int)(i / R);
    double y[NN];
    for (int n = 0; n < NN; ++n) y[n] = Y[i * NN + n];
    const double* U = Uc + (long long)c * NP * NN * Fc;
    // coarse_peaks: KP highest local maxima (first of a plateau rising from the left,
    // not falling to the right), highest first, ties to the lower index
    int    pk[KP];
    double pv[KP];
    int    np_ = 0;
    double prev = -1.0 / 0.0, cur = 0.0, nxt = 0.0;
    for (int f = 0; f <= Fc; ++f) {
        double e = -1.0 / 0.0;
        if (f < Fc) {
            e = 0.0;
            for (int k = 0; k < NP; ++k) {
                double z = 0.0;
                for (int n = 0; n < NN; ++n) z += y[n] * U[(k * NN + n) * Fc + f];
                e += z * z;
            }
        }
        if (f == 0) { cur = e; continue; }
        nxt = e;
        if (cur > prev && cur >= nxt) {            // point f-1 is a local maximum
            int s = np_ < KP ? np_ : KP;
            while (s > 0 && cur > pv[s - 1]) {      // strict: equal keeps the lower index first
                if (s < KP) { pv[s] = pv[s - 1]; pk[s] = pk[s - 1]; }
                --s;
            }
            if (s < KP) { pv[s] = cur; pk[s] = f - 1; if (np_ < KP) ++np_; }
        }
        prev = cur; cur = nxt;
    }
    for (int q = np_; q < KP; ++q) pk[q] = pk[0];
    const double* V = UfT + (long long)c * Ff * NP * NN;
    long long jb = 0;
    double emax = -1.0;
    for (int q = 0; q < KP; ++q) {
    int ic = pk[q];
    // CRITICAL: no fma here; the window start must round exactly as the numpy path
    double t = __dsub_rn(__dadd_rn(fc0, __dmul_rn((double)(ic - 1), dfc)), ff0);
    long long j0 = (long long)ceil(__dsub_rn(__ddiv_rn(t, dff), 1e-9));
    for (int o = 0; o < W; ++o) {
        long long j = j0 + o;
        j = j < 0 ? 0 : (j > Ff - 1 ? Ff - 1 : j);
        double acc = 0.0;
        for (int k = 0; k < NP; ++k) {
            double z = 0.0;
            for (int n = 0; n < NN; ++n) z += V[(j * NP + k) * NN + n] * y[n];
            acc += z * z;
        }
        if (acc > emax) { emax = acc; jb = j; }
    }
    }
    best[i] = jb;
}

extern "C" __global__ void falc_best(const double* Y, const double* Uc, const double* UfT,
        long long* best, long long rows, int R, int Fc, int Ff, int W,
        double fc0, double dfc, double ff0, double dff)
{
    long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i < rows) falc_row(i, Y, Uc, UfT, best, R, Fc, Ff, W, fc0, dfc, ff0, dff);
}
"""

# Split FALC kernels, float32 energies (FALC_DTYPE 'float32'); the same results as
# falc_argmin in float32 up to the summation order. One thread per row in each:
#   falc_coarse   coarse energies and the KP peak candidates, written per row;
#   falc_refine   float32 energies of the KP * WW window candidates; a row whose best
#                 candidates near-tie (falc_tie_tol) is appended to a list;
#   falc_rescore  the listed rows, re-scored in float64 against the float64 operators.
# Operators are float32 with N padded to a multiple of 4 (one float4 load per 4
# exposures). Every row of a warp almost always belongs to one cadence, so its coarse
# operator loads are uniform; the fine loads follow each row's windows.
FALC_SPLIT_SRC = r"""
#define NN %(N)d
#define Q4 %(Q4)d
#define KP %(K)d
#define NP %(P)d
#define WW %(W)d

__device__ __forceinline__ float energy32(const float4* U, const float* y)
{
    float e = 0.0f;
#pragma unroll
    for (int k = 0; k < NP; ++k) {
        float z = 0.0f;
#pragma unroll
        for (int q = 0; q < Q4; ++q) {
            float4 u = __ldg(U + k * Q4 + q);
            z += u.x * y[4 * q] + u.y * y[4 * q + 1] + u.z * y[4 * q + 2] + u.w * y[4 * q + 3];
        }
        e += z * z;
    }
    return e;
}

__device__ __forceinline__ void coarse_row(long long i, const double* Y, const float4* Uc,
        int* peaks, int R, int Fc)
{
    int c = (int)(i / R);
    float y[4 * Q4];
    for (int n = 0; n < 4 * Q4; ++n) y[n] = n < NN ? (float)Y[i * NN + n] : 0.0f;
    const float4* U = Uc + (long long)c * Fc * NP * Q4;
    // coarse_peaks: KP highest local maxima, highest first, ties to the lower index
    int   pk[KP];
    float pv[KP];
    int   np_ = 0;
    float prev = -1.0f / 0.0f, cur = 0.0f, nxt = 0.0f;
    for (int f = 0; f <= Fc; ++f) {
        float e = f < Fc ? energy32(U + (long long)f * NP * Q4, y) : -1.0f / 0.0f;
        if (f == 0) { cur = e; continue; }
        nxt = e;
        if (cur > prev && cur >= nxt) {
            int s = np_ < KP ? np_ : KP;
            while (s > 0 && cur > pv[s - 1]) {
                if (s < KP) { pv[s] = pv[s - 1]; pk[s] = pk[s - 1]; }
                --s;
            }
            if (s < KP) { pv[s] = cur; pk[s] = f - 1; if (np_ < KP) ++np_; }
        }
        prev = cur; cur = nxt;
    }
    for (int q = np_; q < KP; ++q) pk[q] = pk[0];
    for (int q = 0; q < KP; ++q) peaks[i * KP + q] = pk[q];
}

__device__ __forceinline__ void refine_row(long long i, bool rescore, const double* Y,
        const int* peaks, const float4* Uf, const double* UfT, long long* best, int* ties,
        int* n_ties, int R, int Ff, double fc0, double dfc, double ff0, double dff, double tol)
{
    int c = (int)(i / R);
    double yd[NN];
    float  y[4 * Q4];
    double yy = 0.0;
    for (int n = 0; n < 4 * Q4; ++n) {
        if (n < NN) { yd[n] = Y[i * NN + n]; yy += yd[n] * yd[n]; y[n] = (float)yd[n]; }
        else y[n] = 0.0f;
    }
    const float4* U = Uf + (long long)c * Ff * NP * Q4;
    float e[KP * WW];
    int   js[KP * WW];
    int   tb = 0;
    for (int q = 0; q < KP; ++q) {
        // no fma: the window start must round exactly as the numpy path
        double t = __dsub_rn(__dadd_rn(fc0, __dmul_rn((double)(peaks[i * KP + q] - 1), dfc)), ff0);
        long long j0 = (long long)ceil(__dsub_rn(__ddiv_rn(t, dff), 1e-9));
        for (int o = 0; o < WW; ++o) {
            long long j = j0 + o;
            j = j < 0 ? 0 : (j > Ff - 1 ? Ff - 1 : j);
            int s = q * WW + o;
            js[s] = (int)j;
            e[s]  = energy32(U + j * NP * Q4, y);
            if (e[s] > e[tb]) tb = s;
        }
    }
    float thr = e[tb] - (float)(tol * yy);
    bool  tie = false;
    for (int s = 0; s < KP * WW; ++s) tie |= e[s] >= thr && js[s] != js[tb];
    long long jb = js[tb];
    if (tie && !rescore) ties[atomicAdd(n_ties, 1)] = (int)i;
    if (tie && rescore) {
        const double* V = UfT + (long long)c * Ff * NP * NN;
        double bmax = -1.0;
        for (int s = 0; s < KP * WW; ++s) {
            if (!(e[s] >= thr)) continue;
            double acc = 0.0;
            for (int k = 0; k < NP; ++k) {
                double z = 0.0;
                for (int n = 0; n < NN; ++n) z += V[((long long)js[s] * NP + k) * NN + n] * yd[n];
                acc += z * z;
            }
            if (acc > bmax) { bmax = acc; jb = js[s]; }
        }
    }
    best[i] = jb;
}

extern "C" __global__ void falc_coarse(const double* Y, const float4* Uc, int* peaks,
        long long rows, int R, int Fc)
{
    long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i < rows) coarse_row(i, Y, Uc, peaks, R, Fc);
}

extern "C" __global__ void falc_refine(const double* Y, const int* peaks, const float4* Uf,
        const double* UfT, long long* best, int* ties, int* n_ties, long long rows, int R, int Ff,
        double fc0, double dfc, double ff0, double dff, double tol)
{
    long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i < rows) refine_row(i, false, Y, peaks, Uf, UfT, best, ties, n_ties, R, Ff,
                             fc0, dfc, ff0, dff, tol);
}

extern "C" __global__ void falc_rescore(const double* Y, const int* peaks, const float4* Uf,
        const double* UfT, long long* best, int* ties, int* n_ties, long long n, int R, int Ff,
        double fc0, double dfc, double ff0, double dff, double tol)
{
    long long k = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (k < n) refine_row(ties[k], true, Y, peaks, Uf, UfT, best, ties, n_ties, R, Ff,
                          fc0, dfc, ff0, dff, tol);
}
"""
FALC_FUSED_MAX_N = 64                    # bound on N: each thread holds y[N] in registers
FALC_BLOCK       = 128                   # threads per block of every FALC kernel
_FUSED_KERNELS   = {}
_FUSED_OK        = {}                    # FALC_DTYPE -> whether the kernels agreed with falc_argmin


def fused_kernel_source(N, P=None):
    """CUDA source of the float64 fused kernel for N observations and P design columns.

    P defaults to falc_n_params(); the peak count is FALC_N_PEAKS."""
    return FALC_FUSED_SRC % {'N': int(N), 'K': FALC_N_PEAKS, 'P': int(P or falc_n_params())}


def split_kernel_source(N, W, P=None):
    """CUDA source of the float32 split kernels for N observations, window width W and P design columns.

    P defaults to falc_n_params(); the peak count is FALC_N_PEAKS."""
    return FALC_SPLIT_SRC % {'N': int(N), 'Q4': -(-int(N) // 4), 'K': FALC_N_PEAKS,
                             'P': int(P or falc_n_params()), 'W': int(W)}


def _fused_kernel(N, P=None):
    """compiled fused kernel for N observations and P design columns, cached by (N, FALC_N_PEAKS, P)."""
    P   = int(P or falc_n_params())
    key = (N, FALC_N_PEAKS, P)
    if key not in _FUSED_KERNELS:
        _FUSED_KERNELS[key] = cp.RawKernel(fused_kernel_source(N, P), 'falc_best')
    return _FUSED_KERNELS[key]


def _split_kernels(N, W, P):
    """compiled (falc_coarse, falc_refine, falc_rescore), cached by (N, W, FALC_N_PEAKS, P)."""
    key = ('split', N, W, FALC_N_PEAKS, P)
    if key not in _FUSED_KERNELS:
        src = split_kernel_source(N, W, P)
        _FUSED_KERNELS[key] = tuple(cp.RawKernel(src, k) for k in ('falc_coarse', 'falc_refine', 'falc_rescore'))
    return _FUSED_KERNELS[key]


def _pad4(U, xp_):
    """float32 copy of U with its last axis zero-padded to a multiple of 4."""
    n   = U.shape[-1]
    out = xp_.zeros(U.shape[:-1] + (4 * -(-n // 4),), dtype=xp_.float32)
    out[..., :n] = U
    return out


def kernel_operators(jd, xp_=np):
    """FALC operators of the cadences jd (C, N) days in the layouts of the split kernels.

    Returns a dict: fc, ff (coarse and fine grids, c/d), w (falc_window_width),
    Uc4 (C, Fc, p, N4) and Uf4 (C, Ff, p, N4) float32, N4 = N rounded up to a
    multiple of 4 with zero padding, UfT (C, Ff, p, N) float64, and tol
    (falc_tie_tol)."""
    fc, ff = freq_grid(), freq_grid(N_FREQ_FINE)
    jd     = xp_.asarray(jd, dtype=xp_.float64)
    Uc     = xp_.moveaxis(range_operator(jd, fc, xp_), -1, 1)
    UfT    = xp_.ascontiguousarray(xp_.moveaxis(range_operator(jd, ff, xp_), -1, 1))
    return dict(fc=fc, ff=ff, w=falc_window_width(fc, ff), Uc4=_pad4(Uc, xp_), Uf4=_pad4(UfT, xp_),
                UfT=UfT, tol=falc_tie_tol(jd.shape[-1], UfT.shape[-2]))


def _grid(n):
    return ((int(n) + FALC_BLOCK - 1) // FALC_BLOCK,), (FALC_BLOCK,)


def falc_coarse_fused(Y, ops):
    """peak candidates (C * R, FALC_N_PEAKS) int32 of the centred rows Y (C, R, N) float64, by falc_coarse."""
    C, R, N = Y.shape
    rows    = C * R
    peaks   = cp.empty((rows, FALC_N_PEAKS), dtype=cp.int32)
    _split_kernels(N, ops['w'], ops['UfT'].shape[-2])[0](
        *_grid(rows), (Y, ops['Uc4'], peaks, np.int64(rows), np.int32(R), np.int32(len(ops['fc']))))
    return peaks


def falc_refine_fused(Y, peaks, ops):
    """(fine-grid indices (C, R) int64 on the device, number of rows re-scored in float64) from the
    peak candidates, by falc_refine and falc_rescore."""
    C, R, N  = Y.shape
    rows     = C * R
    if rows >= np.iinfo(np.int32).max:
        raise ValueError(f'{rows} rows in one launch; the near-tie list holds int32 row indices, '
                         'lower CADENCE_FALC_MEM_BUDGET')
    fc, ff   = ops['fc'], ops['ff']
    _, refine, rescore = _split_kernels(N, ops['w'], ops['UfT'].shape[-2])
    best     = cp.empty((C, R), dtype=cp.int64)
    ties     = cp.empty(rows, dtype=cp.int32)
    n_ties   = cp.zeros(1, dtype=cp.int32)
    tail     = (np.int32(R), np.int32(len(ff)), np.float64(fc[0]), np.float64(fc[1] - fc[0]),
                np.float64(ff[0]), np.float64(ff[1] - ff[0]), np.float64(ops['tol']))
    head     = (Y, peaks, ops['Uf4'], ops['UfT'], best, ties, n_ties)
    refine(*_grid(rows), head + (np.int64(rows),) + tail)
    n = int(_host(n_ties)[0])
    if n:
        rescore(*_grid(n), head + (np.int64(n),) + tail)
    return best, n


def falc_argmin_fused(Y, jd, device=False):
    """falc_argmin computed by the CUDA kernels; same signature and output.

    FALC_DTYPE 'float32' runs the split kernels (FALC_SPLIT_SRC), 'float64' the
    fused kernel (FALC_FUSED_SRC)."""
    Y       = cp.asarray(Y, dtype=cp.float64)
    Y       = cp.ascontiguousarray(Y - Y.mean(axis=-1, keepdims=True))
    C, R, N = Y.shape
    if FALC_DTYPE == 'float32':
        ops  = kernel_operators(jd, cp)
        best = falc_refine_fused(Y, falc_coarse_fused(Y, ops), ops)[0]
        return ops['ff'], (best if device else _host(best))
    fc, ff   = freq_grid(), freq_grid(N_FREQ_FINE)
    jd       = cp.asarray(jd, dtype=cp.float64)
    Uc       = range_operator(jd, fc, cp)
    UfT      = cp.ascontiguousarray(cp.moveaxis(range_operator(jd, ff, cp), -1, 1))
    best     = cp.empty((C, R), dtype=cp.int64)
    rows     = C * R
    _fused_kernel(N, Uc.shape[1])(*_grid(rows),
                     (Y, Uc, UfT, best, np.int64(rows), np.int32(R), np.int32(len(fc)),
                      np.int32(len(ff)), np.int32(falc_window_width(fc, ff)), np.float64(fc[0]),
                      np.float64(fc[1] - fc[0]), np.float64(ff[0]), np.float64(ff[1] - ff[0])))
    return ff, (best if device else _host(best))


def _fused_ok(Y, jd):
    """whether to use the kernels; the first call per process and FALC_DTYPE checks them against falc_argmin.

    The check compares up to 4096 rows of the first cadence and requires 99.9%
    of the indices to agree: the summation order differs, so a near-tie can
    flip."""
    if FALC_DTYPE not in _FUSED_OK:
        r = min(Y.shape[1], 4096)
        try:
            a     = falc_argmin(Y[:1, :r], jd[:1])[1]
            b     = falc_argmin_fused(Y[:1, :r], jd[:1])[1]
            agree = float(np.mean(a == b))
        except Exception as e:
            agree = 0.0
            item(f'warning: fused FALC kernel failed ({type(e).__name__}: {e}); '
                 'using the GEMM path', progress=True)
        _FUSED_OK[FALC_DTYPE] = agree >= 0.999
        item(f'fused FALC self-check ({FALC_DTYPE}): {agree:.5f} of {r} argmins agree; using the '
             f'{"fused" if _FUSED_OK[FALC_DTYPE] else "GEMM"} path', progress=True)
    return _FUSED_OK[FALC_DTYPE]


def failure_classes(p_rec, p_true):
    """exclusive boolean masks (correct, one_day, half_period) of recovered periods.

    p_rec and p_true (h) broadcast against each other; f = 24 / p (c/d). This is
    the one failure classifier of the analysis:
        correct      |p_rec - p_true| / p_true < TOL_FRAC
        one_day      not correct; ||f_rec - f_true| - 1| < TOL_FRAC * f_true
        half_period  neither; |p_rec - p_true / 2| / p_true < TOL_FRAC
    Rows in none of the three are 'other'."""
    f_true, f_rec = 24.0 / p_true, 24.0 / p_rec
    correct = np.abs(p_rec - p_true) / p_true < TOL_FRAC
    oneday  = ~correct & (np.abs(np.abs(f_rec - f_true) - 1.0) < TOL_FRAC * f_true)
    half    = ~correct & ~oneday & (np.abs(p_rec - p_true / 2.0) / p_true < TOL_FRAC)
    return correct, oneday, half


# alias_rate_matrix output keys of the failure classes, in the order of failure_class_codes
CLASS_KEYS = ('correct', '1day', 'halfperiod', 'other')


def failure_class_codes(periods_hr, freqs):
    """(n_ast, n_freq) int8 failure class of recovering each frequency (c/d), as an index into CLASS_KEYS.

    The classes are those of failure_classes with p_rec = 24 / freqs, so a
    recovered index is classified by a lookup."""
    p = np.asarray(periods_hr, float)[:, None]
    correct, oneday, half = failure_classes(24.0 / np.asarray(freqs, float)[None, :], p)
    return np.select([correct, oneday, half], [0, 1, 2], len(CLASS_KEYS) - 1).astype(np.int8)


def class_counts(best, codes):
    """trial counts per failure class, (C, n_ast, 4) int64 numpy, in CLASS_KEYS order.

    best (C, n_ast, n_trials) recovered frequency indices and codes
    (failure_class_codes) on the array backend; only the counts leave the device."""
    cls = codes[xp.arange(codes.shape[0])[:, None], best]
    return _host(xp.stack([(cls == q).sum(axis=-1) for q in range(len(CLASS_KEYS))], axis=-1)).astype(np.int64)


def alias_rate_matrix(models, periods_hr, obs_all, n_trials, sigma, seeds, cad_chunk=None,
                      fused=True, progress=None, keep_best=False, refine=True, trial_range=None):
    """FALC results for many cadences on one corpus, with the same draws for every cadence.

    models: truth-model dicts (coeffs, n_terms); periods_hr (n_ast,) h; obs_all
    (n_cad, N) h; sigma: noise rms (mag); seeds: one per asteroid. Cadences are
    scored cad_chunk at a time (default: what fits FALC_MEM_BUDGET).
    Returns {alias_rate, correct, 1day, halfperiod, other}, each (n_cad, n_ast):
    A_R and the trial counts per failure class (failure_classes).
    fused=True uses falc_argmin_fused when CuPy with RawKernel is present,
    N <= FALC_FUSED_MAX_N, CADENCE_FALC_FUSED is not '0' and the one-time
    agreement check (_fused_ok) passed; otherwise falc_argmin. progress, if
    given, is the label of a progress bar over cadences. keep_best adds 'best',
    the recovered fine-grid index per trial, (n_cad, n_ast, n_trials) int16.
    refine=False recovers each period on the coarse grid only (falc_argmin with
    refine=False, never the fused kernel; 'best' then holds coarse-grid indices);
    the default is the production coarse-to-fine FALC.
    trial_range = (lo, hi) scores only trials lo..hi-1 of the n_trials draws: the
    counts, A_R and 'best' are over those hi - lo trials. Each asteroid's draws are
    one sequential stream, so trials 0..b-1 of any n_trials >= b are the draws of a
    b-trial call; successive ranges extend a run without repeating it."""
    obs_all  = np.atleast_2d(np.asarray(obs_all, dtype=float))
    n_cad, N = obs_all.shape
    A        = len(models)
    lo, hi   = trial_range or (0, int(n_trials))
    if not 0 <= lo < hi <= int(n_trials):
        raise ValueError(f'trial_range ({lo}, {hi}) outside 0..{int(n_trials)}; use 0 <= lo < hi <= n_trials')
    T        = hi - lo
    rows     = A * T
    # float64 values per row and cadence: the magnitudes, two temporaries of their
    # size (magnitude sum, centring) and the float32 copy
    C        = int(cad_chunk or max(1, min(n_cad, FALC_MEM_BUDGET // (8 * rows * 4 * N))))
    codes    = xp.asarray(failure_class_codes(periods_hr, freq_grid(N_FREQ_FINE) if refine else freq_grid()))
    out = {k: np.empty((n_cad, A), dtype=float if k == 'alias_rate' else np.int64)
           for k in ('alias_rate',) + CLASS_KEYS}
    if keep_best:
        if N_FREQ_FINE > np.iinfo(np.int16).max:
            raise ValueError(f'keep_best stores int16 indices; N_FREQ_FINE = {N_FREQ_FINE} is too large')
        out['best'] = np.empty((n_cad, A, T), dtype=np.int16)
    pb  = bar(total=n_cad, desc=progress or '', unit='cad', disable=not progress)
    for c0 in range(0, n_cad, C):
        jd = obs_all[c0:c0 + C] / 24.0
        Y  = _falc_magnitudes(models, periods_hr, jd, int(n_trials), sigma, seeds, (lo, hi))
        use_fused = (refine and fused and hasattr(cp, 'RawKernel') and N <= FALC_FUSED_MAX_N
                     and os.environ.get('CADENCE_FALC_FUSED', '1') != '0' and _fused_ok(Y, jd))
        _, best = (falc_argmin_fused(Y, jd, device=True) if use_fused
                   else falc_argmin(Y, jd, refine, device=True))
        best = best.reshape(len(jd), A, T)
        sl   = slice(c0, c0 + len(jd))
        for k, v in zip(CLASS_KEYS, np.moveaxis(class_counts(best, codes), -1, 0)):
            out[k][sl] = v
        out['alias_rate'][sl] = (T - out['correct'][sl]) / T
        if keep_best:
            out['best'][sl] = _host(best)
        pb.update(len(jd))
    pb.close()
    return out


def falc_clear_draw_cache():
    """drop cached noise draws and free the device memory pool."""
    _DRAW_CACHE.clear()
    if xp is not np:
        cp.get_default_memory_pool().free_all_blocks()


def alias_rate_corpus(models, periods_hr, obs_times_hr, n_trials, sigma, seeds):
    """per-asteroid FALC results for one cadence, in input order.

    Each entry is a dict of alias_rate and the trial counts per failure class
    (correct, 1day, halfperiod, other)."""
    if not models:
        return []
    m = alias_rate_matrix(models, periods_hr, np.asarray(obs_times_hr, float)[None],
                          n_trials, sigma, seeds)
    return [{'alias_rate': float(m['alias_rate'][0, a]), 'correct': int(m['correct'][0, a]),
             '1day': int(m['1day'][0, a]), 'halfperiod': int(m['halfperiod'][0, a]),
             'other': int(m['other'][0, a])} for a in range(len(models))]


def alias_rate_model(model, period_hr, obs_times_hr, n_trials, sigma, seed):
    """FALC result dict for one (asteroid, cadence), as alias_rate_corpus returns per asteroid.

    It runs alias_rate_corpus on a corpus of one, so the noise draw and the
    estimator are the shared ones."""
    return alias_rate_corpus([model], [period_hr], obs_times_hr,
                                     n_trials, sigma, [seed])[0]


def alias_rates_for_cadence(recs, obs_times_hr, n_trials, sigma, seed_fn):
    """per-record FALC results for one cadence: a list of (rec, result_dict).

    Records whose rec._model is None are skipped. seed_fn(i) gives the seed of
    recs[i]; i is the index in recs, model-less records included."""
    live = [(i, r) for i, r in enumerate(recs) if r._model is not None]
    if not live:
        return []
    seeds = [seed_fn(i) for i, _ in live]
    res = alias_rate_corpus([r._model for _, r in live],
                                 [r.period for _, r in live],
                                 obs_times_hr, n_trials, sigma, seeds)
    return [(r, d) for (_, r), d in zip(live, res)]


def mean_alias_rate(models_list, periods_hr, obs_times_hr,
                          n_trials, sigma, seed):
    """mean A_R over a corpus for one cadence, on the module backend (CuPy or NumPy).

    The per-asteroid seeds are drawn from seed. NaN for an empty corpus."""
    rng   = np.random.default_rng(seed)
    seeds = [int(x) for x in rng.integers(0, 2**31 - 1, size=len(models_list))]
    res = alias_rate_corpus(list(models_list), list(periods_hr),
                                 np.asarray(obs_times_hr, dtype=float),
                                 n_trials, sigma, seeds)
    return float(np.mean([d['alias_rate'] for d in res])) if res else float('nan')
