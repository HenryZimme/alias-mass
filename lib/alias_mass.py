"""Computes the alias mass of a cadence, the posterior probability outside the FALC-correct window.

FALC is the least-squares Fourier period search of Harris et al. (1989). The
posterior is p(f) proportional to exp(-RSS(f)/T) for noiseless truth-model
magnitudes, averaged over a rotation-phase quadrature of N_PHI phases.
posterior_proxies computes alias mass and entropy in float64 on NumPy or CuPy;
make_alias_mass_loss_fn is the differentiable JAX loss that CMA-ES (covariance
matrix adaptation evolution strategy) minimises, at the analytic temperature
T* = 2 sigma^2.
"""
from __future__ import annotations

import hashlib
import numpy as np

from console import bar
from config import NOISE_SIGMA, LSQ_RCOND
from falc import (freq_grid, range_operator, range_rss, correct_window, device_mem_budget,
                  falc_n_params)


def proxy_phase_shifts(coeffs):
    """per-asteroid shift u_a in [0, 1) of the rotation-phase quadrature, (n_ast,).

    A truth model's phase zero is wherever its Fourier fit put it, so unshifted
    quadrature phases m/M sit at a non-random place on each light curve. u_a is
    drawn from PROXY_PHASE_SEED and a SHA-256 hash of the float64 bytes of row a
    of coeffs (n_ast, 2K+1), so an asteroid gets the same shift in every corpus,
    subset, fold, ordering and call. All zero when PROXY_PHASE_SHIFT is off."""
    from config import PROXY_PHASE_SHIFT, PROXY_PHASE_SEED
    c = np.atleast_2d(np.asarray(coeffs, dtype=np.float64))
    if not PROXY_PHASE_SHIFT:
        return np.zeros(len(c))
    out = np.empty(len(c))
    for a, row in enumerate(c):
        # 16 of the 32 digest bytes, as four 32-bit SeedSequence words
        words  = np.frombuffer(hashlib.sha256(row.astype('<f8').tobytes()).digest()[:16], dtype='<u4')
        out[a] = np.random.default_rng(
            np.random.SeedSequence([int(PROXY_PHASE_SEED), *(int(w) for w in words)])).random()
    return out


def proxy_phase_offsets(n_phi=None, coeffs=None):
    """rotation-phase quadrature for the noiseless proxy, M = n_phi or N_PHI.

    Evenly spaced phases m/M, so the mean over them approximates the expectation
    over a uniform rotation-phase prior; M = 1 gives phase 0 only. Without coeffs
    the result is (M, 1); with coeffs (n_ast, 2K+1) truth coefficients it is
    (M, n_ast), column a being (m/M + u_a) mod 1 with u_a from proxy_phase_shifts."""
    from config import N_PHI
    m  = int(n_phi or N_PHI)
    ph = (np.arange(m, dtype=np.float64) / m)[:, None]
    return ph if coeffs is None else (ph + proxy_phase_shifts(coeffs)[None, :]) % 1.0


# bytes per posterior_proxies block, at least 1 GiB
PROXY_MEM_BUDGET = device_mem_budget('CADENCE_PROXY_MEM_BUDGET', 1 << 30)


def posterior_proxies(obs_all, coeffs, periods_hr, T_grid, xp=np, freqs=None, cad_chunk=None,
                      progress=None, n_phi=None, entropy=True, per_phase=False):
    """alias mass and entropy of the profile posterior for noiseless truth-model magnitudes.

    p(f) is proportional to exp(-RSS(f)/T), averaged over the rotation-phase
    quadrature:
        alias mass = 1 - sum_f p(f) W(f), W = correct_window (the boxcar FALC scores)
        entropy    = -sum_f p(f) log p(f)

    obs_all (n_cad, N) hours; coeffs (n_ast, 2K+1) mag; periods_hr (n_ast,) h;
    T_grid (n_T,) temperatures in mag^2; freqs (c/d) defaults to freq_grid();
    n_phi overrides N_PHI; entropy=False skips H (returned as None).
    Asteroid a's phases are proxy_phase_offsets(n_phi, coeffs)[:, a], so
    its quadrature is shifted by the same u_a whatever corpus it is part of.
    Cadences are processed cad_chunk at a time (default: what fits
    PROXY_MEM_BUDGET); progress, if given, is the label of a progress bar over
    cadences.
    Returns (AM, H), numpy float64 arrays of shape (n_T, n_cad, n_ast);
    per_phase=True keeps each phase's value, (n_T, n_cad, M, n_ast), M = n_phi or N_PHI,
    so the mean over every k-th phase is the result at M / k phases."""
    freqs    = freq_grid() if freqs is None else np.asarray(freqs, float)
    obs_all  = np.atleast_2d(np.asarray(obs_all, float))
    coeffs   = np.asarray(coeffs, float)
    K        = (coeffs.shape[1] - 1) // 2
    n_cad, N = obs_all.shape
    A, F     = len(periods_hr), len(freqs)
    T        = xp.asarray(np.asarray(T_grid, float))
    nT       = len(T_grid)
    c        = xp.asarray(coeffs)
    P        = xp.asarray(np.asarray(periods_hr, float))[None, None, :, None] / 24.0
    ph0      = xp.asarray(proxy_phase_offsets(n_phi, coeffs)[None, :, :, None])   # (1, M, A, 1)
    M        = int(ph0.shape[1])
    W        = xp.asarray(correct_window(periods_hr, freqs).astype(float))      # (A, F)
    block    = M * A * F * 8                      # bytes of one cadence's float64 (M, A, F) array
    # range_rss output, rss and temporaries come to about 4 blocks per cadence;
    # lp, p and the product p * W are 3 blocks per temperature and cadence
    C        = int(cad_chunk or max(1, min(n_cad, PROXY_MEM_BUDGET // (4 * block))))
    tc       = max(1, min(nT, PROXY_MEM_BUDGET // (3 * C * block)))
    shape = (nT, n_cad, M, A) if per_phase else (nT, n_cad, A)
    AM, H = np.empty(shape), np.empty(shape)
    avg   = (lambda v: v) if per_phase else (lambda v: v.mean(axis=2))
    pb = bar(total=n_cad, desc=progress or '', unit='cad', disable=not progress)
    for c0 in range(0, n_cad, C):
        c1  = min(c0 + C, n_cad)
        jd  = xp.asarray(obs_all[c0:c1] / 24.0)                            # (C, N)
        U   = range_operator(jd, freqs, xp)
        phi = ((jd[:, None, None, :] % P) / P + ph0) % 1.0                 # (C, M, A, N)
        mag = xp.broadcast_to(c[None, None, :, 0:1], phi.shape).copy()
        for k in range(1, K + 1):
            ang = (2 * np.pi * k) * phi
            mag += c[None, None, :, 2 * k - 1:2 * k] * xp.cos(ang) + c[None, None, :, 2 * k:2 * k + 1] * xp.sin(ang)
        rss = range_rss(U, mag.reshape(c1 - c0, -1, N), xp).reshape(c1 - c0, M, A, F)
        rss -= rss.min(axis=-1, keepdims=True)
        for t0 in range(0, nT, tc):
            lp = -rss[None] / T[t0:t0 + tc, None, None, None, None]          # (t, C, M, A, F)
            if entropy:
                lp -= xp.log(xp.sum(xp.exp(lp), axis=-1, keepdims=True))  # max is 0 after the shift
                p  = xp.exp(lp)
                h  = avg(-xp.sum(p * lp, axis=-1))
                H[t0:t0 + tc, c0:c1] = h.get() if hasattr(h, 'get') else h
            else:
                e  = xp.exp(lp)
                p  = e / e.sum(axis=-1, keepdims=True)
            am = avg(1.0 - xp.sum(p * W, axis=-1))
            AM[t0:t0 + tc, c0:c1] = am.get() if hasattr(am, 'get') else am
        pb.update(c1 - c0)
    pb.close()
    return AM, (H if entropy else None)


# largest exposure count the memory estimate of make_alias_mass_loss_fn allows for
LOSS_MAX_N_OBS = 16


def make_alias_mass_loss_fn(models_list, periods_hr, sigma=NOISE_SIGMA, n_freqs=None,
                            temperature=None):
    """alias-mass loss of a cadence: the posterior mass outside the FALC-correct window.

    The loss is the mean over asteroids and rotation phases of 1 - sum_f p(f) W(f),
    with p(f) proportional to exp(-RSS(f)/T) for the noiseless truth-model
    magnitudes and W the FALC-correct window (|24/f - P| / P < TOL_FRAC). RSS is
    that of the FALC fit (falc_n_params() design columns). Asteroid a's rotation
    phases are column a of proxy_phase_offsets(coeffs=...), the quadrature
    shifted by its u_a, as in posterior_proxies. sigma is
    the noise rms (mag); temperature T (mag^2) defaults to the analytic
    temperature T* = 2 sigma^2, where the profile posterior equals the Gaussian
    likelihood. n_freqs sets the trial grid size (default N_FREQ_GRID).

    Returns jax.value_and_grad of the loss with respect to obs_times_hr (h), with
    two attributes: .loss, the value alone, which CMA-ES calls; and
    .bytes_per_eval, the memory estimate make_batch_objective chunks by. .loss
    computes RSS as the energy outside the design span (complement form); the
    gradient uses ||y||^2 minus the energy inside it (range form), because JAX
    cannot differentiate a complete QR. tests/test_loss_forms.py checks .loss
    against the float64 alias mass of posterior_proxies.
    """
    import cuda_preload               # here, not at import: reporting imports this module without the GPU stack
    jax = cuda_preload.load_jax()      # float64 and full-precision matmuls
    jnp = jax.numpy
    coeffs_np = np.stack([np.asarray(m['coeffs'], dtype=np.float64) for m in models_list])
    coeffs_j  = jnp.array(coeffs_np, dtype=jnp.float64)
    periods_j = jnp.array(periods_hr, dtype=jnp.float64)
    K         = int((coeffs_j.shape[1] - 1) // 2)
    temp      = jnp.float64(temperature if temperature is not None else 2.0 * sigma ** 2)
    f_np      = freq_grid(n_freqs)
    freqs     = jnp.asarray(f_np, dtype=jnp.float64)
    window    = jnp.asarray(correct_window(periods_hr, f_np), dtype=jnp.float64)   # (A, F)
    phase0    = jnp.array(proxy_phase_offsets(coeffs=coeffs_np), dtype=jnp.float64)  # (M, A)
    n_ph      = int(phase0.shape[0])
    n_ast     = int(coeffs_j.shape[0])
    n_par     = falc_n_params()
    eye_p     = jnp.eye(n_par, dtype=jnp.float64)

    def _rows_and_design(obs_times_hr):
        obs_days = obs_times_hr.astype(jnp.float64) / 24.0
        P        = (periods_j / 24.0)[None, :, None]
        phi      = ((obs_days[None, None, :] % P) / P + phase0[:, :, None]) % 1.0      # (M, A, N)
        mag      = jnp.broadcast_to(coeffs_j[None, :, 0:1], phi.shape)
        for h in range(1, K + 1):
            ang = (2 * np.pi * h) * phi
            mag = mag + coeffs_j[None, :, 2 * h - 1:2 * h] * jnp.cos(ang) \
                      + coeffs_j[None, :, 2 * h:2 * h + 1] * jnp.sin(ang)
        Y  = mag.reshape(n_ph * n_ast, -1)                                        # (R, N)
        Y  = Y - Y.mean(axis=1, keepdims=True)                                    # the constant is in the span
        ft   = (2 * jnp.pi) * freqs[:, None] * obs_days[None, :]
        cols = [jnp.ones_like(ft)]
        for h in range(1, (n_par - 1) // 2 + 1):
            cols += [jnp.cos(float(h) * ft), jnp.sin(float(h) * ft)]
        D    = jnp.stack(cols, axis=2)                                             # (F, N, p)
        return Y, D

    def _alias_mass(rss):                                                         # rss (R, F)
        log_p  = -rss / temp
        p      = jnp.exp(log_p - jax.nn.logsumexp(log_p, axis=1, keepdims=True))
        inside = jnp.sum(p.reshape(n_ph, n_ast, -1) * window[None], axis=2)      # (M, A)
        return 1.0 - jnp.mean(inside)

    def _loss_complement(obs_times_hr):
        # RSS = ||V^T y||^2, V spanning what the fit cannot reach: a sum of squares with
        # nothing to cancel, so float32 projections suffice, and no (F, rows, N)
        # residual is built. V comes from one float64 QR per frequency, shared by
        # every row.
        Y, D = _rows_and_design(obs_times_hr)
        V    = jnp.linalg.qr(D, mode='complete')[0][:, :, n_par:].astype(jnp.float32)   # (F, N, N-p)
        z    = jnp.einsum('rn,fnk->rfk', Y.astype(jnp.float32), V)
        return _alias_mass(jnp.sum(z * z, axis=2).astype(jnp.float64))

    def _loss_range(obs_times_hr):
        # ||y||^2 - ||L^-1 D^T y||^2 in float64, where the cancellation is harmless.
        # The ridge (LSQ_RCOND times the mean diagonal of G) keeps the Cholesky
        # factorisation of clustered cadences finite; its small bias in RSS is
        # acceptable because this form only supplies the gradient.
        Y, D = _rows_and_design(obs_times_hr)
        G    = jnp.einsum('fni,fnj->fij', D, D)
        G    = G + (LSQ_RCOND / n_par) * jnp.trace(G, axis1=1, axis2=2)[:, None, None] * eye_p
        Z    = jax.scipy.linalg.solve_triangular(jnp.linalg.cholesky(G),
                                                 jnp.einsum('fni,rn->fir', D, Y), lower=True)
        return _alias_mass((Y * Y).sum(1)[:, None] - (Z * Z).sum(1).T)

    fn                = jax.value_and_grad(jax.jit(_loss_range))
    fn.loss           = jax.jit(_loss_complement)   # value only, for CMA-ES (no backward pass)
    # per frequency and row: float32 z of width N - p (N at most LOSS_MAX_N_OBS), and
    # four float64 RSS temporaries
    fn.bytes_per_eval = int(freqs.shape[0]) * n_ph * n_ast * (4 * max(LOSS_MAX_N_OBS - n_par, 1) + 8 * 4)
    return fn
