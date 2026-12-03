"""Generates cadences: structured archetypes, anchored min-gap random draws and the CMA-ES starts.

It also holds the min-gap projection that CMA-ES (covariance matrix adaptation
evolution strategy) applies to its candidates. Each make_* returns a sorted array
of n_obs observation offsets in hours on [0, t_block] (default config.T_BLOCK). At
import every make_* is wrapped so that its output passes through _enforce_min_gap
with the caller's t_block, so consecutive times are at least config.MIN_GAP_HR
apart. The per-function docstrings describe the shape before that projection; at
large n_obs it can thin out the dense parts.
"""
import numpy as np
from config import T_BLOCK, MIN_GAP_HR, CMA_N_RANDOM

# Not among the CMA-ES starts (get_archetype_inits); kept for reference.
# fibonacci, prime, clustered and geometric_rev are named baselines in
# calibration.named_cadences; exp_decay, harmonic_rev and random_fixed are not used.

def make_clustered(n_obs, t_block=T_BLOCK):
    """two tight clusters of exposures centred at t_block/4 and 3*t_block/4.

    The exposures are split evenly between the clusters (the second gets the odd
    one) and spaced MIN_GAP_HR apart within each, so the block samples two
    well-separated rotation phases.
    """
    gap = float(MIN_GAP_HR);  n1 = n_obs//2;  n2 = n_obs - n1
    c1 = np.linspace(t_block/4 - (n1-1)*gap/2, t_block/4 + (n1-1)*gap/2, n1)
    c2 = np.linspace(3*t_block/4 - (n2-1)*gap/2, 3*t_block/4 + (n2-1)*gap/2, n2)
    return np.sort(np.concatenate([c1, c2]))

def make_fibonacci(n_obs, t_block=T_BLOCK):
    """gaps proportional to the Fibonacci numbers 1, 1, 2, 3, 5, ...

    The gaps grow geometrically with ratio approaching the golden ratio (about
    1.618), so the cadence is dense early and sparse late.
    """
    fibs = [1, 1]
    while len(fibs) < n_obs - 1:
        fibs.append(fibs[-1] + fibs[-2])
    gaps = np.array(fibs[:n_obs-1], dtype=float) / sum(fibs[:n_obs-1]) * t_block
    return np.concatenate([[0.0], np.cumsum(gaps)])

def make_prime(n_obs, t_block=T_BLOCK):
    """gaps proportional to the consecutive primes 2, 3, 5, 7, ...

    No gap is an integer multiple of an earlier one. The gaps grow roughly
    linearly, so the cadence is mildly denser early than late.
    """
    primes, candidate = [], 2
    while len(primes) < n_obs - 1:
        if all(candidate % p != 0 for p in primes):
            primes.append(candidate)
        candidate += 1
    gaps = np.array(primes[:n_obs-1], dtype=float)
    gaps = gaps / gaps.sum() * t_block
    return np.concatenate([[0.0], np.cumsum(gaps)])

def make_geometric(n_obs, t_block=T_BLOCK, r=1.5):
    """gaps in geometric progression r^0, r^1, r^2, ...: dense early, sparse late.

    With r = 1.5 the last gap approaches 1 - 1/r, one third of the block.
    """
    gaps = np.array([r**i for i in range(n_obs - 1)], dtype=float)
    gaps = gaps / gaps.sum() * t_block
    return np.concatenate([[0.0], np.cumsum(gaps)])

def make_geometric_rev(n_obs, t_block=T_BLOCK, r=1.5):
    """time-reversed make_geometric: sparse early, dense late."""
    return t_block - make_geometric(n_obs, t_block, r)[::-1]

def make_log(n_obs, t_block=T_BLOCK):
    """t_i = t_block * ln(1 + (e - 1) i / (n_obs - 1)): gaps shrink through the
    night, so it is sparse at the start and dense at the end."""
    return np.log(np.linspace(1, np.e, n_obs)) * t_block

def make_exp_growth(n_obs, lam=1.0, t_block=T_BLOCK):
    """gaps growing as e^(lam * i), i = 0, 1, ...: dense early, sparse late.

    With lam = 1 this is make_geometric with r = e; the last gap approaches
    1 - e^-lam of the block (63% at lam = 1).
    """
    gaps = np.exp(lam * np.arange(n_obs - 1, dtype=float))
    gaps = gaps / gaps.sum() * t_block
    return np.concatenate([[0.0], np.cumsum(gaps)])

def make_exp_decay(n_obs, lam=1.0, t_block=T_BLOCK):
    """gaps shrinking as e^(-lam * i), i = 0, 1, ...: sparse early, dense late."""
    gaps = np.exp(-lam * np.arange(n_obs - 1, dtype=float))
    gaps = gaps / gaps.sum() * t_block
    return np.concatenate([[0.0], np.cumsum(gaps)])

def make_chebyshev(n_obs, t_block=T_BLOCK):
    """Chebyshev-Lobatto points (extrema of T_{n_obs-1}) mapped to [0, t_block].

    The points are cosine-spaced: dense near both ends of the block, sparse in
    the middle.
    """
    k = np.arange(n_obs, dtype=float)
    return t_block / 2.0 * (1.0 - np.cos(np.pi * k / (n_obs - 1.0)))

def make_harmonic(n_obs, t_block=T_BLOCK):
    """gaps proportional to the harmonic series 1/1, 1/2, 1/3, ...

    The first gap is the largest, so the cadence is sparse early and dense late.
    """
    gaps = 1.0 / np.arange(1, n_obs, dtype=float)
    gaps = gaps / gaps.sum() * t_block
    return np.concatenate([[0.0], np.cumsum(gaps)])

def make_harmonic_rev(n_obs, t_block=T_BLOCK):
    """time-reversed make_harmonic: dense early, sparse late."""
    return t_block - make_harmonic(n_obs, t_block)[::-1]

def make_two_burst(n_obs, burst1_centre=None, burst2_centre=None,
                   burst_frac=0.35, t_block=T_BLOCK):
    """two dense bursts of exposures, the rest spread uniformly over the block.

    Each burst has max(2, round(burst_frac * n_obs)) exposures spaced MIN_GAP_HR
    apart; burst_frac = 0.35 puts about 70% of the exposures in the bursts. The
    leftover exposures are spread uniformly over the whole block and can fall
    inside a burst. The first and last exposures are then moved to 0 and t_block,
    which takes one exposure from each burst: at n_obs = 10 the bursts hold three
    each, centred near 2.1 and 5.9 h in an 8 h block. Requires n_obs >= 4.

    Args:
        burst1_centre, burst2_centre: burst centres in h from the block start;
            default 1/4 and 3/4 of t_block.
    """
    if n_obs < 4:
        raise ValueError(f'make_two_burst needs n_obs >= 4 (two bursts of two), got {n_obs}')
    burst1_centre = 0.25 * t_block if burst1_centre is None else burst1_centre
    burst2_centre = 0.75 * t_block if burst2_centre is None else burst2_centre
    n_per_burst = max(2, int(round(n_obs * burst_frac)))
    n_fill      = n_obs - 2 * n_per_burst
    half        = (n_per_burst - 1) * MIN_GAP_HR / 2.0
    b1          = np.linspace(burst1_centre - half, burst1_centre + half, n_per_burst)
    b2          = np.linspace(burst2_centre - half, burst2_centre + half, n_per_burst)
    if n_fill > 0:
        fill  = np.linspace(0.0, t_block, n_fill + 2)[1:-1]
        times = np.sort(np.concatenate([b1, b2, fill]))
    else:
        times = np.sort(np.concatenate([b1, b2]))
    times = np.clip(times, 0.0, t_block)
    times[0] = 0.0; times[-1] = t_block
    return times

def make_tripartite(n_obs, early_frac=0.30, late_frac=0.30, t_block=T_BLOCK):
    """dense sections at the start and end of the block, sparse fill in the middle.

    round(early_frac * n_obs) exposures (at least 2) fill [0, n_early * MIN_GAP_HR]
    and round(late_frac * n_obs) (at least 2) fill the same span before t_block;
    the remaining exposures are spread uniformly between them. The 0.30 defaults
    put about 60% of the exposures in the two dense sections. Requires n_obs >= 4.
    """
    n_early    = max(2, int(round(n_obs * early_frac)))
    n_late     = max(2, int(round(n_obs * late_frac)))
    n_mid      = n_obs - n_early - n_late
    early_end  = n_early * MIN_GAP_HR
    late_start = t_block - n_late * MIN_GAP_HR
    early      = np.linspace(0.0,       early_end,  n_early)
    late       = np.linspace(late_start, t_block,   n_late)
    if n_mid > 0:
        mid   = np.linspace(early_end, late_start, n_mid + 2)[1:-1]
        times = np.sort(np.concatenate([early, mid, late]))
    else:
        times = np.sort(np.concatenate([early, late]))
    times = np.clip(times, 0.0, t_block)
    times[0] = 0.0; times[-1] = t_block
    return times

def make_random_fixed(n_obs, t_block=T_BLOCK, seed=0):
    """n_obs uniform random times on [0, t_block], reproducible from seed.

    The min-gap projection makes the output deviate from uniform.
    """
    rng = np.random.default_rng(seed)
    return np.sort(rng.uniform(0, t_block, n_obs))

# Several shapes (chebyshev, exp_decay) put gaps below MIN_GAP_HR at large n_obs, so
# every make_* output is projected onto the floor here rather than in each generator.
def _enforce_min_gap(times, t_block=T_BLOCK, min_gap=MIN_GAP_HR):
    """push sorted observations apart to at least min_gap (h) within [0, t_block].

    The push runs forward; if the last time passes t_block it is pinned there and
    the push runs backward, then forward again. If (n - 1) gaps of min_gap do not
    fit, a uniform grid on [0, t_block] is returned. Idempotent, and a no-op on
    sorted cadences in [0, t_block] that already comply.
    """
    t = np.sort(np.asarray(times, dtype=float))
    n = len(t)
    if n < 2:
        return np.clip(t, 0.0, t_block)
    if (n - 1) * min_gap > t_block + 1e-12:   # float tolerance
        return np.linspace(0.0, t_block, n)   # infeasible at this spacing
    for i in range(1, n):
        t[i] = max(t[i], t[i - 1] + min_gap)
    if t[-1] > t_block:
        # backward push, not a rescale: rescaling shrinks every gap back below the floor
        t[-1] = t_block
        for i in range(n - 2, -1, -1):
            t[i] = min(t[i], t[i + 1] - min_gap)
        t[0] = max(t[0], 0.0)
        for i in range(1, n):
            t[i] = max(t[i], t[i - 1] + min_gap)
    return np.clip(t, 0.0, t_block)


def _wrap_archetypes():
    """replace every make_* in this module with a wrapper that applies _enforce_min_gap.

    The wrapper passes the caller's t_block (or the function's default) to
    _enforce_min_gap and keeps the original name and docstring.
    """
    import functools, inspect, sys as _sys
    mod = _sys.modules[__name__]
    for _name in [n for n in dir(mod) if n.startswith('make_')]:
        _fn = getattr(mod, _name)
        if not callable(_fn) or getattr(_fn, '_gap_enforced', False):
            continue

        sig = inspect.signature(_fn)

        @functools.wraps(_fn)
        def _wrapped(*a, _f=_fn, _sig=sig, **kw):
            bound = _sig.bind(*a, **kw)
            bound.apply_defaults()
            t_block = bound.arguments.get('t_block', T_BLOCK)
            return _enforce_min_gap(_f(*a, **kw), t_block=t_block)
        _wrapped._gap_enforced = True
        setattr(mod, _name, _wrapped)


_wrap_archetypes()


def anchored_mingap_cadences(n, count, t_block, min_gap, rng):
    """random anchored cadences: (count, n) times (h), t_1 = 0, t_n = t_block.

    Every gap is >= min_gap (h). The n-2 interior times are uniform over the
    min-gap polytope (sorted uniforms on the reduced span, plus i * min_gap)."""
    n    = int(n)
    span = float(t_block) - (n - 1) * float(min_gap)
    if span < 0:
        raise ValueError(f'infeasible: N={n} needs {(n-1)*min_gap:.3f} h of gaps in {t_block} h. '
                         'use fewer observations or a shorter minimum gap')
    u     = np.sort(rng.uniform(0.0, span, size=(int(count), n - 2)), axis=1)
    inner = u + np.arange(1, n - 1, dtype=np.float64)[None, :] * float(min_gap)
    out   = np.empty((int(count), n))
    out[:, 0] = 0.0; out[:, -1] = float(t_block); out[:, 1:-1] = inner
    return out


def _project_times(x_np, t_block=T_BLOCK):
    """project candidate times (h) onto an anchored cadence: t_1 = 0, t_N = t_block.

    Every gap ends >= MIN_GAP_HR. The times are clipped to [0, t_block], sorted,
    and t_1 is set to 0. A forward pass pushes each time to at least MIN_GAP_HR
    after its predecessor and may overshoot t_block. On overshoot the interior
    times are rescaled linearly into [MIN_GAP_HR, t_block - MIN_GAP_HR], then a
    forward pass and a backward pass (against the right anchor) repair gaps lost
    to rounding. Finally t_N is set to t_block.
    """
    t    = np.sort(np.clip(np.array(x_np, dtype=float), 0.0, t_block))
    t[0] = 0.0
    for j in range(1, len(t)):
        if t[j] - t[j-1] < MIN_GAP_HR:
            t[j] = t[j-1] + MIN_GAP_HR
    if t[-1] > t_block + 1e-9:                  # 1e-9 h: ignore rounding-level overshoot
        lo, hi     = MIN_GAP_HR, t_block - MIN_GAP_HR
        raw        = t[1:-1]
        rmin, rmax = raw.min(), raw.max()
        span       = rmax - rmin
        # coincident interior times (span <= 1e-8 h) are spread evenly instead
        t[1:-1] = (lo + (raw - rmin) / span * (hi - lo)
                   if span > 1e-8 else np.linspace(lo, hi, len(raw)))
        t[0] = 0.0; t[-1] = t_block
        # forward pass: gaps lost to rounding in the rescaling
        for j in range(1, len(t) - 1):
            if t[j] - t[j-1] < MIN_GAP_HR:
                t[j] = t[j-1] + MIN_GAP_HR
        # backward pass: trailing gaps against the right anchor
        for j in range(len(t) - 2, 0, -1):
            if t[j+1] - t[j] < MIN_GAP_HR:
                t[j] = t[j+1] - MIN_GAP_HR
    t[0] = 0.0; t[-1] = t_block
    return t


def get_archetype_inits(n_obs, rng):
    """CMA-ES starting cadences: {name: times (h)}.

    The 8 archetypes below plus CMA_N_RANDOM uniform draws on [0, T_BLOCK] with
    both ends anchored (rand00, rand01, ...), drawn from rng.
    """
    random_inits = []
    for _ in range(CMA_N_RANDOM):
        t = np.sort(rng.uniform(0.0, T_BLOCK, n_obs))
        t[0] = 0.0; t[-1] = T_BLOCK
        random_inits.append(t)

    return {
        'uniform':    np.linspace(0.0, T_BLOCK, n_obs),
        'log':        make_log(n_obs),                    # dense-late
        'expgrowth':  make_exp_growth(n_obs),             # dense-early
        'chebyshev':  make_chebyshev(n_obs),              # dense at both ends
        'twoburst':   make_two_burst(n_obs),              # two bursts plus uniform fill
        'tripartite': make_tripartite(n_obs),             # dense start and end, sparse middle
        'geometric':  make_geometric(n_obs),              # gaps growing geometrically: dense early
        'harmonic':   make_harmonic(n_obs),               # gaps shrinking as 1/j: dense late
        **{f'rand{i:02d}': t for i, t in enumerate(random_inits)},
    }
