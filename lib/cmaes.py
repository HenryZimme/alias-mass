"""Runs CMA-ES (covariance matrix adaptation evolution strategy) on cadence times against an alias-mass loss.

make_cma_objective and make_batch_objective wrap a loss from
alias_mass.make_alias_mass_loss_fn; cma_run runs one start and cma_run_many several
in lockstep with one batched objective call per generation.
"""
from __future__ import annotations

import os
import numpy as np
import cma as _cma

import cuda_preload
jax = cuda_preload.load_jax()          # float64 and full-precision matmuls; None without JAX
jnp = jax.numpy if jax is not None else None

from config import (T_BLOCK, CMA_SIGMA0, CMA_MAX_FEVALS, CMA_EARLY_STOP_WINDOW,
                    CMA_EARLY_STOP_DELTA, CMA_EXTRA_BUDGET, CMA_MAX_FEVALS_TOTAL)
from cadences import _project_times


def make_cma_objective(loss_and_grad_fn):
    """wrap a loss from make_alias_mass_loss_fn into a numpy callable for CMA-ES.

    Each candidate is projected (_project_times) and passed as float32, as in
    make_batch_objective, so both objectives evaluate the same input. Calls
    loss_and_grad_fn.loss when present (value only), else loss_and_grad_fn(t)[0].
    """
    f = getattr(loss_and_grad_fn, 'loss', None)

    def objective(x_np):
        t = jnp.array(_project_times(x_np), dtype=jnp.float32)
        return float(f(t) if f is not None else loss_and_grad_fn(t)[0])

    return objective


# bytes for one batched CMA-ES evaluation chunk; 6 GiB default
CMA_EVAL_MEM_BUDGET = int(os.environ.get('CADENCE_CMA_MEM_BUDGET', str(6 << 30)))


def make_batch_objective(loss_and_grad_fn):
    """vectorised companion to make_cma_objective: batch_objective(solutions) -> (n,) losses.

    Candidates are projected, padded and evaluated by jax.vmap in fixed-size
    chunks of at most 64; under cma_run_many one call holds the populations of
    several runs.
    """
    f = getattr(loss_and_grad_fn, 'loss', None) or (lambda x: loss_and_grad_fn(x)[0])

    @jax.jit
    def _batch(xs):   # xs: (chunk, n_obs) float32
        return jax.vmap(f)(xs)

    # fixed chunk: one jit shape, and memory bounded however many lockstep runs
    # are pending (each candidate needs bytes_per_eval). The cap of 64 limits the
    # compiled batch size; 16 is used when the loss gives no estimate.
    per   = getattr(loss_and_grad_fn, 'bytes_per_eval', 0)
    chunk = int(max(1, min(64, CMA_EVAL_MEM_BUDGET // per))) if per else 16

    def batch_objective(solutions_np):
        projected = np.stack([_project_times(x) for x in solutions_np])
        n         = len(projected)
        pad       = (-n) % chunk
        if pad:
            projected = np.concatenate([projected, np.repeat(projected[:1], pad, 0)])
        xs = jnp.array(projected, dtype=jnp.float32)
        return np.concatenate([np.asarray(_batch(xs[i:i + chunk]))
                               for i in range(0, len(xs), chunk)])[:n]

    return batch_objective


def _cma_gen(init_times, n_obs, sigma0=CMA_SIGMA0, seed=0, _history=None):
    """CMA-ES from init_times as a generator: yields each population and receives its fitnesses.

    Returns (best_times_np, best_loss, fevals_used, stop_reason); driven by
    cma_run and cma_run_many. With W = CMA_EARLY_STOP_WINDOW and improvement =
    best loss W - 1 generations ago minus the current best loss:
      - base run (budget CMA_MAX_FEVALS): after each generation, once W have
        run, improvement < CMA_EARLY_STOP_DELTA stops with 'stagnation';
      - the base run can also end on its budget or another cma stop criterion
        (e.g. tolx); with no best point the result is 'no_result';
      - then improvement < CMA_EARLY_STOP_DELTA (0 if fewer than W generations
        ran) gives 'stagnation'; fevals >= CMA_MAX_FEVALS_TOTAL gives 'budget';
        otherwise one extension run of min(CMA_EXTRA_BUDGET,
        CMA_MAX_FEVALS_TOTAL - fevals) evaluations starts from the best point
        and the better of the two runs is returned as 'extended'.
    If _history is a list, the per-generation best losses (base run and any
    extension) are appended to it.
    """
    _eps = 1e-4                                 # h: keeps x0 strictly inside the bounds for cma
    x0   = np.clip(np.array(init_times, dtype=float), _eps, T_BLOCK - _eps)

    def _ret(times, loss, fevals, reason):
        """flush gen_bests into _history (if provided) then return."""
        if _history is not None:
            _history.extend(gen_bests)
        return times, loss, fevals, reason

    def _make_es(max_fevals, s=seed):
        opts                   = _cma.CMAOptions()
        opts['bounds']         = [[0.0] * n_obs, [T_BLOCK] * n_obs]
        opts['maxfevals']      = max_fevals
        opts['verbose']        = -9
        opts['seed']           = int(s) % (2**31)
        opts['tolx']           = 1e-3  # h: stop once steps are far below MIN_GAP_HR
        opts['tolfun']         = 0     # disabled: fires immediately on noisy objectives
        opts['tolflatfitness'] = 0     # disabled: fires when population fitness is flat
        return _cma.CMAEvolutionStrategy(list(x0), sigma0, opts)

    # cma draws from the global numpy RNG (seeded at construction); runs in
    # lockstep would interleave those draws, so each run keeps its own state
    es        = _make_es(CMA_MAX_FEVALS)
    rs        = [np.random.get_state()]
    fevals    = 0
    gen_bests = []

    # base run, with a stagnation check every generation
    while not es.stop():
        np.random.set_state(rs[0]); solutions = es.ask(); rs[0] = np.random.get_state()
        fitnesses = yield solutions
        np.random.set_state(rs[0]); es.tell(solutions, list(fitnesses)); rs[0] = np.random.get_state()
        fevals   += len(solutions)
        gen_bests.append(float(es.result.fbest))

        if len(gen_bests) >= CMA_EARLY_STOP_WINDOW:
            window_improvement = gen_bests[-CMA_EARLY_STOP_WINDOW] - gen_bests[-1]
            if window_improvement < CMA_EARLY_STOP_DELTA:
                if es.result.xbest is None:
                    return _ret(_project_times(init_times), float('inf'), fevals, 'stagnation')
                return _ret(_project_times(es.result.xbest),
                            float(es.result.fbest), fevals, 'stagnation')

    if es.result.xbest is None:
        return _ret(_project_times(init_times), float('inf'), fevals, 'no_result')

    # extension decision. final_window_improvement is 0 when fewer than W
    # generations ran (e.g. tolx fired); that counts as stagnation too.
    final_window_improvement = (
        gen_bests[-CMA_EARLY_STOP_WINDOW] - gen_bests[-1]
        if len(gen_bests) >= CMA_EARLY_STOP_WINDOW else 0.0)

    if final_window_improvement < CMA_EARLY_STOP_DELTA:
        # not improving enough: stagnation, whatever ended the loop
        return _ret(_project_times(es.result.xbest),
                    float(es.result.fbest), fevals, 'stagnation')

    if fevals >= CMA_MAX_FEVALS_TOTAL:
        # still improving, hard cap reached
        best_es     = es
        stop_reason = 'budget'
    else:
        # still improving, room left: extend
        extra_allowed = min(CMA_EXTRA_BUDGET, CMA_MAX_FEVALS_TOTAL - fevals)
        es2           = _make_es(extra_allowed, s=seed + 1)
        es2.mean      = np.clip(es.result.xbest, _eps, T_BLOCK - _eps)
        rs[0]         = np.random.get_state()
        while not es2.stop():
            np.random.set_state(rs[0]); solutions = es2.ask(); rs[0] = np.random.get_state()
            fitnesses = yield solutions
            np.random.set_state(rs[0]); es2.tell(solutions, list(fitnesses)); rs[0] = np.random.get_state()
            fevals += len(solutions)
            gen_bests.append(float(es2.result.fbest))
        best_es     = (es2 if (es2.result.xbest is not None and
                               float(es2.result.fbest) < float(es.result.fbest))
                       else es)
        stop_reason = 'extended'

    if best_es.result.xbest is None:
        return _ret(_project_times(init_times), float('inf'), fevals, stop_reason)
    return _ret(_project_times(best_es.result.xbest),
                float(best_es.result.fbest), fevals, stop_reason)


def cma_run(init_times, objective, n_obs, sigma0=CMA_SIGMA0, seed=0,
            batch_objective=None, _history=None):
    """one CMA-ES run (see _cma_gen); returns (best_times, best_loss, fevals, stop_reason)."""
    return cma_run_many({0: (init_times, seed, _history)}, objective, n_obs, sigma0,
                        batch_objective)[0]


def cma_run_many(runs, objective, n_obs, sigma0=CMA_SIGMA0, batch_objective=None,
                 on_gen=None):
    """several independent CMA-ES runs in lockstep, one batched objective call per generation.

    Every generation, the pending populations of all live runs go to the
    objective in one call. Each run keeps its own RNG state, so results equal
    sequential cma_run calls as long as batch_objective returns, row by row, what
    objective would. runs: {key: (init_times, seed, history_list_or_None)}.
    on_gen(gen, n_live, n_done), if given, is called after every generation.
    Returns {key: (best_times, best_loss, fevals, stop_reason)}."""
    gens         = {k: _cma_gen(t0, n_obs, sigma0, sd, h) for k, (t0, sd, h) in runs.items()}
    out, pending = {}, {}
    gen          = 0
    for k, g in gens.items():
        try:
            pending[k] = next(g)
        except StopIteration as e:
            out[k] = e.value
    while pending:
        keys = list(pending)
        sols = [x for k in keys for x in pending[k]]
        if batch_objective is not None:
            fit = list(batch_objective(sols))
        else:
            fit = [objective(x) for x in sols]
        pos = 0
        for k in keys:
            n = len(pending[k])
            try:
                pending[k] = gens[k].send(fit[pos:pos + n])
            except StopIteration as e:
                out[k] = e.value
                del pending[k]
            pos += n
        gen += 1
        if on_gen is not None:
            on_gen(gen, len(pending), len(out))
    return out
