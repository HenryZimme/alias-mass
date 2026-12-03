"""Pipeline parameters and paths: the Config dataclass, its instance cfg and module-level aliases.

Modules import names from here (`from config import cfg, T_BLOCK`). Paths resolve from
the project folder (the one holding lib/):
  checkpoints  <project>/data        ($CADENCE_DATA_DIR overrides)
  raw inputs   <project>/database    ($CADENCE_DB_DIR overrides): ALCDEF_ALL.zip, lc_summary.csv
Stage checkpoints are read from and written to DATA_DIR, so a stage whose checkpoint
is current is skipped on re-run.
"""
import os
import json
from pathlib import Path
from dataclasses import dataclass, asdict, field


_ROOT = Path(__file__).resolve().parent.parent


def _resolve_data_dir() -> str:
    return os.environ.get('CADENCE_DATA_DIR') or str(_ROOT / 'data')


def _resolve_db_path(filename: str) -> str:
    return str(Path(os.environ.get('CADENCE_DB_DIR') or _ROOT / 'database') / filename)


@dataclass
class Config:
    # --- paths ---
    data_dir:    str = field(default_factory=_resolve_data_dir)
    alcdef_zip:  str = field(default_factory=lambda: _resolve_db_path('ALCDEF_ALL.zip'))
    lcdb_csv:    str = field(default_factory=lambda: _resolve_db_path('lc_summary.csv'))

    # --- corpus selection from the LCDB summary ---
    p_min_hr:        float = 2.2    # h, rubble-pile spin barrier
    p_max_hr:        float = 20.0   # h
    min_points:      int   = 100    # ALCDEF points per object
    night_gap_days:  float = 0.4    # d; separates nights in a session (9.6 h: above in-night gaps, below the daytime gap)
    min_amplitude:   float = 0.2    # mag; below this the truth fit is unreliable
    required_quality: str  = 'secure'   # LCDB U code; 'secure' = U in {3, 3-}
    fourier_n_terms: int   = 4      # harmonics of the truth light-curve fit

    # --- five quality gates; gate_scatter_amp_floor modifies the scatter gate ---
    gate_min_points:        int   = 150    # merged points, after duplicate (jd, mag) removal
    gate_min_coverage:      float = 0.75   # occupied 15-min phase bins / bins per period (at most 200 bins)
    gate_amp_factor:        float = 2.0    # truth-fit amplitude within this factor of LCDB
    gate_max_scatter_frac:  float = 0.4    # fit rms / amplitude
    gate_scatter_amp_floor: float = 0.10   # mag; keeps low-amplitude objects from failing on rms alone
    gate_min_pts_per_cycle: float = 20.0   # points per rotation over the baseline; fails if baseline < P

    # --- cadence grid ---
    N_OBS_VALUES: tuple = (8, 9, 10, 11, 12)   # exposures per night, N
    T_BLOCK:      float = 8.0          # h, usable dark-time block per night
    MIN_GAP_HR:   float = 15.0 / 60.0  # h, minimum gap between exposures (15 min)
    # (name, lower edge h, upper edge h)
    PERIOD_BINS:  tuple = (('short', 2.2, 8.0), ('medium', 8.0, 16.0), ('long', 16.0, 20.0))

    # --- alias rate and design ---
    # N_TRIALS: noise trials per (asteroid, cadence) of the Monte Carlo alias rate A_R.
    # NOISE_SIGMA: Gaussian noise per exposure (mag); the analytic temperature T* = 2 sigma^2.
    N_TRIALS:     int   = 500
    NOISE_SIGMA:  float = 0.04
    TOL_FRAC:     float = 0.05         # Warner (2007) period-recovery tolerance
    BASE_SEED:    int   = 42           # base seed of every analysis: folds, shared reference set, design, cloud, benchmark

    # --- CMA-ES (covariance matrix adaptation evolution strategy) ---
    CMA_SIGMA0:            float = 0.8     # h, initial step size on the exposure times
    CMA_MAX_FEVALS:        int   = 4000    # base budget of loss evaluations per run
    CMA_MAX_FEVALS_TOTAL:  int   = 5000    # hard cap including the extension
    CMA_N_RANDOM:          int   = 4       # random starts added to the 8 archetype starts
    # stop when the best alias mass improves by less than DELTA over WINDOW generations
    CMA_EARLY_STOP_WINDOW: int   = 25
    CMA_EARLY_STOP_DELTA:  float = 1e-5
    CMA_EXTRA_BUDGET:      int   = 1000    # one extension, granted if still improving at CMA_MAX_FEVALS

    # --- rotation phase ---
    # the rotation phase at the start of a night is unknown to the observer, so
    # it is a nuisance parameter with a uniform prior. RANDOM_PHASE draws it per
    # Monte Carlo trial; the alias-mass proxy averages over N_PHI evenly
    # spaced phases (N_phi). False fixes the phase by t mod P and forces N_PHI to 1.
    RANDOM_PHASE:          bool  = True
    # N_phi: the smallest phase count on the rho plateau of the proxy benchmark
    # (06_proxy_vs_mc_benchmark_N12_short.csv, alias_mass rows; registry key bench.rho_am)
    N_PHI:                 int   = 16
    # shift asteroid a's quadrature by u_a in [0, 1), drawn from PROXY_PHASE_SEED and its truth coefficients
    PROXY_PHASE_SHIFT:     bool  = True
    PROXY_PHASE_SEED:      int   = 20_240_611   # fixed tag of the shift stream; any value gives an unbiased quadrature

    # --- trial-frequency grids ---
    # linear on [24/p_max_hr, 24/p_min_hr] c/d. An 8 h baseline makes RSS minima several
    # c/d wide, so the coarse grid resolves them. FALC (two-harmonic least-squares
    # period search, Harris et al. 1989) searches the coarse grid, then the fine grid.
    N_FREQ_GRID:           int   = 200
    N_FREQ_FINE:           int   = 1000
    # relative threshold below which a Fourier design direction is dropped (range_operator)
    # and the ridge weight of the differentiable loss (alias_mass)
    LSQ_RCOND:             float = 1e-8
    # FALC refines the FALC_N_PEAKS highest local maxima of the coarse projected power
    # (lowest minima of RSS), so near-tied basins are not missed; tests/kat_refinement.py
    FALC_N_PEAKS:          int   = 3
    # harmonics of the FALC recovery model; it fits p = 2 * FALC_N_HARMONICS + 1 parameters
    FALC_N_HARMONICS:      int   = 2
    # precision of the FALC energy argmax: 'float32' scores every frequency in float32 and
    # re-scores near-tied fine-grid candidates in float64 (falc.falc_argmin);
    # 'float64' scores everything in float64. tests/falc_precision.py compares the two
    FALC_DTYPE:            str   = 'float32'

    # --- run sizes per analysis ---
    # shared reference set: random anchored min-gap cadences per N, each scored with
    # SHARED_N_TRIALS noise trials per asteroid on every short-bin asteroid (shared_ar.py);
    # the calibration and the proxy benchmark read it
    SHARED_N_CAD:          int   = 2000
    SHARED_N_TRIALS:       int   = 4096
    # temperature sweep: CALIB_N_TEMPS log-spaced tau over CALIB_TAU_RANGE, plus CALIB_N_FINE
    # log-spaced tau within a factor CALIB_FINE_SPAN of the analytic tau* on each side
    # (tau is the temperature in units of sigma^2)
    CALIB_TAU_RANGE:       tuple = (1e-3, 1e3)
    CALIB_N_TEMPS:         int   = 60
    CALIB_FINE_SPAN:       float = 4.0
    CALIB_N_FINE:          int   = 41
    DROPOUT_N_TRIALS:      int   = 100     # losing one exposure: noise trials per asteroid
    BENCH_N_CAD:           int   = 150     # proxy benchmark: the first BENCH_N_CAD shared cadences at N = 12; prior sweep: cadences per pool
    # proxy benchmark: alias mass at every N_phi up to 64; Monte Carlo on a geometric grid
    # of trial counts (BENCH_MC_PER_OCTAVE per doubling, up to BENCH_MC_MAX; each replicate one pass
    # whose first N_trial trials score budget N_trial) until its mean
    # top-BENCH_STOP_TOP regret is <= 0 and its rho reaches alias mass's best. Regret: mean
    # A_R of a method's top-K cadences minus that of the reference's top-K (benchmark.regret_top).
    # The trial-count arm recovers periods on the coarse grid only, the grid alias mass uses;
    # the two references use the coarse-to-fine FALC of every other analysis
    BENCH_AM_PHASES:       tuple = tuple(range(1, 65))
    BENCH_MC_PER_OCTAVE:   int   = 4
    BENCH_MC_MAX:          int   = 2048
    BENCH_N_REP:           int   = 20      # Monte Carlo replicates per trial budget
    BENCH_N_TOP:           tuple = (1, 5, 10)
    BENCH_STOP_TOP:        int   = 5
    BENCH_N_BOOT:          int   = 1000    # bootstrap draws over cadences
    # noise trials of Monte Carlo reference B (reference A is the shared set), equal to
    # SHARED_N_TRIALS so the two references are equally precise; above BENCH_MC_MAX
    BENCH_GT_TRIALS:       int   = SHARED_N_TRIALS
    # prior sweep: population-prior sizes ranked against the whole training set
    PRIOR_SWEEP_SIZES:     tuple = (5, 8, 10, 12, 15, 20, 30, 50, 75, 107)   # asteroids per subsample
    PRIOR_SWEEP_BOOT:      int   = 200     # stratified draws per size and pool
    PRIOR_SWEEP_POOLS:     int   = 64      # independent cadence pools (the bootstrap unit with the fold)
    PRIOR_SWEEP_REF_TRIALS: int  = SHARED_N_TRIALS   # noise trials per held-out reference alias rate
    CV_K:                  int   = 5       # cross-validation folds
    CV_N_RANDOM:           int   = 20      # random anchored cadences per N (null reference)
    # replicates per (fold, N): same starts (archetypes + CMA_N_RANDOM), CMA-ES seeds
    # differ; the design's held-out alias rate is their mean
    CV_N_SEEDS:            int   = 5
    APPENDIX_N_SEEDS:      int   = 1       # medium and long bins, appendix only
    CLOUD_N:               int   = 10_000  # random cadences per N in the Pareto figure
    CLOUD_N_OBS:           tuple = (8, 12)   # N values of the random-cadence population
    N_BOOT:                int   = 5000    # asteroid bootstrap draws for the cross-validation intervals
    SIGNAL_N_BOOT:         int   = 1000    # recovery limits: bootstrap draws over asteroids
    FIG_N_BOOT:            int   = 1000    # figure uncertainty bands: bootstrap draws
    SIGNAL_N_TRIALS:       int   = 200     # recovery limits: noise trials per (asteroid, sigma)
    SIGNAL_LOG2_SIGMA:     tuple = (-9.0, -1.0, 0.5)   # recovery limits: log2 sigma (mag) start, stop, step

    def save(self, path=None):
        """write the config as JSON (default <data_dir>/config.json) and return the path."""
        path = path or os.path.join(self.data_dir, 'config.json')
        Path(self.data_dir).mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=2, default=list)
        return path


# offsets added to a base seed (BASE_SEED unless a caller passes another) so that each
# analysis draws its own random stream; asteroid j of a corpus adds j * SEED_ASTEROID_STRIDE
SEED_ASTEROID_STRIDE = 1000
SEED_FOLD_STRIDE     = 1000          # fold f of the cross-validation adds f * stride to its starts
SEED_DESIGN_STARTS   = 99            # whole-bin design starts: a fold index no fold uses
SEED_SHARED_CADENCES = 33_000        # shared reference cadences (shared_ar.py)
SEED_SHARED_NOISE    = 3_000_000     # shared reference noise and phases, one stream per asteroid
SEED_HELDOUT         = 1_000_000     # held-out scoring
SEED_TRAIN           = 2_000_000     # training scoring
SEED_BASELINE_RANDOM = 77_000        # random baseline cadences, same set in every fold
SEED_CLOUD           = 55_000        # random-cadence cloud

cfg = Config()

# environment variables that change speed and memory use, not results
# (tests/test_performance_knobs.py checks the first three):
#   CADENCE_FALC_MEM_BUDGET, CADENCE_FALC_DRAW_CACHE, CADENCE_CMA_MEM_BUDGET, CADENCE_FALC_FUSED,
#   CADENCE_RANGE_MEM_BUDGET, CADENCE_PROXY_MEM_BUDGET

# CADENCE_CONFIG_OVERRIDES='{"N_TRIALS": 20, ...}' rescales a run (the dry run
# uses it) without editing this file. Unknown keys are an error, not a no-op.
_ov = os.environ.get('CADENCE_CONFIG_OVERRIDES')
if _ov:
    for _k, _v in json.loads(_ov).items():
        if not hasattr(cfg, _k):
            raise KeyError(f'CADENCE_CONFIG_OVERRIDES: unknown config key {_k!r}; '
                           'use a field name of config.Config')
        if isinstance(getattr(cfg, _k), tuple):
            _v = tuple(tuple(x) if isinstance(x, list) else x for x in _v)
        setattr(cfg, _k, _v)

Path(cfg.data_dir).mkdir(parents=True, exist_ok=True)

# module-level aliases of cfg fields
DATA_DIR              = cfg.data_dir
N_OBS_VALUES          = list(cfg.N_OBS_VALUES)
T_BLOCK               = cfg.T_BLOCK
MIN_GAP_HR            = cfg.MIN_GAP_HR
PERIOD_BINS           = [tuple(b) for b in cfg.PERIOD_BINS]
N_TRIALS              = cfg.N_TRIALS
NOISE_SIGMA           = cfg.NOISE_SIGMA
TOL_FRAC              = cfg.TOL_FRAC
BASE_SEED             = cfg.BASE_SEED
CMA_SIGMA0            = cfg.CMA_SIGMA0
CMA_MAX_FEVALS        = cfg.CMA_MAX_FEVALS
CMA_MAX_FEVALS_TOTAL  = cfg.CMA_MAX_FEVALS_TOTAL
CMA_N_RANDOM          = cfg.CMA_N_RANDOM
CMA_EARLY_STOP_WINDOW = cfg.CMA_EARLY_STOP_WINDOW
CMA_EARLY_STOP_DELTA  = cfg.CMA_EARLY_STOP_DELTA
CMA_EXTRA_BUDGET      = cfg.CMA_EXTRA_BUDGET
RANDOM_PHASE          = bool(cfg.RANDOM_PHASE)
N_PHI                 = int(cfg.N_PHI) if cfg.RANDOM_PHASE else 1
# the fixed-phase mode has no rotation-phase quadrature to shift
PROXY_PHASE_SHIFT     = bool(cfg.PROXY_PHASE_SHIFT) and RANDOM_PHASE
PROXY_PHASE_SEED      = int(cfg.PROXY_PHASE_SEED)
N_FREQ_GRID           = int(cfg.N_FREQ_GRID)
N_FREQ_FINE           = int(cfg.N_FREQ_FINE)
LSQ_RCOND             = float(cfg.LSQ_RCOND)
FALC_N_PEAKS          = int(cfg.FALC_N_PEAKS)
FALC_N_HARMONICS      = int(cfg.FALC_N_HARMONICS)
FALC_DTYPE            = str(cfg.FALC_DTYPE)
if FALC_DTYPE not in ('float32', 'float64'):
    raise ValueError(f"FALC_DTYPE = {FALC_DTYPE!r}; set it to 'float32' or 'float64'")
