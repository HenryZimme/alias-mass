# Asteroid cadence optimization: map of the code

This is where to look when you want to find, change or check a piece of the code. The science is in the paper; this maps it onto files.

In short: the code designs single-night cadences that minimize the FALC rotation-period alias rate, using alias mass (the posterior probability outside the FALC-correct window, at the analytic temperature T = 2σ²) as a deterministic stand-in for the Monte Carlo alias rate. All of the functions are in `lib/`. The notebooks are built by the `generate_*.py` scripts, so to change a notebook, change its script and regenerate it.

## Notebooks

| File | What it does |
| :---- | :---- |
| `cadence.ipynb` | Computes every checkpoint, §0–§10 (the data-flow table is in its first cell), and reports every number through the results registry. It doesn't draw any figures. |
| `plotting.ipynb` | Draws every paper figure from current checkpoints only, with `figs/manifest.json`, and writes every paper table to `tables/` from the current registry records. It empties `figs/` first. |

## lib/

| Module | What it's for |
| :---- | :---- |
| `config.py` | Every parameter. `CADENCE_CONFIG_OVERRIDES` rescales a run. |
| `stages.py` | Keeps reruns honest: which checkpoint depends on which code and inputs, and whether each one is current (`audit`, `stamp`, `require`). Also the package versions both notebooks install (`PINS`) and the record of the versions and GPU behind each checkpoint (`environment`, `record_env`, `data/00_environment.json`). |
| `alcdef.py` | §1 ALCDEF parsing, the LCDB join, merging sessions per asteroid, the coarse selection and the parquet export. |
| `gates.py` | §1 the five quality gates, and the truth-model fit they use (`_fourier_on_record`). |
| `fourier.py` | Phase folding, rotation phase, the Fourier design matrix (`fourier_design`), the weighted truth-model fit (`fit_fourier`) and its magnitudes (`fourier_mags`). |
| `corpus.py` | Corpus records (`load_records`, `bin_records`), the period bins, and the sub-bands below and above P\_split = 2 P\_min (`P_SPLIT_HR`). |
| `falc.py` | The period search that alias mass is judged against, and its Monte Carlo alias rate. It searches a coarse frequency grid (`freq_grid`, `range_operator`, `range_rss`), refines the 3 best coarse peaks on a fine grid (`FALC_N_PEAKS`), and counts a recovery as correct inside `correct_window`. Failures are sorted into 1-day, half-period and other (`failure_classes`). `alias_rate_matrix` and `alias_rate_corpus` run it over many cadences and asteroids: CUDA kernels on a GPU, plain matrix products on the CPU and in §6a's timed arm, in float32 with near ties re-scored in float64 (`FALC_DTYPE`). |
| `alias_mass.py` | Alias mass: the rotation-phase quadrature over N\_phi phases (`proxy_phase_offsets`), `posterior_proxies` (alias mass and entropy, NumPy or CuPy) and the differentiable loss CMA-ES minimizes (`make_alias_mass_loss_fn`, JAX). |
| `cadences.py` | Structured cadences (uniform, log, Chebyshev and others), the anchored min-gap sampler, the min-gap projection and the CMA-ES starting points (`get_archetype_inits`). |
| `cmaes.py` | CMA-ES objectives and runs (`cma_run`, `cma_run_many`). |
| `folds.py` | §2 the cross-validation folds, accepted by DISCO, an energy test permuted within strata (`disco`). |
| `shared_ar.py` | §3a the reference alias rates that §3b and §6a compare against: one set of random cadences per N, each scored by Monte Carlo on every short-bin asteroid with one noise stream per asteroid (`run_shared`; `matrix` reads it back). Writes `03_shared_cadences.parquet` and `03_shared_ar.parquet`, and resumes from `03_shared/`. |
| `calibration.py` | §3b proxy calibration (`calibrate`): alias mass and entropy against the shared A\_R, over a temperature sweep, on every short-bin asteroid. |
| `cross_validation.py` | §4 cross-validated design with seed replicates (`run_cross_validation`), scoring with shared seeds (`score`), and the whole-bin designs of §8b and §9 (`design_bin`). |
| `heldout.py` | Held-out tables over the cross-validation rows (CPU, pandas only): `heldout_table`, `summarize`, the two-level bootstrap, band rates and the Pareto front. |
| `cloud.py` | §5 the random-cadence cloud for the Pareto figure. |
| `benchmark.py` | §6a ranking cost, alias mass against Monte Carlo, on the first `BENCH_N_CAD` shared cadences at N = 12, with the shared A\_R as reference A (`benchmark_proxy_vs_mc`, `summarize_proxy_benchmark`); also `proxy_matrix` and `ar_corpus`. |
| `prior_size.py` | §6b prior size: how many training asteroids the prior needs, per fold (`run_prior_sweep`, `summarize_prior_sweep`). |
| `signal_limit.py` | §7 the noise sweep, the harmonic-content correlation and the A4 significance test. |
| `dropout.py` | §8a dropout: what losing one exposure costs (`dropout_curve`, `summarize_dropout`). |
| `results.py` | The results registry (`report`, `latest`, `get`, `export`) and the stray-number check. |
| `reporting.py` | One function per paper quantity, computed from checkpoints on the CPU; no stage depends on it. |
| `paper_figures.py` | Every paper figure, one function and one PDF each; colors and markers per cadence come from `plot_params.CADENCE`. |
| `paper_tables.py` | Every paper table as a LaTeX `tabular` with its numbers written in, read only from current `results.jsonl` records; the paper adds the caption and float. |
| `plot_params.py` | The journal style, and fixed colors for each method and band. |
| `cuda_preload.py` | Gets CuPy and JAX running on Colab: loads the pip CUDA wheels before CuPy, starts JAX in full precision (`load_jax`), checks it (`jax_check`, the §0 jax line) and finds plugins for the wrong CUDA version (`stale_cuda_plugins`). |
| `console.py` | The console format below: `stage`, `skip`, `item`, `bar`, `postfix`, `timer`. |

## Console output

If you add or change a stage, follow this format, so a two-hour run reads the same the whole way through. It all comes from `lib/console.py`, which only prints (no `logging`). `console.py` and `cuda_preload.py` don't change any numbers, so `stages.py` doesn't fingerprint them.

- Stage lines start at column 0 with the section: `§4 cross-validation: running`, then `§4 cross-validation: done in 25m 24s` (or `failed after`, `stopped after`). A checkpoint that's already current prints one line saying so (`§4 cross-validation: current, skipped`). A cell that only reads or checks prints one result line, like `§1d corpus gate: 381 asteroids, 381 truth models (minimum 30), passed`.
- Steps and results are two-space lines under their stage, `noun: result`, lowercase except physics symbols (A1, P, T), with thousands separators on counts and the elapsed time in parentheses for anything that takes time: `parse: 384,935 sessions from 24,643 of 24,643 files, 2 workers (4m 00s)`. Breakdowns go four spaces in.
- Every loop that takes more than a few seconds gets a progress bar: a text `tqdm` bar (not the widget, so it stays in a saved notebook), `desc: pct|bar| n/total [elapsed<remaining, rate unit/s, where]`. Only one bar is live at a time: an outer loop either has its own bar, whose postfix names the inner position (`postfix`), or prints a step line per iteration while the inner work has the bar. Lines printed while a bar is live go through `item` (`tqdm.write`), so the bar redraws under them. Inside a timed region (§6a) nothing redraws; the bar moves between timed calls.
- `built()` prints `saved: <checkpoint>` for every checkpoint it stamps, and other files get the same line where they're written.
- Warnings read `warning: ...`. Errors are raised in lowercase, with no period, and say how to fix the problem.
- No tags (`[pareto]`), no Unicode arrows or check marks, no separator lines.

`lib` functions take `verbose` (on by default); with it off they print nothing and draw no bars. Functions that loop over chunks of cadences (`alias_rate_matrix`, `posterior_proxies`, `ar_corpus`) only draw a bar when you pass `progress=<label>`, since most calls are for one cadence.

If a Colab runtime ships the CUDA 13 jax plugin next to the CUDA 12 one that §0 installs, jax prints a "plugin ... not compatible" warning and two "Jax plugin configuration error" tracebacks, and can come up on the wrong backend. §0 removes jax plugins for the other CUDA version before jax loads, so you shouldn't see this. If you do, `jax_check` prints the held messages in full and stops; restart the session and Run All again.

## Tests

| File | What it checks | Typical time |
| :---- | :---- | :---- |
| `tests/golden_numbers.py` | Locks the numbers on a 24-asteroid fixture (`tests/golden/`). Deliberate changes go through `--update --reason`, which writes the reason to `numbers_log.md`. | \~90 s CPU |
| `tests/smoke.py` | Fast checks of pipeline invariants: the weighted truth fit, phase offsets, one alias-rate estimator, fixed-phase mode. The golden lock checks the numbers themselves. | seconds |
| `tests/release_data.py` | Which files in `data/` the release ships (checkpoints, run records and the inspection pages); the dry run reads it. | none |
| `tests/test_*.py` | Unit tests, one file per module or topic (for example, `test_shared_ar.py` covers the shared reference set and what reads it). | \~70 s CPU in all |
| `tests/kat_audit.py` | Known-answer audit (65 checks) of the numerical functions in `fourier`, `falc`, `alias_mass`, `cadences`, `calibration`, `folds`, `heldout`, `signal_limit`, `benchmark`, `gates` and `alcdef`, against answers known in closed form, by construction, or from an independent brute-force version. Writes `tests/kat_out/`. | \~1 min CPU |
| `tests/kat_refinement.py` | The coarse-to-fine FALC search (`FALC_N_PEAKS`) against an exhaustive search over the whole fine grid. | seconds |
| `tests/registry_nan_check.py` | No current record in `data/results.jsonl` is null. | seconds |
| `tests/dryrun_notebooks.py` | Runs both notebooks from scratch at reduced scale, then the held-out rule, the figure data check, the stray-number check and the CPU-only reporting test. | \~2 min CPU at `--n-ast 40` |
| `tests/heldout_check.py`, `tests/figure_data_check.py`, `tests/stray_numbers.py` | The dry run's checks after the run; you can also run them on a real `data/`. | seconds to a minute |
| `tests/figure_audit.py` | Accessibility audit of every paper figure: text at least 9 pt, text contrast at least 4.5:1, data marks at least 3:1, no titles, ApJ widths. Writes grayscale copies (the dry run runs it). | \~1 min CPU |
| `tests/falc_precision.py` | FALC in float32 against float64 on the short-bin corpus: how many recovered indices and failure classes change, and how much the mean A\_R per cadence moves. Exits 1 above the acceptance thresholds. | \~30 s CPU |
| `tests/gpu_check.py` | The GPU paths against the CPU paths: FALC kernels in both precisions, float32 on the GPU against float64 on the CPU, alias mass on CuPy, and the JAX loss on the GPU. Needs a GPU runtime (`CADENCE_GPU_CHECK_SELFTEST=1` runs it on the stand-in). | \~20 s CPU self-test |
| `tests/test_loss_gradient.py` | The JAX gradient of the alias-mass loss against central finite differences. | seconds |
| `tests/cpu_shim/` | A NumPy stand-in for CuPy; `HostRawKernel` runs the CUDA kernels on the CPU through g++. | none |

CI (`.github/workflows/tests.yml`) runs pytest, the golden lock, the smoke tests, the known-answer audit, the figure audit and the reporting test under coverage, and fails below 100% line coverage of `lib/` (`.coveragerc` lists the few lines it leaves out, each with its reason). Then it runs both notebooks at reduced scale (`tests/dryrun_notebooks.py --n-ast 40`).
