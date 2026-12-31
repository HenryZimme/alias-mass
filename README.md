# alias-mass

Version 1.1.0. This is the code for Zimmerman, *Efficient Bayesian Cadence Design for Single-Night Asteroid Rotation-Period Recovery* ([arXiv:2612.07100](https://arxiv.org/abs/2612.07100)).

This code validates alias mass as a ranking proxy for and designer of single-night observing cadences for asteroid rotation-period recovery on the corpus I assembled. Alias mass is the analytic posterior mass that sits outside of the true period recovery window, and I take its expectation over rotational phases and a population of Fourier models built from the corpus. If this makes you more curious about what alias mass means and why it matters, I recommend reading the paper.

Simple Overview of Design inputs:

- Population prior: I use the short-bin asteroids (2.2 ≤ P < 8 h) of the corpus, each with a four-harmonic Fourier truth model fitted to ALCDEF photometry at its LCDB period. Only asteroids with LCDB quality codes U in {3, 3-} are kept, and I apply quality filtering.  
- Analysis method: FALC, a two-harmonic least-squares period search over a 2.2-20 h grid (coarse -> fine refinement on the top 3 peaks).  
- Recovery scoring: Here, a recovery counts as correct when \|P\_hat \- P\|/P \< 0.05.

Here is the optimization problem I pose to evaluate metrics on both cadence ranking and design:
- One 8 hour night
- N \= 8-12 exposures with 15 min minimum gaps
- Gaussian per-point noise $\sigma$ = 0.04 mag
- ALCDEF asteroid light curve prior of 4 harmonic Fourier models (2.2 ≤ P < 8 h)
- 2 harmonic least-squares period search recovery method w/ 5% recovery tolerance

Objective: find the cadence that maximizes period recovery over the held-out corpus

True objective: find and validate a principled and computationally efficient cadence design objective function that solves the Objective cheaply and with high fidelity.

## What are we doing here? 

- §1 corpus: parse ALCDEF, match to the LCDB, apply five quality gates, inspect visually, fit truth models: build robust corpus
- §2 folds: five cross-validation folds of the short bin, round-robin within the strata P < P\_split = 2 P\_min = 4.4 h and above, accepted by a five-sample energy test (DISCO) with labels permuted within the strata: divide into  balanced strata 
- §3 proxy calibration: one shared set of random cadences scored once by Monte Carlo on every short-bin asteroid (the reference A\_R that §3 and the §6 ranking-cost benchmark read), then alias mass vs A\_R over a temperature grid: test theoretical posterior empirically  
- §4 cross-validated design: in each fold, CMA-ES on the alias mass from 12 starting points, the run with the lowest training A\_R wins, repeated with several CMA-ES seeds; every run is scored on the held-out fold: design cadences in sample  
- §5 out-of-sample results: the seed-averaged design against uniform, log and random cadences on held-out asteroids, and 10,000 random cadences for the Pareto figure: test cadences out of sample
- §6 cost and prior size: alias mass vs Monte Carlo at matched GPU time, and how many training asteroids the prior needs, scored held out: what's the cost
- §7-8 limits: noise sweep (alias floor), harmonic-content correlation for P/2, dropout of one exposure, all held out; the medium and long bins in an appendix (in-sample): how robust is this
- §9 the recommended cadence per N, trained on every short-bin asteroid (in-sample, not validated): what cadence to try
- §10 the results registry: every number printed, with its interval, method, seed and source checkpoints, is in `data/results.jsonl`: reproducibility

## Quick start (Google Colab, GPU runtime)

Redrawing the figures and tables needs no setup on your end: open `plotting.ipynb` in Colab and Run All. It clones this repository at `v1.1.0` and reads the committed checkpoints in `data/`. Every figure goes to `figs/`, every table to `tables/`.

Recomputing the results:

1. Copy this repository to `MyDrive/alias-mass/`. The raw ALCDEF and LCDB files are needed only to rerun §1a (parse, merge, quality gates), whose output `data/01_gated_*.parquet` is included: to rerun it, run `python fetch_raw_inputs.py` (downloads `ALCDEF_ALL.zip` and `lc_summary.csv` from their Zenodo record into `database/` and checks their SHA-256), then delete `data/01_gated_meta.parquet`.  
2. Open `cadence.ipynb` in Colab on a T4 (or better) and Run All. §0 finds the Drive copy and installs the pinned versions; if it asks for a restart, restart and Run All again. Every checkpoint goes to `data/`. A full run takes 1.5-2 hours on a T4.  
3. Open `plotting.ipynb` and Run All.

Checkpoints are fingerprinted by the code and config that produced them (`lib/stages.py`). A rerun recomputes only stale stages, so Run All on this release skips every stage. If you want to recompute a stage, delete its checkpoint from `data/`.

## Local use

```
pip install -r requirements.txt
python generate_cadence_notebook.py && python generate_plotting_notebook.py
python -m pytest -q tests/
```

The main stages need CUDA (CuPy and JAX). The test suite runs on CPU through `tests/cpu_shim`. The notebooks are build outputs of the generators, committed without outputs.
## Repository layout

See `CODEBASE.md` for the module map. In short:

- `lib/` holds all compute and the important functions.  
- `generate_*.py` build the two notebooks.  
- `tests/` holds unit tests, smoke tests, the golden-number lock (`tests/golden/`), the known-answer audit of FALC and the alias mass, a reduced-scale dry run of both notebooks, the GPU checks, and the figure audits. CI (`.github/workflows/tests.yml`) runs the CPU tests and requires 100% line coverage of `lib/`.

## Data

| Input | Source | Version used |
| :---- | :---- | :---- |
| ALCDEF photometry | alcdef.org, `ALCDEF_ALL.zip` | (2025 April 28 @ 20:47:58) |
| LCDB summary | minorplanet.info, `lc_summary.csv` | V4.0 (2021-09-02) |

Both files, as used here, are archived with their SHA-256 at https://doi.org/10.5281/zenodo.24736011, redistributed with the permission of B. D. Warner and A. W. Harris.

`exclusions.csv` lists the objects rejected at visual inspection. `lcdb_family.csv` lists the LCDB family code of each corpus asteroid (9101 is near-Earth).

## Results

The numbers are in the paper. A full run writes every one of them, with its interval and provenance, to `data/results.jsonl` (`results_latest.csv` has the newest value of each key), and `plotting.ipynb` writes every paper table to `tables/` from those results. `00_environment.json` records the versions and GPU behind each checkpoint.

## Citation

Cite the paper ([arXiv:2612.07100](https://arxiv.org/abs/2612.07100)) and this code ([doi:10.5281/zenodo.24771905](https://doi.org/10.5281/zenodo.24771905), the Zenodo DOI for all versions). `CITATION.cff` has both.

## License

Code: Apache License 2.0 (`LICENSE`). Data, figures and tables: CC BY 4.0 (`LICENSE-DATA`).
