"""Known-answer tests (KATs) for the numerical functions in fourier, falc, alias_mass, cadences, calibration, folds, heldout, signal_limit, benchmark, gates and alcdef.

Each check feeds a function an input whose answer is known in closed form, by
construction, or from an independent brute-force reimplementation, and compares.
Cross-validation selection, cloud, reporting, results, stages and paper_figures are
not covered.

Run:  python tests/kat_audit.py            (CPU, about 1 min)
Out:  tests/kat_out/kat_report.pdf         summary page, then one page per group, one panel per check
      tests/kat_out/kat_<group>.png        the same page for each group
      tests/kat_out/kat_summary.png        every check, pass/fail, worst error / tolerance
      tests/kat_out/kat_results.csv
Exit 1 if any check fails.

Reading a panel: the known answer is drawn in black (open circles or a dashed
line), the computed value in blue (dots, crosses or a solid line), the tolerance
as a grey band or bar. Identity panels plot computed against known with a dashed
diagonal; histogram panels draw the reference density dashed. Badge colour:
pass (green) / fail (red); err <= tol passes.
"""
import os, sys, types
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault('CADENCE_DATA_DIR', str(ROOT / 'tests' / 'golden' / 'fixture'))
sys.path.insert(0, str(ROOT / 'tests' / 'cpu_shim'))
sys.path.insert(0, str(ROOT / 'lib'))

import warnings; warnings.filterwarnings('ignore')
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats
from scipy.linalg import lstsq

import config
import alias_mass
import cadences as cad
import falc
import fourier
import cross_validation as cval
import calibration as cal

import folds as fo
import heldout as ho
import signal_limit as sl
import benchmark as bm
import gates
import alcdef

OUT = ROOT / 'tests' / 'kat_out'; OUT.mkdir(exist_ok=True)
GOOD, BAD, EXP, BAND = '#1a7f37', '#cf222e', 'black', '#d0d7de'
CHECKS = []


def check(group, name, err, tol, plot, note=''):
    """record one check and print its line.

    err is the worst absolute deviation from the known answer (or a 0/1 count of
    violations), tol the allowed deviation; plot(ax) draws the evidence.
    """
    err = float(np.nanmax(np.abs(np.atleast_1d(err)))) if np.size(err) else 0.0
    ok = bool(err <= tol)
    CHECKS.append(dict(group=group, name=name, err=err, tol=tol, ratio=err / tol if tol else
                       (0.0 if err == 0 else np.inf), passed=ok, note=note, plot=plot))
    print(f"  {'PASS' if ok else 'FAIL'}  {group:14s} {name:48s} err={err:.3g} tol={tol:.3g} {note}")


# plot helpers
def p_xy(x, exp, got, xl='', yl='', logy=False, tol=None):
    def f(ax):
        if tol is not None:
            ax.fill_between(x, np.asarray(exp) - tol, np.asarray(exp) + tol, color=BAND, lw=0)
        ax.plot(x, exp, 'o', mfc='none', mec=EXP, ms=7, label='known')
        ax.plot(x, got, '.', color='C0', ms=5, label='computed')
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        if logy: ax.set_yscale('log')
        ax.legend(fontsize=6, loc='best')
    return f


def p_line(x, exp, got, xl='', yl='', logy=False):
    def f(ax):
        ax.plot(x, exp, '--', color=EXP, lw=2, label='known')
        ax.plot(x, got, '-', color='C0', lw=1, label='computed')
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        if logy: ax.set_yscale('log')
        ax.legend(fontsize=6)
    return f


def p_id(exp, got, xl='known', yl='computed'):
    def f(ax):
        e, g = np.ravel(exp), np.ravel(got)
        lo, hi = min(e.min(), g.min()), max(e.max(), g.max())
        ax.plot([lo, hi], [lo, hi], '--', color=EXP, lw=1)
        ax.plot(e, g, '.', color='C0', ms=4)
        ax.set_xlabel(xl); ax.set_ylabel(yl)
    return f


def p_scalars(labels, exp, got, tol):
    def f(ax):
        x = np.arange(len(labels))
        e = np.asarray(exp, float); g = np.asarray(got, float)
        t = np.broadcast_to(tol, e.shape)
        ax.bar(x, 2 * t, bottom=e - t, color=BAND, width=0.6)
        ax.plot(x, e, 'o', mfc='none', mec=EXP, ms=9)
        ax.plot(x, g, 'x', color='C0', ms=7, mew=2)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6, rotation=30, ha='right')
    return f


def p_hist(vals, ref_pdf=None, xl='', rng=None):
    def f(ax):
        ax.hist(vals, bins=20, range=rng, density=True, color='C0', alpha=.6)
        if ref_pdf is not None:
            xs = np.linspace(*(rng or (np.min(vals), np.max(vals))), 200)
            ax.plot(xs, ref_pdf(xs), '--', color=EXP, lw=2)
        ax.set_xlabel(xl)
    return f


def p_cad(cads, label, tb=config.T_BLOCK, gap=config.MIN_GAP_HR):
    def f(ax):
        for i, t in enumerate(cads):
            ax.plot(t, np.full(len(t), i), '|', ms=8, color='C0')
        ax.axvline(0, color=EXP, ls='--'); ax.axvline(tb, color=EXP, ls='--')
        ax.set_xlabel('t (h)'); ax.set_ylabel(label); ax.set_xlim(-.3, tb + .3)
    return f


def mags(phi, c):
    """independent truth-model evaluation: a0 + sum_k a_k cos 2pi k phi + b_k sin."""
    out = np.full_like(phi, c[0], dtype=float)
    for k in range(1, (len(c) - 1) // 2 + 1):
        out += c[2 * k - 1] * np.cos(2 * np.pi * k * phi) + c[2 * k] * np.sin(2 * np.pi * k * phi)
    return out


def rss_brute(t_days, y, f):
    """independent RSS of the 5-column 2-harmonic fit at frequency f by lstsq."""
    w = 2 * np.pi * f * t_days
    D = np.column_stack([np.ones_like(t_days), np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)])
    r = y - D @ np.linalg.lstsq(D, y, rcond=None)[0]
    return float(r @ r)


rng = np.random.default_rng(12345)
TB, GAP, TOL = config.T_BLOCK, config.MIN_GAP_HR, config.TOL_FRAC

# fourier, the FALC grid and range form (falc), the alias-mass proxies (alias_mass)
G = 'fourier/falc/alias_mass'
print(G)
f = falc.freq_grid()
check(G, 'freq_grid: ends 24/p_max, 24/p_min; linear', np.r_[f[0] - 24 / 20, f[-1] - 24 / 2.2,
      np.diff(f, 2)], 1e-12, p_scalars(['f0', 'f_end', 'n'], [1.2, 24 / 2.2, 200], [f[0], f[-1], len(f)], 1e-3))

jd = np.array([10.0, 10.125, 10.25, 10.5, 10.75, 11.0, 11.6])
exp_ph = np.array([0, .125, .25, .5, .75, 0, .6])
got = fourier.phase_fold(jd, 24.0)
check(G, 'phase_fold: P=24 h, epoch=first point', got - exp_ph, 1e-12, p_xy(jd, exp_ph, got, 'jd', 'phase'))

t = np.linspace(0, 1, 9); ph0 = np.array([[0.0], [0.3]])
got = fourier.rotation_phase(t, 12.0, ph0)
exp_rp = np.vstack([(t * 2) % 1, (t * 2 + .3) % 1])
check(G, 'rotation_phase: (t mod P)/P + phase0', got - exp_rp, 1e-12,
      p_xy(np.r_[t, t], exp_rp.ravel(), got.ravel(), 't (d)', 'phase'))

got = alias_mass.proxy_phase_offsets(4)[:, 0]
check(G, 'proxy_phase_offsets(4) = 0,1/4,1/2,3/4', got - [0, .25, .5, .75], 0,
      p_scalars(['m0', 'm1', 'm2', 'm3'], [0, .25, .5, .75], got, 1e-3))

o = falc.trial_phase_offsets(7, 20000)[:, 0]
ks = stats.kstest(o, 'uniform').pvalue
o2 = falc.trial_phase_offsets(7, 20000)[:, 0]
check(G, 'trial_phase_offsets: U(0,1), reproducible', np.r_[np.max(np.abs(o - o2)), float(ks < 1e-3)], 0,
      p_hist(o, lambda x: np.ones_like(x), 'offset', (0, 1)), f'KS p={ks:.2f}')

c = np.array([0.5, 0.3, -0.1, 0.05, 0.2, 0, 0, 0.01, -0.02])
phi = np.linspace(0, 1, 101)
got = fourier.fourier_mags(phi, c, 4)
check(G, 'fourier_mags vs closed form', got - mags(phi, c), 1e-12, p_line(phi, mags(phi, c), got, 'phase', 'mag'))

# fit_fourier: noiseless recovery, ptp of a pure sinusoid, injected night offsets
phi = rng.uniform(0, 1, 400)
ff = fourier.fit_fourier(phi, mags(phi, c), 4)
check(G, 'fit_fourier: noiseless coeffs recovered', ff.coeffs - c, 1e-10, p_scalars(
      ['a0', 'a1', 'b1', 'a2', 'b2', 'a3', 'b3', 'a4', 'b4'], c, ff.coeffs, 1e-3))
ff1 = fourier.fit_fourier(phi, 0.25 * np.cos(2 * np.pi * phi), 4)
check(G, 'fit_fourier: amplitude of 0.25 cos = 0.5 ptp', ff1.amplitude - 0.5, 1e-5,
      p_scalars(['ptp'], [0.5], [ff1.amplitude], 1e-3))
jdn = np.r_[np.linspace(0, .3, 200), np.linspace(1, 1.3, 120), np.linspace(2, 2.3, 80)]
phn = fourier.phase_fold(jdn, 5.0)
zp = np.r_[np.zeros(200), np.full(120, 0.10), np.full(80, -0.05)]
ffn = fourier.fit_fourier(phn, mags(phn, c) + zp, 4, jd=jdn)
check(G, 'fit_fourier: night offsets 0, +0.10, -0.05', np.r_[ffn.night_offsets - [0, .1, -.05], ffn.coeffs - c],
      1e-9, p_scalars(['night0 (ref)', 'night1', 'night2'], [0, .1, -.05], ffn.night_offsets, 1e-3))
# weighting: WLS with 1/sigma^2 = explicit normal equations
s = rng.uniform(0.005, 0.05, 400); y = mags(phi, c) + rng.normal(0, s)
A = fourier.fourier_design(phi, 4); Wm = np.diag(1 / s ** 2)
ref = np.linalg.solve(A.T @ Wm @ A, A.T @ Wm @ y)
ffw = fourier.fit_fourier(phi, y, 4, sigma=s)
check(G, 'fit_fourier: weights 1/sigma^2 (normal eqs)', ffw.coeffs - ref, 1e-10, p_id(ref, ffw.coeffs))
check(G, 'fit_sigma: None on missing/zero errors', [fourier.fit_sigma([.1, np.nan]) is not None,
      fourier.fit_sigma([.1, 0]) is not None, fourier.fit_sigma([.1, .2]) is None], 0,
      p_scalars(['nan', 'zero', 'ok'], [0, 0, 1], [fourier.fit_sigma([.1, np.nan]) is not None,
                fourier.fit_sigma([.1, 0]) is not None, fourier.fit_sigma([.1, .2]) is not None], .1))

# range_operator / range_rss against brute-force lstsq
th = np.sort(rng.uniform(0, 8, 12)); td = th / 24
fr = np.linspace(1.2, 10.9, 120)
U = falc.range_operator(td, fr)
orth = max(np.max(np.abs(U[:, :, i] @ U[:, :, i].T - np.eye(5))) for i in range(len(fr)))
check(G, 'range_operator: U^T U = I (5x5) at every f', orth, 1e-12,
      p_line(fr, np.zeros_like(fr), [np.max(np.abs(U[:, :, i] @ U[:, :, i].T - np.eye(5))) for i in range(len(fr))],
             'f (c/d)', '|U^T U - I|max'))
Y = rng.normal(0, .1, (3, 12))
R = falc.range_rss(U, Y)
Rb = np.array([[rss_brute(td, Y[r], fi) for fi in fr] for r in range(3)])
check(G, 'range_rss == lstsq RSS (3 rows x 120 f)', R - Rb, 1e-12, p_line(fr, Rb[0], R[0], 'f (c/d)', 'RSS row 0'))
U4 = falc.range_operator(td[:4], fr)
rk = np.array([(np.linalg.norm(U4[:, :, i], axis=1) > .5).sum() for i in range(len(fr))])
check(G, 'range_operator: N=4 -> rank 4 kept, rest zeroed', rk - 4, 0,
      p_line(fr, np.full(len(fr), 4), rk, 'f (c/d)', 'kept columns'))
f0 = fr[40]; y0 = 0.3 * np.cos(2 * np.pi * f0 * td) + 0.1 * np.sin(4 * np.pi * f0 * td)
R0 = falc.range_rss(U, y0[None])[0]
check(G, 'range_rss: exact 2-harmonic at f0 -> RSS(f0)=0', R0[40], 1e-14,
      lambda ax: (ax.semilogy(fr, np.maximum(R0, 1e-18), color='C0'), ax.axvline(f0, color=EXP, ls='--'),
                  ax.set_xlabel('f (c/d)'), ax.set_ylabel('RSS')))
try:
    falc.range_rss(U.astype(np.float32), Y); raised = 0
except TypeError:
    raised = 1
check(G, 'range_rss: float32 basis raises TypeError', 1 - raised, 0, p_scalars(['raised'], [1], [raised], .1))

P = np.array([5.0]); fw = np.linspace(4, 6, 2001)
W = falc.correct_window(P, fw)[0]
inside = np.abs(24 / fw - 5) / 5 < TOL
check(G, 'correct_window: |24/f - P|/P < TOL_FRAC', (W != inside).sum(), 0,
      lambda ax: (ax.plot(fw, W, color='C0', lw=3, label='computed'),
                  ax.axvline(24 / 5.25, color=EXP, ls='--'), ax.axvline(24 / 4.75, color=EXP, ls='--', label='24/(P(1±tol))'),
                  ax.set_xlabel('f (c/d)'), ax.set_ylabel('in window'), ax.legend(fontsize=6)))

cads = cad.anchored_mingap_cadences(10, 4000, TB, GAP, np.random.default_rng(1))
viol = np.r_[cads[:, 0], cads[:, -1] - TB, np.minimum(np.diff(cads, axis=1).min() - GAP + 1e-12, 0)]
check(G, 'anchored_mingap: t1=0, tN=T, gaps>=min', viol, 1e-12, p_cad(cads[:12], 'cadence'))
c3 = cad.anchored_mingap_cadences(3, 20000, TB, GAP, np.random.default_rng(2))[:, 1]
ks = stats.kstest(c3, 'uniform', args=(GAP, TB - 2 * GAP)).pvalue
check(G, 'anchored_mingap N=3: t2 ~ U(gap, T-gap)', float(ks < 1e-3), 0,
      p_hist(c3, lambda x: np.full_like(x, 1 / (TB - 2 * GAP)), 't2 (h)', (0, TB)), f'KS p={ks:.2f}')
try:
    cad.anchored_mingap_cadences(40, 1, TB, GAP, rng); raised = 0
except ValueError:
    raised = 1
check(G, 'anchored_mingap: infeasible N raises', 1 - raised, 0, p_scalars(['raised'], [1], [raised], .1))

# posterior_proxies: T -> inf gives uniform p; T -> 0 gives a delta at the RSS minimum
coefs = np.array([[0.0, 0.3, 0.0, 0.1, 0.05, 0, 0, 0, 0]])
th = np.linspace(0, 8, 40); pf = falc.freq_grid()
AM, H = alias_mass.posterior_proxies(th[None], coefs, [5.0], [1e12, 1e-12], n_phi=4)
w_frac = falc.correct_window([5.0], pf)[0].mean()
check(G, 'posterior_proxies T->inf: AM=1-|W|/F, H=log F', [AM[0, 0, 0] - (1 - w_frac), H[0, 0, 0] - np.log(len(pf))],
      1e-6, p_scalars(['AM', 'H'], [1 - w_frac, np.log(len(pf))], [AM[0, 0, 0], H[0, 0, 0]], 1e-2))
check(G, 'posterior_proxies T->0, exact model: AM=0, H=0', [AM[1, 0, 0], H[1, 0, 0]], 1e-6,
      p_scalars(['AM', 'H'], [0, 0], [AM[1, 0, 0], H[1, 0, 0]], 1e-2))
# against an independent brute-force implementation at finite T, 12 random cadences
cads = cad.anchored_mingap_cadences(10, 12, TB, GAP, np.random.default_rng(3))
c2 = np.array([[0, .2, .05, .08, -.04, .02, 0, .01, 0], [0, .1, 0, .12, .03, 0, .01, 0, .02]])
per = [4.1, 6.7]; Ts = [2 * .04 ** 2, 0.02]; M = 4
AMg, Hg = alias_mass.posterior_proxies(cads, c2, per, Ts, n_phi=M)
AMb = np.empty_like(AMg); Hb = np.empty_like(Hg)
u2 = alias_mass.proxy_phase_shifts(c2)              # per-asteroid quadrature shift u_a
for ti, T in enumerate(Ts):
    for ci, tt in enumerate(cads):
        for a in range(2):
            am = h = 0
            for m in range(M):
                ph = ((tt / 24 % (per[a] / 24)) / (per[a] / 24) + m / M + u2[a]) % 1
                r = np.array([rss_brute(tt / 24, mags(ph, c2[a]), fi) for fi in pf])
                lp = -(r - r.min()) / T; p = np.exp(lp); p /= p.sum()
                am += 1 - p[np.abs(24 / pf - per[a]) / per[a] < TOL].sum(); h += -(p * np.log(np.maximum(p, 1e-300))).sum()
            AMb[ti, ci, a], Hb[ti, ci, a] = am / M, h / M
check(G, 'posterior_proxies == brute force (AM)', AMg - AMb, 1e-8, p_id(AMb, AMg, 'brute-force AM', 'posterior_proxies AM'))
check(G, 'posterior_proxies == brute force (H)', Hg - Hb, 1e-6, p_id(Hb, Hg, 'brute-force H', 'posterior_proxies H'))

# falc: FALC (two-harmonic least-squares period search, Harris et al. 1989); A_R is the
# Monte Carlo alias rate. Then the JAX alias-mass loss (alias_mass)
G = 'falc/loss'
print(G)
fine = falc.freq_grid(config.N_FREQ_FINE)
tdense = np.linspace(0, 8, 40) / 24
idx = np.array([150, 300, 450, 600, 777])
Yp = np.stack([0.3 * np.cos(2 * np.pi * fine[i] * tdense) + 0.12 * np.sin(4 * np.pi * fine[i] * tdense + .4)
               for i in idx])[None]
_, best = falc.falc_argmin(Yp, tdense[None])
check(G, 'falc_argmin: noiseless signal on fine grid -> exact index', best[0] - idx, 0,
      p_scalars([f'{fine[i]:.2f}' for i in idx], fine[idx], fine[best[0]], (fine[1] - fine[0]) / 2))


def model(cf):
    return {'coeffs': np.asarray(cf, float), 'n_terms': 4}


obs = np.linspace(0, 8, 40)
mods = [model([0, .3, 0, .1, .05, 0, 0, 0, 0]), model([0, .2, .1, .08, 0, .02, 0, 0, 0])]
out = falc.alias_rate_matrix(mods, [5.0, 3.7], obs[None], 200, 1e-3, [11, 12])
check(G, 'alias_rate: sigma=1e-3, dense N=40 -> A_R = 0', out['alias_rate'][0], 0,
      p_scalars(['P=5.0', 'P=3.7'], [0, 0], out['alias_rate'][0], 1e-3))
# pure 2nd+4th harmonics at P=6 h is a 2-harmonic lightcurve at P=3 h: FALC must report half period
hp = falc.alias_rate_matrix([model([0, 0, 0, .3, 0, 0, 0, .1, .05])], [6.0], obs[None], 200, 1e-3, [5])
check(G, 'alias_rate: only k=2,4 at P=6 h -> 100% half-period', [hp['halfperiod'][0, 0] - 200, hp['alias_rate'][0, 0] - 1],
      0, p_scalars(['halfperiod/n', 'A_R'], [1, 1], [hp['halfperiod'][0, 0] / 200, hp['alias_rate'][0, 0]], 1e-3))
big = falc.alias_rate_matrix(mods, [5.0, 3.7], cads[:5], 300, 0.04, [11, 12])
tot = big['correct'] + big['1day'] + big['halfperiod'] + big['other'] - 300
arc = big['alias_rate'] - (300 - big['correct']) / 300
check(G, 'alias_rate: counts sum to n_trials; A_R=1-correct/n', np.r_[tot.ravel(), arc.ravel()], 1e-12,
      p_id(1 - big['correct'] / 300, big['alias_rate'], '1 - correct/n', 'alias_rate'))
# noise -> infinity: the recovered frequency is the argmin of pure noise; A_R -> 1 - P(window)
pure = falc.alias_rate_matrix(mods[:1], [5.0], obs[None], 2000, 100.0, [3])
_, bn = falc.falc_argmin(np.random.default_rng(3).normal(0, 100, (1, 2000, 40)), (obs / 24)[None])
exp_ar = 1 - np.mean(np.abs(24 / fine[bn[0]] - 5) / 5 < TOL)
check(G, 'alias_rate: sigma >> A -> A_R = noise-only miss rate', pure['alias_rate'][0, 0] - exp_ar, 0.03,
      p_scalars(['A_R'], [exp_ar], [pure['alias_rate'][0, 0]], 0.03), 'binomial, n=2000')
single = falc.alias_rate_model(mods[1], 3.7, cads[0], 300, 0.04, 12)
check(G, 'alias_rate_model == matrix row (one estimator)', single['alias_rate'] - big['alias_rate'][0, 1], 0,
      p_scalars(['model', 'matrix'], [big['alias_rate'][0, 1]] * 2, [single['alias_rate'], big['alias_rate'][0, 1]], 1e-3))

# JAX alias-mass loss == independent brute force (M = 16 phases, n_freqs = 60)
nf = 60; pf60 = falc.freq_grid(nf); Tstar = 2 * .04 ** 2
fn = alias_mass.make_alias_mass_loss_fn(mods, [5.0, 3.7], sigma=.04, n_freqs=nf)
Mph = config.N_PHI
got_l, exp_l = [], []
for tt in cads[:6]:
    got_l.append(float(fn.loss(np.asarray(tt, float))))
    got_g = float(fn(np.asarray(tt, float))[0])
    am = 0
    for a, (m_, P_) in enumerate(zip(mods, [5.0, 3.7])):
        u_a = alias_mass.proxy_phase_shifts(m_['coeffs'])[0]
        for m in range(Mph):
            ph = ((tt / 24 % (P_ / 24)) / (P_ / 24) + m / Mph + u_a) % 1
            r = np.array([rss_brute(tt / 24, mags(ph, m_['coeffs']), fi) for fi in pf60])
            p = np.exp(-(r - r.min()) / Tstar); p /= p.sum()
            am += 1 - p[np.abs(24 / pf60 - P_) / P_ < TOL].sum()
    exp_l.append(am / (2 * Mph))
check(G, 'alias-mass loss (JAX, fp32 V) == brute force', np.array(got_l) - exp_l, 1e-4,
      p_id(exp_l, got_l, 'brute-force AM', 'make_alias_mass_loss_fn.loss'))

pt = np.array([cad._project_times(rng.uniform(-1, 9, 12) * s_) for s_ in np.linspace(.2, 1.5, 300)])
viol = np.r_[pt[:, 0], pt[:, -1] - TB, np.minimum(np.diff(pt, axis=1).min() - GAP + 1e-9, 0)]
idem = np.max(np.abs(np.array([cad._project_times(x) for x in pt]) - pt))
check(G, '_project_times: anchored, gaps>=min, idempotent', np.r_[viol, idem], 1e-9, p_cad(pt[::25], 'projected'))
check(G, "_stable_hash('abc') = md5(\"'abc'\")[:8] = 0xe41225f8", cval._stable_hash('abc') - 0xe41225f8, 0,
      p_scalars(['md5[:8]'], [0xe41225f8], [cval._stable_hash('abc')], 1))

# cadences
G = 'cadences'
print(G)
n = 8; k = np.arange(n)
known = {
    'chebyshev': TB / 2 * (1 - np.cos(np.pi * k / (n - 1))),
    'log': TB * np.log(1 + (np.e - 1) * k / (n - 1)),
    'geometric': np.r_[0, np.cumsum(1.5 ** np.arange(n - 1))] / (1.5 ** np.arange(n - 1)).sum() * TB,
    'harmonic': np.r_[0, np.cumsum(1 / np.arange(1, n))] / (1 / np.arange(1, n)).sum() * TB,
    'fibonacci': np.r_[0, np.cumsum([1, 1, 2, 3, 5, 8, 13])] / 33 * TB,
    'prime': np.r_[0, np.cumsum([2, 3, 5, 7, 11, 13, 17])] / 58 * TB,
}
for nm, kv in known.items():
    got = getattr(cad, f'make_{nm}')(n)
    raw_ok = np.diff(kv).min() >= GAP
    exp_v = kv if raw_ok else cad._enforce_min_gap(kv)
    check(G, f'make_{nm}(8) closed form' + ('' if raw_ok else ' + gap floor'), got - exp_v, 1e-12,
          p_xy(k, exp_v, got, 'i', 't_i (h)'))
allc = {nm[5:]: getattr(cad, nm)(N) for nm in dir(cad) if nm.startswith('make_') for N in (8, 12, 20)}
bad = []
for nm in [x for x in dir(cad) if x.startswith('make_')]:
    for N in (6, 8, 12, 20, 30):
        t_ = getattr(cad, nm)(N)
        bad.append(max(0, GAP - np.diff(t_).min() - 1e-12) + max(0, -t_.min()) + max(0, t_.max() - TB) + abs(len(t_) - N))
check(G, 'every make_*: N points in [0,T], gaps>=15 min', bad, 1e-12,
      p_cad([getattr(cad, nm)(12) for nm in dir(cad) if nm.startswith('make_')], 'archetype (N=12)'))
comp = np.sort(rng.uniform(0, 8, 10)); comp = cad.anchored_mingap_cadences(10, 1, TB, GAP, rng)[0]
check(G, '_enforce_min_gap: no-op on compliant; linspace if infeasible',
      np.r_[cad._enforce_min_gap(comp) - comp, cad._enforce_min_gap(np.zeros(40)) - np.linspace(0, TB, 40)], 1e-12,
      p_xy(np.arange(10), comp, cad._enforce_min_gap(comp), 'i', 't (h)'))

# calibration
G = 'calibration'
print(G)
Ns = np.arange(6, 25)
got = np.array([cal.abs_T(cal.tau_star(N), N) for N in Ns])
check(G, 'abs_T(tau*(N), N) = 2 sigma^2 for all N', got - 2 * .04 ** 2, 1e-15, p_xy(Ns, np.full(len(Ns), 2 * .04 ** 2), got, 'N', 'T'))
check(G, 'tau_star(12) = 2/7; tau_grid contains tau*', [cal.tau_star(12) - 2 / 7, float(not np.isclose(cal.tau_grid(12), 2 / 7).any())],
      1e-15, p_scalars(['tau*(12)'], [2 / 7], [cal.tau_star(12)], 1e-3))

# folds: DISCO (k-sample energy test), Holm correction
G = 'disco/folds'
print(G)


def disco_brute(groups, alpha=1.0):
    g = lambda A, B: np.mean(np.abs(A[:, None] - B[None, :]) ** alpha)
    allx = np.concatenate(groups); N, K = len(allx), len(groups)
    Wb = sum(len(x) / 2 * g(x, x) for x in groups)
    Sb = N / 2 * g(allx, allx) - Wb
    return (Sb / (K - 1)) / (Wb / (N - K)), Sb, Wb


def disco_groups(groups, **kw):
    """folds.disco on one sample per group."""
    return fo.disco(np.concatenate(groups), np.repeat(np.arange(len(groups)), [len(g) for g in groups]), **kw)


grs = [rng.normal(0, 1, 15), rng.normal(.5, 1, 20), rng.normal(0, 2, 12)]
res = disco_groups(grs, n_perm=199)
Fb, Sb, Wb = disco_brute(grs)
check(G, 'DISCO F, S, W == brute-force definition', [res['F'] - Fb, res['S'] - Sb, res['W'] - Wb], 1e-10,
      p_scalars(['F', 'S', 'W'], [Fb, Sb, Wb], [res['F'], res['S'], res['W']], 1e-3))
sep = disco_groups([rng.normal(0, 1, 20), rng.normal(10, 1, 20)], n_perm=199)
check(G, 'DISCO: separated groups -> p = 1/(n_perm+1)', sep['p'] - 1 / 200, 1e-12,
      p_scalars(['p'], [1 / 200], [sep['p']], 1e-3))
pn = [disco_groups([r_.normal(0, 1, 15), r_.normal(0, 1, 15)], n_perm=99, seed=i)['p']
      for i, r_ in enumerate(np.random.default_rng(i) for i in range(200))]
ksp = stats.kstest(pn, 'uniform').pvalue
check(G, 'DISCO: null p-values ~ U(0,1) (200 sims)', float(ksp < 1e-3), 0,
      p_hist(pn, lambda x: np.ones_like(x), 'p under H0', (0, 1)), f'KS p={ksp:.2f}')
ph_ = np.array([.01, .04, .03, .005])
got = fo._holm(ph_)
check(G, 'Holm: [.01,.04,.03,.005] -> [.03,.06,.06,.02]', got - [.03, .06, .06, .02], 1e-12,
      p_scalars(['.01', '.04', '.03', '.005'], [.03, .06, .06, .02], got, 1e-3))
recs = [types.SimpleNamespace(period=p_) for p_ in rng.uniform(2.2, 8, 103)]
lab = fo.assign(recs, 5, 42)
cnt = []
for st in (True, False):
    m_ = np.array([(r.period < 4.4) == st for r in recs])
    cnt.append(np.ptp(np.bincount(lab[m_], minlength=5)))
check(G, 'folds.assign: per-stratum fold sizes differ by <=1', np.maximum(np.array(cnt) - 1, 0), 0,
      lambda ax: (ax.bar(np.arange(5) - .2, np.bincount(lab[[r.period < 4.4 for r in recs]], minlength=5), .4, label='P<4.4'),
                  ax.bar(np.arange(5) + .2, np.bincount(lab[[r.period >= 4.4 for r in recs]], minlength=5), .4, label='P>=4.4'),
                  ax.set_xlabel('fold'), ax.set_ylabel('n'), ax.legend(fontsize=6)))

# heldout bootstrap
G = 'heldout'
print(G)
cA = rng.uniform(0, 1, 30); Wc = np.repeat(cA[:, None], 4, 1); fold = np.arange(30) % 5
means, idx = ho.two_level_draws(Wc, fold, 500, np.random.default_rng(0))
check(G, 'two_level_draws: constant reps -> plain bootstrap', means - cA[idx].mean(1), 1e-12,
      p_id(cA[idx].mean(1), means, 'asteroid bootstrap', 'two-level'))
Wr = rng.normal(.3, .05, (300, 5)); fr_ = np.arange(300) % 5
mr, _ = ho.two_level_draws(Wr, fr_, 2000, np.random.default_rng(1))
# independent: var of mean = var(asteroid) / A with asteroid value = mean of R resampled reps
# law of total variance: asteroid resampling + replicate picks shared by every asteroid in a fold
S_f = np.stack([Wr[fr_ == q].sum(0) for q in range(5)])          # (fold, rep)
se_exp = np.sqrt((Wr.mean(1).var() + Wr.var(1).mean() / 5) / 300 + S_f.var(1).sum() / (5 * 300 ** 2))
check(G, 'two_level_draws: SE = total-variance formula', [abs(mr.std() / se_exp - 1)], 0.06,
      p_scalars(['SE'], [se_exp], [mr.std()], .06 * se_exp), 'MC, 2000 draws')

# signal_limit
G = 'signal_limit'
print(G)
sg = 2.0 ** np.arange(-9, -0.5, .5)
truth = [(8, 'uniform', 'all', .1, .9, -4.0, .5), (12, 'log', 'all', .05, .7, -3.0, .9)]
rows = []
for n_, cad_, band_, a_, b_, s0_, w_ in truth:
    yv = a_ + (b_ - a_) / (1 + np.exp(-(np.log2(sg) - s0_) / w_))
    rows += [dict(n_obs=n_, cadence=cad_, band=band_, sigma=s_, alias_rate=v_) for s_, v_ in zip(sg, yv)]
bp = sl.fit_breakpoint(pd.DataFrame(rows)).set_index(['n_obs', 'cadence'])
e_, g_ = [], []
for n_, cad_, _, a_, b_, s0_, w_ in truth:
    r_ = bp.loc[(n_, cad_)]
    e_ += [a_, b_, s0_, w_, 2 ** (s0_ - w_ * np.log(9))]
    g_ += [r_.floor, r_.ceiling, r_.log2_sigma_mid, r_.width, r_.sigma_10]
check(G, 'fit_breakpoint: noiseless logistic params', np.array(g_) - e_, 1e-5,
      p_scalars(['a', 'b', 's0', 'w', 'σ10'] * 2, e_, g_, 1e-3))
Ct = np.array([[0, .3, .4, .1, 0, 0, 0, .05, .12]])
check(G, '_harmonic_amps = hypot(a_k, b_k)', sl._harmonic_amps(Ct)[0] - [.5, .1, 0, .13], 1e-12,
      p_scalars(['A1', 'A2', 'A3', 'A4'], [.5, .1, 0, .13], sl._harmonic_amps(Ct)[0], 1e-3))
# _a4_fit: known A1, A4 recovered; z-scores ~ N(0,1); p_A4 ~ U(0,1) with no 4th harmonic
jd4 = np.r_[np.linspace(0, .3, 150), np.linspace(1, 1.3, 150)]; P4 = 5.0
ph4 = (jd4 % (P4 / 24)) / (P4 / 24)
z1, pA4, rec_ = [], [], []
for i in range(300):
    r_ = np.random.default_rng(1000 + i)
    a4 = .03 if i < 150 else 0.0
    yv = .2 * np.cos(2 * np.pi * ph4) + .05 * np.sin(4 * np.pi * ph4) + a4 * np.cos(8 * np.pi * ph4) \
         + np.where(jd4 > .5, .07, 0) + r_.normal(0, .01, len(jd4))
    o_ = sl._a4_fit(jd4, yv, np.full(len(jd4), .01), P4)
    z1.append((o_['A1'] - .2) / o_['A1_err'])
    if i < 150: rec_.append((o_['A4'], o_['A4_err']))
    else: pA4.append(o_['p_A4'])
rec_ = np.array(rec_)
check(G, '_a4_fit: A4=0.03 recovered (mean of 150)', rec_[:, 0].mean() - .03, 3 * rec_[:, 1].mean() / np.sqrt(150),
      p_hist(rec_[:, 0], stats.norm(.03, rec_[:, 1].mean()).pdf, 'A4 fit'))
check(G, '_a4_fit: (A1-truth)/A1_err ~ N(0,1)', [abs(np.std(z1) - 1), abs(np.mean(z1))], 0.15,
      p_hist(z1, stats.norm().pdf, 'z_A1', (-4, 4)), f'sd={np.std(z1):.2f}')
ksa = stats.kstest(pA4, 'uniform').pvalue
check(G, '_a4_fit: p_A4 ~ U(0,1) when A4=0', float(ksa < 1e-3), 0,
      p_hist(pA4, lambda x: np.ones_like(x), 'p_A4 under H0', (0, 1)), f'KS p={ksa:.2f}')

# benchmark helpers
G = 'benchmark'
print(G)
iso = bm._isotonic([1, 3, 2, 4, 0])
check(G, '_isotonic([1,3,2,4,0]) PAV', iso - [1, 2.25, 2.25, 2.25, 2.25], 1e-12, p_xy(np.arange(5), [1, 2.25, 2.25, 2.25, 2.25], iso, 'i', 'fit'))
par = bm._parity(np.array([1, 2, 4]), np.array([.1, .2, .4]), .3)
check(G, '_parity: log-linear crossing = 2*sqrt(2)', par - 2 * np.sqrt(2), 1e-12,
      p_scalars(['k*'], [2 * np.sqrt(2)], [par], 1e-3))
check(G, 'mc_budget_grid(1,8)=[1,2,4,8]; (2,4)=[1,2,3,4]',
      [bm.mc_budget_grid(1, 8) != [1, 2, 4, 8], bm.mc_budget_grid(2, 4) != [1, 2, 3, 4]], 0,
      p_scalars(['1', '2', '4', '8'], [1, 2, 4, 8], bm.mc_budget_grid(1, 8), .1))
sc_ = np.array([.3, .1, .2, .4]); rs = np.array([.5, .2, .1, .9])
check(G, 'regret_top: picks {1,2} vs {2,1} -> 0; worst -> +0.55',
      [bm.regret_top(sc_, rs, rs, 2), bm.regret_top(-rs, rs, rs, 2) - .55], 1e-12,
      p_scalars(['same pick', 'worst pick'], [0, .55], [bm.regret_top(sc_, rs, rs, 2), bm.regret_top(-rs, rs, rs, 2)], 1e-3))

# quality gates / ALCDEF I/O
G = 'gates/alcdef'
print(G)


def mkrec(jd_, period, amp=None):
    r_ = alcdef.ALCDEFRecord(); r_.period = period; r_.amplitude = amp
    r_.data = pd.DataFrame({'jd': jd_, 'mag': np.zeros(len(jd_)), 'magerr': np.full(len(jd_), .01)})
    return r_


Pq = 6.0; full = np.arange(0, Pq / 24, 1 / 1440)                  # every minute of one period
half = full[full < Pq / 48]
cov = [gates._coverage(mkrec(full, Pq)), gates._coverage(mkrec(half, Pq))]
check(G, '_coverage: full period 1.0, half 0.5', np.array(cov) - [1, .5], 1e-12,
      p_scalars(['full', 'half'], [1, .5], cov, 1e-3))
r10 = mkrec(np.linspace(0, 10, 200), 24.0)
ok, msg = gates.gate_points_per_period(r10, 20.0)
ok2, _ = gates.gate_points_per_period(r10, 20.1)
check(G, 'gate_points_per_period: 20/cycle passes min 20, fails 20.1', [not ok, ok2], 0,
      p_scalars(['pts/cycle'], [20], [200 * 1 / 10], .1), msg)
check(G, 'gate_n_points: 149 fails, 150 passes at min 150',
      [gates.gate_n_points(mkrec(np.arange(149.), 5), 150)[0], not gates.gate_n_points(mkrec(np.arange(150.), 5), 150)[0]], 0,
      p_scalars(['149', '150'], [0, 1], [gates.gate_n_points(mkrec(np.arange(149.), 5), 150)[0],
                                          gates.gate_n_points(mkrec(np.arange(150.), 5), 150)[0]], .1))
ffq = types.SimpleNamespace(amplitude=0.5, rms=0.1)
ga = [gates.gate_amplitude_consistency(mkrec(full, Pq, a_), ffq, 2.0)[0] for a_ in (0.24, 0.26, 0.99, 1.01)]
check(G, 'gate_amplitude: ratio in [1/2, 2] passes', np.array(ga) != [False, True, True, False], 0,
      p_scalars(['fit/0.24', 'fit/0.26', 'fit/0.99', 'fit/1.01'], [0, 1, 1, 0], ga, .1))
jb = np.array([0.0, 0.5 / 96, 1.01 / 96, 1.5 / 96, 10.0])            # 15-min slots 0,0,1,1, far
check(G, '_bin15_count: [slot0,slot0,slot1,slot1,far] = 3', alcdef._bin15_count(jb) - 3, 0,
      p_scalars(['bins'], [3], [alcdef._bin15_count(jb)], .1))
blk = ['STARTMETADATA', 'OBJECTNUMBER=433', 'OBJECTNAME=Eros', 'PHASE=12.5', 'MPCCODE=G96',
       'DIFFERMAGS=TRUE', 'ENDMETADATA', 'DATA=2459000.5|14.10|0.01', 'DATA=2459000.6,14.20,0.02',
       'DATA=bad|x|y', 'DATA=2459000.7|14.30']
pr = alcdef._parse_block(blk)
expv = [2459000.5, 2459000.6, 2459000.7, 14.1, 14.2, 14.3, .01, .02]
gotv = list(pr.data.jd) + list(pr.data.mag) + list(pr.data.magerr[:2])
check(G, '_parse_block: metadata + |/, data, bad row skipped',
      np.r_[np.array(gotv) - expv, pr.object_number != '433', pr.phase_angle != 12.5, pr.differmags is not True,
            len(pr.data) != 3, not np.isnan(pr.data.magerr.iloc[2])], 1e-9,
      p_scalars(['jd0', 'jd1', 'jd2'], expv[:3], gotv[:3], 1e-3))

# report
print()
df = pd.DataFrame([{k: v for k, v in c_.items() if k != 'plot'} for c_ in CHECKS])
df.to_csv(OUT / 'kat_results.csv', index=False)
n_fail = int((~df.passed).sum())
print(f'{len(df)} checks, {len(df) - n_fail} pass, {n_fail} fail')

fig, ax = plt.subplots(figsize=(9, 0.22 * len(df) + 1))
yy = np.arange(len(df))[::-1]
r_ = np.clip(df.ratio.replace(0, 1e-16).to_numpy(), 1e-16, 1e3)
ax.barh(yy, r_, color=[GOOD if p_ else BAD for p_ in df.passed], left=0)
ax.axvline(1, color=EXP, ls='--'); ax.set_xscale('log'); ax.set_xlim(1e-16, 1e3)
ax.set_yticks(yy); ax.set_yticklabels([f'{g_}: {n_}' for g_, n_ in zip(df.group, df.name)], fontsize=6)
ax.set_xlabel('worst error / tolerance  (pass < 1; a zero error is drawn at 1e-16)')
ax.set_title(f'known-answer audit: {len(df) - n_fail}/{len(df)} pass', fontsize=10)
fig.tight_layout(); fig.savefig(OUT / 'kat_summary.png', dpi=150)

with PdfPages(OUT / 'kat_report.pdf') as pdf:
    pdf.savefig(fig); plt.close(fig)
    for g_ in df.group.unique():
        cs = [c_ for c_ in CHECKS if c_['group'] == g_]
        nc = 3; nr = int(np.ceil(len(cs) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(11, 3.1 * nr), squeeze=False)
        for a_, c_ in zip(axs.flat, cs):
            try:
                c_['plot'](a_)
            except Exception as e:
                a_.text(.5, .5, f'plot error: {e}', transform=a_.transAxes, ha='center', fontsize=6)
            a_.set_title(c_['name'], fontsize=7)
            a_.text(.02, .97, f"{'PASS' if c_['passed'] else 'FAIL'}  err={c_['err']:.2g} tol={c_['tol']:.2g} {c_['note']}",
                    transform=a_.transAxes, va='top', fontsize=6, color='white',
                    bbox=dict(facecolor=GOOD if c_['passed'] else BAD, lw=0, pad=1.5))
            a_.tick_params(labelsize=6); a_.xaxis.label.set_size(7); a_.yaxis.label.set_size(7)
        for a_ in list(axs.flat)[len(cs):]:
            a_.axis('off')
        fig.suptitle(g_, fontsize=11); fig.tight_layout(rect=(0, 0, 1, .97))
        pdf.savefig(fig); fig.savefig(OUT / f'kat_{g_.replace("/", "_")}.png', dpi=110); plt.close(fig)
print(f'wrote {OUT}/kat_report.pdf, kat_summary.png, kat_results.csv')
sys.exit(1 if n_fail else 0)
