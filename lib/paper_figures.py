"""The paper figures, one function and one PDF each, sized for AAS journals, from current checkpoints.

Colours, markers and names per cadence come from plot_params.CADENCE and are the same
in every figure. MAIN and APPENDIX list the figures; FIG_INPUTS lists the checkpoints
each one reads. A_R is the Monte Carlo alias rate.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MPath
from matplotlib.transforms import Bbox
import matplotlib.transforms as mtransforms
from matplotlib import patheffects as pe
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.ticker import MaxNLocator

import plot_params as pp
from config import cfg, N_OBS_VALUES, NOISE_SIGMA, T_BLOCK, TOL_FRAC

P_MIN, P_MAX = float(cfg.p_min_hr), float(cfg.p_max_hr)
SPLIT        = 2.0 * P_MIN
CAD          = pp.CADENCE
W1, W2       = pp.figsize('apj', 1)[0], pp.figsize('apj', 2)[0]
FS           = 9                                    # smallest text at print scale (AAS: >= 9 pt)
LO, HI       = r'$P<P_\mathrm{split}$', r'$P\geq P_\mathrm{split}$'
AR           = r'\mathcal{A}_\mathrm{R}'                # the paper's symbol for the alias rate
PERIOD_TICKS = [2.2, 3, 4.4, 6, 8, 12, 20]


def style():
    """apply the AAS rcParams and the figure font sizes."""
    pp.set_style('apj')
    plt.rcParams.update({'legend.fontsize': FS, 'axes.titlesize': FS})


TAG_INSET = 6.0                                     # pt from the frame: clears the 4 pt inward ticks


def _tag(ax, s, loc='upper left'):
    """a panel label at a fixed inset from one corner, the same in every figure."""
    x, ha, dx = (0, 'left', TAG_INSET) if 'left' in loc else (1, 'right', -TAG_INSET)
    y, va, dy = (1, 'top', -TAG_INSET) if 'upper' in loc else (0, 'bottom', TAG_INSET)
    return ax.annotate(s, (x, y), xycoords='axes fraction', xytext=(dx, dy), textcoords='offset points',
                       ha=ha, va=va, fontsize=FS)


# a thin white outline keeps a label legible where it has to sit near a line
HALO = [pe.withStroke(linewidth=2.0, foreground='white')]

# offsets (points) _place_labels tries in turn: below right first, then around the point
OFFSETS = ((5, -3, 'left', 'top'), (5, 3, 'left', 'bottom'), (-5, 3, 'right', 'bottom'),
           (-5, -3, 'right', 'top'), (0, 6, 'center', 'bottom'), (0, -6, 'center', 'top'),
           (7, 0, 'left', 'center'), (-7, 0, 'right', 'center'))
# one side per series, so a reader can tell whose label it is
RIGHT = ((7, 0, 'left', 'center'), (5, -3, 'left', 'top'), (5, 3, 'left', 'bottom'),
         (0, -6, 'center', 'top'), (0, 6, 'center', 'bottom'))
LEFT  = ((-7, 0, 'right', 'center'), (-5, 3, 'right', 'bottom'), (-5, -3, 'right', 'top'),
         (0, 6, 'center', 'bottom'), (0, -6, 'center', 'top'))


def _obstacles(ax, r):
    """display-space paths and boxes of what a label must not cover: lines,
    markers, error bars, scatter points and the inward tick marks."""
    out, dpi = [], ax.figure.dpi
    for ln in ax.get_lines():
        if not ln.get_visible():
            continue
        xy = ln.get_transform().transform(np.asarray(ln.get_xydata(), float))
        xy = xy[np.isfinite(xy).all(1)]
        if ln.get_linestyle() not in ('None', '', ' ', 'none') and len(xy) > 1:
            out.append(MPath(xy))
        if ln.get_marker() not in (None, 'None', '', ' ', 'none'):
            h = 0.5 * ln.get_markersize() * dpi / 72
            out += [Bbox.from_extents(x - h, y - h, x + h, y + h) for x, y in xy]
    for c in ax.collections:
        if isinstance(c, LineCollection):
            out += [MPath(c.get_transform().transform(np.asarray(sg, float))) for sg in c.get_segments()
                    if len(sg) > 1]
        elif isinstance(c, PathCollection):
            h = np.sqrt(np.max(c.get_sizes()) if len(c.get_sizes()) else 36.0) * dpi / 72 / 2
            out += [Bbox.from_extents(x - h, y - h, x + h, y + h)
                    for x, y in c.get_offset_transform().transform(c.get_offsets())]
    for axis, horiz in ((ax.xaxis, True), (ax.yaxis, False)):
        for tk in axis._update_ticks():
            for line, first in ((tk.tick1line, True), (tk.tick2line, False)):
                if not line.get_visible() or tk._tickdir == 'out':
                    continue
                L    = line.get_markersize() * dpi / 72
                x, y = line.get_transform().transform(np.asarray(line.get_xydata(), float))[0]
                if horiz:
                    out.append(Bbox.from_extents(x - 1, y if first else y - L, x + 1, y + L if first else y))
                else:
                    out.append(Bbox.from_extents(x if first else x - L, y - 1, x + L if first else x, y + 1))
    return out


def _clear(bb, obstacles, gap=2.0):
    # a label needs a gap of `gap` px, not just no contact, or it reads as touching
    b = Bbox.from_extents(bb.x0 - gap, bb.y0 - gap, bb.x1 + gap, bb.y1 + gap)
    return not any(b.overlaps(o) if isinstance(o, Bbox) else o.intersects_bbox(b, filled=False)
                   for o in obstacles)


def _place_labels(ax, items, offsets=OFFSETS, fontsize=None):
    """annotate each (text, (x, y), colour) at the first offset whose box stays
    inside the axes and clears the data and the labels placed before it (the
    first offset if none does). Call once the layout is final."""
    fig = ax.figure
    fig.canvas.draw()
    r    = fig.canvas.get_renderer()
    obs  = _obstacles(ax, r)
    axbb = ax.get_window_extent(r)
    for text, xy, color in items:
        best = None
        for dx, dy, ha, va in offsets:
            t  = ax.annotate(text, xy, xytext=(dx, dy), textcoords='offset points', ha=ha, va=va,
                             fontsize=fontsize or FS, color=color, path_effects=HALO, annotation_clip=False)
            t.set_in_layout(False)
            bb = t.get_window_extent(r)
            ok = (axbb.x0 <= bb.x0 and bb.x1 <= axbb.x1 and axbb.y0 <= bb.y0 and bb.y1 <= axbb.y1
                  and _clear(bb, obs))
            if ok:
                best = t; break
            t.remove()
        if best is None:
            dx, dy, ha, va = offsets[0]
            best = ax.annotate(text, xy, xytext=(dx, dy), textcoords='offset points', ha=ha, va=va,
                               fontsize=fontsize or FS, color=color, path_effects=HALO)
            best.set_in_layout(False)
        obs.append(best.get_window_extent(r))


def _save(fig, out, name):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f'{name}.pdf')
    return fig


def _times(s):
    return np.array([float(x) for x in str(s).split(',')])


N_MARKERS = ('o', 's', 'D', '^', 'v', 'P', 'X')
N_DASHES  = ('-', (0, (5, 1.5)), (0, (3, 1, 1, 1)), (0, (1, 1)), (0, (6, 2, 1, 2, 1, 2)), '-', '--')


def _n_style(j, n):
    """line style for the j-th of n values of N: viridis colour (monotone in
    lightness) plus a marker and dash pattern, so the lines separate in grayscale
    and for colour-blind readers."""
    # viridis above ~0.55 drops below 3:1 contrast on white
    return dict(color=plt.get_cmap('viridis')(0.55 * j / max(n - 1, 1)),
                marker=N_MARKERS[j % len(N_MARKERS)], ls=N_DASHES[j % len(N_DASHES)])


def _period_axis(ax, labels=True):
    ax.set_xscale('log'); ax.set_xlim(P_MIN, P_MAX)
    ax.set_xticks(PERIOD_TICKS)
    ax.set_xticklabels([f'{t:g}' for t in PERIOD_TICKS] if labels else [])
    ax.xaxis.set_minor_locator(plt.NullLocator())


# corpus construction
def _band(x0, t0, b0, x1, t1, b1):
    cx = 0.5 * (x0 + x1)
    return MPath([(x0, t0), (cx, t0), (cx, t1), (x1, t1), (x1, b1), (cx, b1), (cx, b0), (x0, b0), (x0, t0)],
                 [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO,
                  MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY])


def _drain(x0, top, bot, x1, y1, half):
    """a flow leaving a node's lower part (top..bot at x0) and turning down to (x1, y1)."""
    return MPath([(x0, top), (x1 + half, top), (x1 + half, top), (x1 + half, y1), (x1 - half, y1),
                  (x1 - half, bot), (x1 - half, bot), (x0, bot), (x0, top)],
                 [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO,
                  MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY])


def fig_pipeline(data, out):
    """five-stage Sankey, left to right, node height proportional to sqrt(N). Selection cuts use
    only the LCDB and ALCDEF catalogue fields; the K = 4 Fourier truth fit then
    gives every survivor a model, which the programmatic gates and the visual
    inspection judge. Each rejection drains into its itemised list; the final
    node fans out into the analysed short bin and the P >= 8 h asteroids that are
    not analysed, with the short bin's cross-validation folds. Inset: an excerpt of
    a visual inspection page (red titles: excluded)."""
    d          = Path(data)
    f          = pd.read_csv(d / '00_pipeline_funnel.csv')
    f['stage'] = f.stage.str.strip()
    # sessions are a different unit from the asteroid nodes: they go in the first label
    raw        = f.loc[f.stage == '0_raw_sessions', 'n']
    nodes      = f[f.stage.str.match(r'^\d') & (f.stage != '0_raw_sessions')].reset_index(drop=True)
    meta       = pd.read_parquet(d / '02_filtered_meta.parquet')
    from corpus import bin_label
    lab_      = meta.period_hr.map(bin_label)
    bins       = np.array([int((lab_ == 'short').sum()), int((lab_ != 'short').sum())])
    fold_sizes = np.bincount(list(json.loads((d / '07_folds.json').read_text())['assignment'].values()))
    nice = {'period_range': rf'$P\notin[{P_MIN:g},{P_MAX:g}]$ h', 'n_points': f'< {cfg.min_points} points',
            'quality': r'LCDB $U$ not 3 or 3$-$', 'amplitude_low': f'amplitude < {cfg.min_amplitude:g} mag',
            'period_missing': 'no LCDB period', 'amplitude_missing': 'no amplitude',
            'gate_points_per_period': f'< {cfg.gate_min_pts_per_cycle:g} points per cycle',
            'gate_amplitude_consistency': f'fit vs LCDB amplitude (×{cfg.gate_amp_factor:g})',
            'gate_n_points': f'< {cfg.gate_min_points} points after merging',
            'gate_scatter': f'residual scatter > {cfg.gate_max_scatter_frac:g} × amplitude',
            'gate_phase_coverage': f'phase coverage < {cfg.gate_min_coverage:g}', 'alias': 'alias', 'zero-point': 'zero-point offsets',
            'artifact': 'artifacts', 'slope': 'slope', 'phase': 'phase gaps', 'underdetermined': 'underdetermined'}
    # the truth fit removes nothing; it is its own stage because the gates judge its output
    N   = np.insert(nodes.n.to_numpy(float), 2, nodes.n.iloc[1])
    rej = []
    for i in range(len(nodes) - 1):
        a = f.index[f.stage == nodes.stage[i]][0]; b = f.index[f.stage == nodes.stage[i + 1]][0]
        rej.append(f.iloc[a + 1:b])
    rej.insert(1, None)
    node_name = ['ALCDEF asteroids', 'selected', 'truth models', 'gated', 'final corpus']
    node_note = [f'\n({int(raw.iloc[0]):,}\nsessions)' if len(raw) else '', '', '', '', '']
    step = ['selection cuts\n(catalogue fields only)', '$K=4$ Fourier\ntruth fit',
            'programmatic gates\n(on the fit)', 'visual inspection']

    H         = 0.62 * np.sqrt(N / N[0])
    top       = 0.95
    xs        = np.array([0.05, 0.25, 0.42, 0.60, 0.78])
    nw        = 0.012
    blue, red = pp.TOL_BRIGHT[0], pp.TOL_BRIGHT[1]

    fig, ax = plt.subplots(figsize=(W2, 3.7), layout='constrained')
    ax.set_xlim(-0.07, 1.06); ax.set_ylim(-0.70, 1.16); ax.set_axis_off()
    lists = []
    for i in range(len(N) - 1):
        x0, x1 = xs[i] + nw, xs[i + 1] - nw
        ax.add_patch(PathPatch(_band(x0, top, top - H[i + 1], x1, top, top - H[i + 1]),
                               fc=mcolors.to_rgba(blue, 0.22), lw=0))
        xd = 0.5 * (x0 + x1)
        ax.text(xd, top + 0.035, step[i], ha='center', va='bottom', fontsize=FS, color='0.3',
                style='italic', linespacing=1.15)
        if rej[i] is None:
            continue
        half = max(0.5 * (H[i] - H[i + 1]) * 0.25, 0.004)
        ax.add_patch(PathPatch(_drain(x0, top - H[i + 1], top - H[i], xd, -0.02, half),
                               fc=mcolors.to_rgba(red, 0.18), lw=0))
        sub = rej[i]
        ax.text(xd, -0.05, f'−{int(sub.n.sum()):,}', ha='center', va='top', fontsize=10, color=pp.TEXT_RED)
        # one text per cell, so a row with mathtext keeps the rows of both columns level
        rows = [(ax.text(0, -0.13 - 0.075 * k, nice.get(t, t), ha='right', va='top', fontsize=FS, color='0.2'),
                 ax.text(0, -0.13 - 0.075 * k, f'{int(n):,}', ha='right', va='top', fontsize=FS, color='0.2'))
                for k, (n, t) in enumerate(zip(sub.n, sub.detail))]
        lists.append((xd, rows))
    for i in range(len(N)):
        ax.add_patch(plt.Rectangle((xs[i] - nw, top - H[i]), 2 * nw, H[i], fc=blue, lw=0))
        if i == 0:
            # beside the tall first node, not below it: the first drain leaves from there
            ax.text(xs[0] - nw - 0.01, top - 0.5 * H[0], f'ALCDEF\n{int(N[0]):,}\nasteroids{node_note[0]}',
                    ha='right', va='center', fontsize=FS, linespacing=1.2, multialignment='right')
            continue
        ax.text(xs[i], top - H[i] - 0.025, f'{node_name[i]}\n{int(N[i]):,}{node_note[i]}', ha='center', va='top',
                fontsize=FS, linespacing=1.2, weight='bold' if i == len(N) - 1 else 'normal')
    y    = top
    labs = [f'short bin {bins[0]}\n(analysed, {len(fold_sizes)} folds)', f'$P\\geq 8$ h {bins[1]}\n(not analysed)']
    hb   = H[-1] * bins / bins.sum()
    gap  = 0.09
    # the fan ends far enough right that it only descends past the final node's label
    xb = 0.935
    for k in range(2):
        y1 = top - k * gap - hb[:k].sum()
        ax.add_patch(PathPatch(_band(xs[-1] + nw, y, y - hb[k], xb, y1, y1 - hb[k]),
                               fc=mcolors.to_rgba(blue if k == 0 else '0.6', 0.22), lw=0))
        ax.add_patch(plt.Rectangle((xb, y1 - hb[k]), 0.006, hb[k], fc=blue if k == 0 else '0.6', lw=0))
        ax.text(xb + 0.012, y1 - 0.5 * hb[k], labs[k], ha='left', va='center', fontsize=FS,
                linespacing=1.15, color='0' if k == 0 else '0.35')
        y -= hb[k]
    x_inset = 0.765
    page    = d / '01_inspect_page001.png'
    if page.exists():
        img  = plt.imread(page)
        h, w = img.shape[:2]
        crop = img[int(0.037 * h):int(0.278 * h), int(0.018 * w):int(0.402 * w)]
        ins  = ax.inset_axes([x_inset, -0.64, 0.27, 0.80], transform=ax.transData)
        ins.imshow(crop, interpolation='antialiased')
        ins.set_xticks([]); ins.set_yticks([]); ins.minorticks_off()
        for sp in ins.spines.values():
            sp.set_linewidth(0.6); sp.set_color('0.4')
        ax.text(0.90, -0.655, 'inspection page (excerpt)', ha='center', va='top', fontsize=FS, color='0.3')

    # rejection lists as two right-aligned columns (reason, count), each centred under
    # its drain where it fits, otherwise pushed left of its right-hand neighbour
    fig.canvas.draw()
    r, inv = fig.canvas.get_renderer(), ax.transData.inverted()
    # a stage can reject nothing (a small dry-run corpus): its list is empty
    width  = lambda ts: max((inv.transform((t.get_window_extent(r).x1, 0))[0]
                             - inv.transform((t.get_window_extent(r).x0, 0))[0] for t in ts), default=0.0)
    gap, limit = 0.012, x_inset - 0.015
    for xd, rows in reversed(lists):
        wn, wc = width([a for a, _ in rows]), width([b for _, b in rows])
        right  = min(xd + 0.5 * (wn + gap + wc), limit)
        for name_t, count_t in rows:
            count_t.set_x(right); name_t.set_x(right - wc - gap)
        limit = right - wc - gap - wn - 0.03
    return _save(fig, out, 'fig_pipeline')


def fig_corpus(data, out):
    """the analysed short bin: periods with the P_split = 2P_min line, and amplitudes."""
    d           = Path(data)
    meta        = pd.read_parquet(d / '02_filtered_meta.parquet')
    meta        = meta[(meta.period_hr >= P_MIN) & (meta.period_hr < 8.0)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.2), layout='constrained')
    a.hist(meta.period_hr, bins=np.arange(P_MIN, 8.0 + 0.2, 0.2), color='0.6', lw=0)
    ymax = a.get_ylim()[1] * 1.18; a.set_ylim(0, ymax)
    a.axvline(SPLIT, color='0.2', lw=0.6, ls=':')
    a.annotate(r'$P_\mathrm{split}$', (SPLIT, ymax * 0.97), xytext=(-3, 0), textcoords='offset points',
               ha='right', va='top', rotation=90, fontsize=FS)
    a.set_xlim(P_MIN, 8.0); a.set_xlabel('rotation period (h)'); a.set_ylabel('asteroids')
    a.set_xticks([P_MIN, 3, SPLIT, 6, 8]); a.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'))
    b.hist(meta.amplitude_mag, bins=np.arange(0.2, meta.amplitude_mag.max() + 0.05, 0.05), color='0.6', lw=0)
    b.set_xlim(0.2, None); b.set_xlabel('amplitude (mag)'); b.set_ylabel('asteroids')
    return _save(fig, out, 'fig_corpus')


# mechanism: where the posterior mass goes
MECH_CADENCES = ('uniform', 'log', 'design')
MECH_CLASSES  = (('true', 'true period'), ('half', r'$P/2$'), ('reflected', 'reflection'),
                 ('elsewhere', 'elsewhere'))


def _posteriors(t, coeffs, P, freqs):
    """the alias-mass posterior p(f) proportional to exp(-RSS(f) / 2 sigma^2) of each asteroid's
    noiseless truth model, averaged over the proxy's rotation phases: (n_ast, n_freq)."""
    from falc import range_operator, range_rss
    from alias_mass import proxy_phase_offsets
    jd  = np.asarray(t, float) / 24.0
    U   = range_operator(jd, freqs)
    Pd  = np.asarray(P, float)[None, :, None] / 24.0
    phi = ((jd[None, None, :] % Pd) / Pd + proxy_phase_offsets(coeffs=np.asarray(coeffs, float))[:, :, None]) % 1.0
    c   = np.asarray(coeffs, float); K = (c.shape[1] - 1) // 2
    mag = np.broadcast_to(c[None, :, 0:1], phi.shape).copy()
    for k in range(1, K + 1):
        a = 2 * np.pi * k * phi
        mag += c[None, :, 2 * k - 1:2 * k] * np.cos(a) + c[None, :, 2 * k:2 * k + 1] * np.sin(a)
    M, A, N = mag.shape
    rss = range_rss(U, mag.reshape(-1, N)).reshape(M, A, -1)
    e   = np.exp(-(rss - rss.min(-1, keepdims=True)) / (2.0 * NOISE_SIGMA ** 2))
    return (e / e.sum(-1, keepdims=True)).mean(0)


def reflected_periods(P, n_obs):
    """the trial periods whose first or second harmonic lands on the truth's second
    harmonic reflected about uniform spacing's sampling frequency f_s = (N - 1)/T:
    f = |2f0 - f_s| and 2f = |2f0 - f_s|. (n_ast, 2), NaN outside the search range."""
    fs = 24.0 * (n_obs - 1) / T_BLOCK
    r  = np.abs(2.0 * 24.0 / np.asarray(P, float) - fs)[:, None] / np.array([1.0, 2.0])
    p  = 24.0 / np.where(r > 0, r, np.nan)
    return np.where((p >= P_MIN) & (p <= P_MAX), p, np.nan)


def mechanism_stacks(data, n_obs, freqs):
    """per short-bin asteroid (sorted by period) and cadence, the posterior over
    freqs. Uniform and log are fixed; the design is each asteroid's own fold's
    winners, posteriors averaged over replicates, so every row is held out."""
    from cadences import make_log
    d   = Path(data)
    cf  = pd.read_parquet(d / '07_crossfit_short.parquet')
    h   = cf[(cf.split == 'heldout') & (cf.n_obs == n_obs)]
    ast = h[h.role == 'uniform'].drop_duplicates('object_id').sort_values(['period_hr', 'object_id'])
    ids, P, fold = ast.object_id.astype(str).to_numpy(), ast.period_hr.to_numpy(), ast.fold.to_numpy()
    mod = pd.read_parquet(d / '02_fourier_models.parquet'); mod['object_id'] = mod.object_id.astype(str)
    C   = np.stack([_times(s) for s in mod.set_index('object_id').coeffs.loc[ids]])
    out = {'ids': ids, 'P': P, 'uniform': _posteriors(np.linspace(0.0, T_BLOCK, n_obs), C, P, freqs),
           'log': _posteriors(make_log(n_obs), C, P, freqs), 'design': np.zeros((len(ids), len(freqs)))}
    w = h[(h.role == 'run') & h.winner.fillna(False).astype(bool)]
    for (fo, _), g in w.groupby(['fold', 'rep']):
        m = fold == fo
        out['design'][m] += _posteriors(_times(g.obs_times.iloc[0]), C[m], P[m], freqs)
    out['design'] /= w.rep.nunique()
    out['design_times'] = [_times(g.obs_times.iloc[0]) for _, g in w.groupby(['fold', 'rep'])]
    return out


def mechanism_budget(stacks, n_obs, freqs):
    """per asteroid and cadence, the posterior mass in each class. Classes in order
    of precedence, each a +/- TOL_FRAC window in period: the true period (its
    complement is the alias mass), P/2, the reflection, and the rest."""
    P, Pg = stacks['P'][:, None], 24.0 / np.asarray(freqs)[None, :]
    near  = lambda c: np.abs(Pg - c) / c < TOL_FRAC
    true  = near(P)
    half  = near(P / 2) & ~true
    rp    = reflected_periods(stacks['P'], n_obs)              # NaN branches match nothing
    refl  = (near(rp[:, :1]) | near(rp[:, 1:])) & ~true & ~half
    out = {}
    for k in MECH_CADENCES:
        p = stacks[k]
        m = {'true': (p * true).sum(1), 'half': (p * half).sum(1), 'reflected': (p * refl).sum(1)}
        m['elsewhere'] = 1.0 - m['true'] - m['half'] - m['reflected']
        out[k] = m
    return out


def _window(t, nu):
    """spectral window |sum_k exp(2 pi i nu t_k)|^2 / N^2 at frequencies nu (c/d).

    t: exposure times in h (converted to d)."""
    s = np.exp(2j * np.pi * np.asarray(nu)[:, None] * np.asarray(t, float)[None, :] / 24.0).sum(1)
    return np.abs(s) ** 2 / len(t) ** 2


def fig_mechanism(data, out, n_obs=8, n_obs_alt=12, name='fig_mechanism'):
    """where each cadence's posterior mass goes.

    Top: posterior over trial period (x) for every short-bin asteroid at its true period
    (y), at N = n_obs, one panel per cadence; pixels are coloured by class (true period,
    P/2, reflection through uniform spacing's sampling frequency, elsewhere; legend) and
    darkened by posterior mass. Dotted in the log and design panels: the reflection
    curve, for comparison with uniform. Bottom left: the spectral windows at N = n_obs.
    Bottom right: the mean posterior mass in each class, one bar per cadence at N = n_obs
    and N = n_obs_alt."""
    from falc import freq_grid
    from matplotlib.patches import Patch
    from cadences import make_log
    show = np.linspace(24.0 / P_MAX, 24.0 / P_MIN, 3000)   # finer than freq_grid, for the image only
    S    = mechanism_stacks(data, n_obs, show)
    grid = freq_grid()
    bud  = {n: mechanism_budget(mechanism_stacks(data, n, grid), n, grid) for n in (n_obs, n_obs_alt)}
    P    = S['P']; Pg = 24.0 / show
    c_true, c_half, c_refl = '0.15', '#DD6600', pp.TEXT_RED

    fig = plt.figure(figsize=(W2, 6.3), layout='constrained')
    top, bot = fig.subfigures(2, 1, height_ratios=[1.75, 1.0])
    axes = top.subplots(1, 3, sharey=True)
    # each pixel is coloured by the class its trial period belongs to for that asteroid, with
    # darkness the posterior (log scale, row peak = full colour), so the panels and the bars
    # below read the same way and no guide line has to sit on the data
    # 300 log-spaced trial-period columns; 330 log-spaced rows, each showing the nearest asteroid
    xe   = np.geomspace(P_MIN, P_MAX, 301); xc = np.sqrt(xe[1:] * xe[:-1])
    ye   = np.geomspace(P[0] * 0.99, P[-1] * 1.01, 331); yc = np.sqrt(ye[1:] * ye[:-1])
    nn   = np.abs(np.log(yc[:, None] / P[None, :])).argmin(1)
    has  = np.abs(np.log(yc / P[nn])) < 0.012          # rows with no asteroid within 1.2% stay white
    rgb  = {'true': mcolors.to_rgb(c_true), 'half': mcolors.to_rgb(c_half),
            'reflected': mcolors.to_rgb(c_refl), 'elsewhere': mcolors.to_rgb('0.55')}
    Pr   = P[nn][:, None]; X = xc[None, :]
    near = lambda c: np.abs(X - c) / c < TOL_FRAC
    cls_true = near(Pr); cls_half = near(Pr / 2) & ~cls_true
    rp = reflected_periods(P, n_obs)[nn]
    cls_refl = (near(rp[:, :1]) | near(rp[:, 1:])) & ~cls_true & ~cls_half
    vmin = 1e-2                                        # two decades of the log darkness scale
    for i, (ax, k) in enumerate(zip(axes, MECH_CADENCES)):
        img = np.stack([np.histogram(Pg, xe, weights=row)[0] for row in S[k]])
        img = img / img.max(1, keepdims=True)
        a   = np.clip(np.log10(np.maximum(img[nn], vmin)) / -np.log10(vmin) + 1.0, 0, 1)
        a[~has] = 0.0
        col = np.empty(a.shape + (3,)); col[:] = rgb['elsewhere']
        for m, c in ((cls_true, 'true'), (cls_half, 'half'), (cls_refl, 'reflected')):
            col[m] = rgb[c]
        pic = 1.0 - a[..., None] * (1.0 - col)
        ax.pcolormesh(xe, ye, pic, rasterized=True)
        ax.set_yscale('log'); ax.set_ylim(ye[0], ye[-1])
        _period_axis(ax); ax.set_xlabel('trial period (h)')
        ax.axhline(SPLIT, color='0.5', lw=0.6, ls=(0, (1, 2)))
        if i:
            # where the reflection would be, for comparison with the uniform panel
            for j in range(rp.shape[1]):
                r_ = reflected_periods(P, n_obs)[:, j]
                ax.plot(r_, P, color=c_refl, lw=0.6, ls=(0, (1, 2.5)), alpha=0.6)
        ax.text(0, 1.02, CAD[k]['label'], transform=ax.transAxes, fontsize=10, weight='bold',
                ha='left', va='bottom', color='0.15')
    # 19.5 h: just inside the right edge of the period axis (P_MAX = 20 h)
    axes[0].text(19.5, SPLIT * 1.015, r'$P_\mathrm{split}$', color='0.35', fontsize=FS, ha='right', va='bottom')
    axes[0].set_yticks([2.2, 3, 4.4, 6, 8]); axes[0].set_yticklabels(['2.2', '3', '4.4', '6', '8'])
    axes[0].yaxis.set_minor_locator(plt.NullLocator())
    axes[0].set_ylabel('true period (h)')
    top.legend(handles=[Patch(fc=rgb[c], label=l) for c, l in
                        (('true', 'true period'), ('half', r'$P/2$'), ('reflected', r'reflection through $f_s$'),
                         ('elsewhere', 'elsewhere'))],
               loc='outside upper center', ncol=4, fontsize=FS, frameon=False, handlelength=1.0,
               title=rf'posterior over trial period, $N = {n_obs}$; darker = more mass (log scale, each row scaled to its peak)',
               title_fontsize=FS)

    wx, bx = bot.subplots(1, 2, width_ratios=[1.2, 1.0])
    nu = np.linspace(0.0, 4.0 * 24.0 / P_MIN, 2000)
    fs = 24.0 * (n_obs - 1) / T_BLOCK
    for k in MECH_CADENCES:
        st = CAD[k]
        if k == 'design':
            ws = np.stack([_window(t, nu) for t in S['design_times']])
            lo, hi = np.percentile(ws, [10, 90], axis=0)
            wx.fill_between(nu, lo, hi, color=st['color'], alpha=0.22, lw=0)
            w = ws.mean(0)
        else:
            w = _window(np.linspace(0.0, T_BLOCK, n_obs) if k == 'uniform' else make_log(n_obs), nu)
        wx.plot(nu, w, color=st['color'], lw=0.9, ls=(0, (4, 1.5)) if k == 'log' else '-', label=st['label'])
    wx.text(fs, 1.04, rf'$f_s = {fs:.0f}$ c/d', fontsize=FS, color='0.2', ha='center', va='bottom')
    wx.text(2 * fs, 1.04, r'$2f_s$', fontsize=FS, color='0.2', ha='center', va='bottom')
    wx.set_xlim(0, nu[-1]); wx.set_ylim(0, 1.75); wx.set_yticks([0, 0.5, 1])
    wx.set_xlabel(r'frequency $f$ (c/d)'); wx.set_ylabel(r'window $|W(f)|^2$')
    wx.legend(loc='upper center', fontsize=FS, frameon=False, ncol=3, handlelength=1.6, columnspacing=1.0,
              title=rf'$N = {n_obs}$: mean & 10–90% of {len(S["design_times"])} designs', title_fontsize=FS)

    classes = (('true', 'true period', c_true), ('half', r'$P/2$', c_half),
               ('reflected', 'reflection', c_refl), ('elsewhere', 'elsewhere', '0.7'))
    rows, labels = [], []
    for n in (n_obs, n_obs_alt):
        for k in MECH_CADENCES:
            rows.append([bud[n][k][c].mean() for c, _, _ in classes]); labels.append(f'{CAD[k]["label"]}, {n}')
    rows = np.array(rows); y = np.array([0, 1, 2, 3.6, 4.6, 5.6])[::-1]
    left = np.zeros(len(rows))
    for j, (_, lab, col) in enumerate(classes):
        bx.barh(y, rows[:, j], left=left, color=col, height=0.8, label=lab, edgecolor='white', lw=0.4)
        for yi, l0, v in zip(y, left, rows[:, j]):
            if v >= 0.13:                               # narrower segments cannot hold a 9 pt label
                bx.text(l0 + v / 2, yi, f'{v:.2f}', ha='center', va='center', fontsize=FS,
                        color='white' if j in (0, 2) else '0.1', gid=f'background:{mcolors.to_hex(col)}')
        left += rows[:, j]
    bx.set_yticks(y); bx.set_yticklabels(labels, fontsize=FS)
    bx.set_xlim(0, 1); bx.set_xlabel('mean share of posterior mass'); bx.set_ylabel('cadence, $N$')
    bx.tick_params(axis='y', length=0)
    return _save(fig, out, name)


# ranking cost: alias mass against Monte Carlo
def fig_proxy(data, out, n_top=5):
    """ranking random cadences (N = 12, every short-bin asteroid) at a given
    cost: Monte Carlo alias rates with N_trial noise trials per asteroid, and alias
    mass with N_phi rotation phases per asteroid. The cost axis is projection rows
    per cadence (N_trial N_ast or N_phi N_ast), the unit both methods spend. Points:
    every budget run (labelled at powers of two); lines: monotone fits; bands: 95%
    bootstrap intervals of the fits over cadences. Two independent Monte Carlo
    references: A picks, B scores. Left: Spearman rho with reference B; right: top-n_top
    regret, the mean A_R under B of a method's n_top best cadences minus that of
    reference A's n_top best."""
    d   = Path(data)
    cv  = pd.read_csv(d / '06_proxy_vs_mc_curves_N12_short.csv')
    n_ast = int(round(cv.rows.iloc[0] / cv.budget.iloc[0]))
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.6), sharex=True, layout='constrained')
    levers = (('MC', '0.4', 'o', r'Monte Carlo, $N_\mathrm{trial}$ noise trials'),
              ('alias_mass', CAD['design']['color'], '*', r'alias mass, $N_\phi$ rotation phases'))
    above = ((0, 6, 'center', 'bottom'), (-7, 0, 'right', 'center'), (-5, 3, 'right', 'bottom'),
             (5, 3, 'left', 'bottom'))
    below = ((0, -6, 'center', 'top'), (7, 0, 'left', 'center'), (5, -3, 'left', 'top'),
             (-5, -3, 'right', 'top'))
    # alias mass sits above Monte Carlo in rho, so each method labels away from the other;
    # the regret panel shares the cost axis, so the rho labels identify its points too
    prefer, marks = {'MC': below, 'alias_mass': above}, []
    r = f'regret_top{n_top}'
    for i, (ax, col, lab) in enumerate(((axes[0], 'rho', rf'Spearman $\rho$ with reference ${AR}$'),
                                        (axes[1], r, rf'top-{n_top} regret ($\Delta {AR}$)'))):
        for meth, color, mk, legend in levers:
            g   = cv[cv.method == meth].sort_values('rows')
            p2_ = (g.budget & (g.budget - 1)) == 0                       # powers of two carry labels
            ax.fill_between(g.rows, g[f'{col}_lo'], g[f'{col}_hi'], color=color, alpha=0.18, lw=0)
            ax.plot(g.rows, g[f'{col}_fit'], color=color, lw=1.0, drawstyle='steps-post' if i else 'default',
                    label=legend)
            ax.plot(g.rows[~p2_], g[col][~p2_], mk, color=color, ms=2.2, ls='none', clip_on=False)
            ax.plot(g.rows[p2_], g[col][p2_], mk, color=color, ms=7 if mk == '*' else 4, ls='none',
                    clip_on=False)
            if i == 0:
                marks.append(([(f'{b}', (x, y), color) for b, x, y in
                               zip(g.budget[p2_], g.rows[p2_], g[col][p2_])], prefer[meth]))
        ax.set_xscale('log'); ax.set_ylabel(lab)
        # the cheapest budget is one row per asteroid; the axis starts just below it
        ax.set_xlim(100, 1.4 * cv.rows.max())
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'))
    axes[1].axhline(0, color='0.5', lw=0.6)
    axes[0].set_ylim(None, 1.08)                                   # room for the labels above the plateau
    fig.supxlabel(r'projection rows per cadence ($N_\mathrm{trial} N_\mathrm{ast}$ or '
                  rf'$N_\phi N_\mathrm{{ast}}$, $N_\mathrm{{ast}} = {n_ast}$)', fontsize=FS)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside upper center', ncol=2)
    for items, offs in marks:
        _place_labels(axes[0], items, offs)
    return _save(fig, out, 'fig_proxy')


# generalisation: training against held-out A_R
def _split_means(cf, band, n_boot=None, seed=0):
    """per (role, N): training and held-out mean alias rate, and a 95% bootstrap
    interval on held-out minus training paired by asteroid (each asteroid's
    held-out rate against its mean rate in the folds that trained on it), so
    asteroid-to-asteroid difficulty, shared by both, cancels."""
    n_boot = cfg.FIG_N_BOOT if n_boot is None else n_boot
    rng  = np.random.default_rng(seed)
    sub  = cf if band == 'all' else cf[(cf.period_hr < SPLIT) == (band == 'lo')]
    rows = []
    for (role, n), g in sub.groupby(['role', 'n_obs']):
        h      = g[g.split == 'heldout'].groupby('object_id').alias_rate.mean()
        t      = g[g.split == 'train'].groupby('object_id').alias_rate.mean().reindex(h.index)
        dd     = (h - t).dropna().to_numpy()
        db     = dd[rng.integers(0, len(dd), (n_boot, len(dd)))].mean(1)
        lo, hi = np.percentile(db, [2.5, 97.5]) - dd.mean()
        held   = h.mean()
        train  = np.mean([x.alias_rate.mean() for _, x in g[g.split == 'train'].groupby('fold')])
        rows.append(dict(role=role, n_obs=n, train=train, held=held, held_lo=held + lo, held_hi=held + hi,
                         optimism=dd.mean()))
    return pd.DataFrame(rows)


def _design_rows(cf):
    """the cross-validation rows with each replicate's winner as role 'design' and
    the other runs and the selection rows dropped."""
    win = cf.winner.fillna(False).astype(bool)
    keep = (cf.split != 'select') & ((cf.role != 'run') | win)
    out = cf[keep].copy()
    out['role'] = out.role.replace({'run': 'design'})
    return out


def fig_generalization(data, out):
    """training against held-out alias rate (k-fold cross-validation, k = CV_K) for
    every cadence and N. On the diagonal a cadence does as well on asteroids it never saw; the
    design is chosen on the training folds, so its distance above the diagonal is
    the optimism of that choice. The design's held-out rate per asteroid is the mean
    over replicate winners (faint points: each replicate alone). Bars: 95% interval on
    that distance, paired by asteroid. Lines join successive N (largest N lowest)."""
    d          = Path(data)
    cf         = _design_rows(pd.read_parquet(d / '07_crossfit_short.parquet'))
    fig, axes  = plt.subplots(1, 3, figsize=(W2, 2.75), layout='constrained')
    ends       = {}
    for ax, band, lab in zip(axes, ('all', 'lo', 'hi'), ('short bin', LO, HI)):
        s   = _split_means(cf, band)
        rnd = s[s.role.str.startswith('random')]
        ax.plot(rnd.train, rnd.held, '.', color=CAD['random']['color'], ms=3, zorder=1)
        sub = cf if band == 'all' else cf[(cf.period_hr < SPLIT) == (band == 'lo')]
        dr = sub[sub.role == 'design'].groupby(['rep', 'n_obs', 'split']).alias_rate.mean().unstack('split')
        ax.plot(dr.train, dr.heldout, CAD['design']['marker'], mfc='none', mec=CAD['design']['color'],
                mew=0.5, ms=2.4, ls='none', zorder=1)
        for role in ('uniform', 'log', 'design'):
            q = s[s.role == role].sort_values('n_obs'); st = CAD[role]
            ax.errorbar(q.train, q.held, yerr=[q.held - q.held_lo, q.held_hi - q.held], fmt='none',
                        ecolor=st['color'],
                        elinewidth=0.6, capsize=0, alpha=0.7, zorder=2)
            ax.plot(q.train, q.held, marker=st['marker'], color=st['color'], ms=3.5, lw=0.9,
                    label=st['label'], zorder=3)
            if role == 'design':
                ends[ax] = [(rf'$N = {int(qq.n_obs)}$', (qq.train, qq.held), st['color'])
                            for qq in (q.iloc[0], q.iloc[-1])]
        lo_, hi_ = min(s.train.min(), s.held_lo.min()), max(s.train.max(), s.held_hi.max())
        # the largest N sits in the lower-left corner: room there for its label
        lim = [lo_ - 0.16 * (hi_ - lo_), hi_ + 0.05 * (hi_ - lo_)]
        ax.plot(lim, lim, color='0.5', lw=0.6, ls='--', zorder=0)
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal')
        # the same ticks and decimals on both axes of a square panel
        tv  = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(*lim)
        tv  = tv[(tv >= lim[0]) & (tv <= lim[1])]
        dec = max(0, -int(np.floor(np.log10(np.diff(tv).min() * 1.0001))))
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_ticks(tv); axis.set_major_formatter(plt.FuncFormatter(lambda v, _, k=dec: f'{v:.{k}f}'))
        ax.set_xlabel(rf'training ${AR}$')
        _tag(ax, lab, 'upper left')
    axes[0].set_ylabel(rf'held-out ${AR}$')
    h, l = axes[0].get_legend_handles_labels()
    n_rand = cf[cf.role.str.startswith('random')].role.nunique()
    h.append(Line2D([], [], color=CAD['random']['color'], marker='.', ls='none', ms=5))
    l.append(f'random ({n_rand} per $N$)')
    h.append(Line2D([], [], marker=CAD['design']['marker'], mfc='none', mec=CAD['design']['color'], mew=0.5,
                    ms=3, ls='none'))
    l.append('design, one replicate')
    fig.legend(h, l, loc='outside upper center', ncol=5)
    for ax in axes:
        _place_labels(ax, ends[ax], offsets=OFFSETS[3:4] + OFFSETS[:3] + OFFSETS[4:])
    return _save(fig, out, 'fig_generalization')


# trade-off across P_split = 2P_min, and the harmonic-content correlation
def fig_tradeoff(data, out, n_obs_values=None):
    """held-out A_R below against above P_split = 2P_min, per N. Points: the random-cadence
    population, scored on every short-bin asteroid (none was chosen on data), coloured
    by a 2-D Gaussian KDE of their own density in the panel and drawn densest last.
    Line: their Pareto front, which collects the luckiest noise draws and so lies below
    the true front. Uniform and log: the same held-out rows; design: the seed-averaged
    held-out A_R of the cross-validation winners. All share noise seeds per asteroid."""
    from scipy.stats import gaussian_kde
    import heldout as ho
    d   = Path(data)
    per = pd.read_parquet(d / '05_cloud.parquet')
    n_obs_values = tuple(n_obs_values or sorted(per.n_obs.unique()))
    tab = ho.heldout_table(pd.read_parquet(d / '07_crossfit_short.parquet'))
    period = tab.drop_duplicates('object_id').set_index('object_id').period_hr
    br = ho.band_rates(per, period).set_index(['n_obs', 'cadence'])
    n_cloud = int(per.groupby('n_obs').cadence.nunique().min())
    cmap = pp.density_cmap()
    fig, axes = plt.subplots(1, len(n_obs_values), figsize=(W2, 3.15), layout='constrained')
    fig.get_layout_engine().set(wspace=0.06)
    for ax, n in zip(np.atleast_1d(axes), n_obs_values):
        b = br.loc[n]; x, y = b.ar_lo.to_numpy(), b.ar_hi.to_numpy()
        dens = gaussian_kde(np.vstack([x, y]))(np.vstack([x, y]))
        dens = dens / dens.max()
        o = np.argsort(dens)
        sc = ax.scatter(x[o], y[o], c=dens[o], cmap=cmap, vmin=0, vmax=1, s=2.0, lw=0,
                        rasterized=True, zorder=1)
        keep = ho.pareto_front(x, y)
        ax.plot(x[keep], y[keep], color='0.2', lw=0.9, zorder=2)
        t = tab[tab.n_obs == n]
        for k in ('uniform', 'log', 'design'):
            ax.plot(t[t.period_hr < SPLIT][k].mean(), t[t.period_hr >= SPLIT][k].mean(),
                    CAD[k]['marker'], color=CAD[k]['color'], ms=7 if k == 'design' else 6,
                    mec='k' if k == 'design' else CAD[k]['color'], mew=0.7, zorder=4)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
        ax.set_xlabel(rf'held-out ${AR}$, {LO}'); _tag(ax, rf'$N = {n}$', 'upper left')
    np.atleast_1d(axes)[0].set_ylabel(rf'held-out ${AR}$, {HI}')
    cb = fig.colorbar(sc, ax=np.atleast_1d(axes).tolist(), shrink=0.8, pad=0.01, aspect=30)
    cb.set_label('relative density', fontsize=FS); cb.set_ticks([0, 0.5, 1]); cb.ax.tick_params(labelsize=FS)
    fig.legend(handles=[Line2D([], [], color=cmap(0.6), marker='.', ls='none', ms=5,
                               label=f'{n_cloud:,} random cadences'),
                        Line2D([], [], color='0.2', lw=0.9, label='Pareto front')]
               + [Line2D([], [], color=CAD[k]['color'], marker=CAD[k]['marker'], ls='none', ms=6,
                         label=CAD[k]['label']) for k in ('uniform', 'log', 'design')],
               loc='outside upper center', ncol=5)
    return _save(fig, out, 'fig_tradeoff')


def fig_harmonic(data, out, amp_cut=0.4):
    """P/2 rate under uniform against A1^2 - A4^2 (P >= P_split). Filled points
    have a truth-model amplitude >= amp_cut, the level above which Harris et al.
    (2014) find the second harmonic must dominate at low phase angle; the corpus
    has no phase angles, so the split is descriptive. The line is a running median
    over 31 asteroids in A1^2 - A4^2 order."""
    d  = Path(data)
    hm = pd.read_csv(d / '08_harmonic_test.csv'); hm['object_id'] = hm.object_id.astype(str)
    fm = pd.read_parquet(d / '02_fourier_models.parquet'); fm['object_id'] = fm.object_id.astype(str)
    hm = hm.merge(fm[['object_id', 'amplitude']], on='object_id', how='left')
    from scipy.stats import spearmanr
    x = 1e3 * hm.A1sq_minus_A4sq.to_numpy(); y = hm.p2_rate_uniform.to_numpy()
    big = (hm.amplitude >= amp_cut).to_numpy()
    fig, ax = plt.subplots(figsize=(W1, 2.5), layout='constrained')
    ax.plot(x[big], y[big], 'o', color='0.3', ms=3.2, mew=0, ls='none',
            label=rf'$\geq {amp_cut:g}$ mag ({big.sum()})')
    ax.plot(x[~big], y[~big], 'o', mfc='none', mec='0.3', ms=3.2, mew=0.7, ls='none',
            label=rf'$< {amp_cut:g}$ mag ({(~big).sum()})')
    o = np.argsort(x); xs, ys = x[o], y[o]
    k   = 15                                           # half-window: 31 asteroids
    med = np.array([np.median(ys[max(0, i - k):i + k + 1]) for i in range(len(xs))])
    ax.plot(xs, med, color=CAD['design']['color'], lw=1.4, label='running median')
    ax.axvline(0, color='0.5', lw=0.6, ls=':')
    ax.set_xlabel(r'$A_1^2-A_4^2$ ($10^{-3}$ mag$^2$)'); ax.set_ylabel(r'fraction recovered at $P/2$')
    ax.set_ylim(-0.02, 1.0); ax.yaxis.set_major_locator(plt.MultipleLocator(0.2))
    _tag(ax, HI + '\n' + rf'$\rho_s = {spearmanr(x, y)[0]:.2f}$, $n = {len(x)}$', 'upper right')
    # legend in the lower left, which is empty for these data; the pad keeps the box off
    # the inward ticks
    ax.legend(loc='lower left', title='amplitude', alignment='left', handletextpad=0.4,
              borderaxespad=0.8)
    return _save(fig, out, 'fig_harmonic')


# alias-limited against noise-limited
def fig_signal(data, out):
    """alias rate against log2 sigma for each band and N; points are the sweep, lines
    the logistic fit (signal_limit.fit_breakpoint). The flat left part is the
    alias floor no amount of photometric precision removes. Dotted: the sigma the
    design assumes. Each cross-validation winner is scored on its own held-out fold
    only; the design's rate is the mean over replicates."""
    d     = Path(data)
    s     = pd.read_parquet(d / '08_signal_limit_sweep.parquet')
    s     = s[s.random_phase]
    fit   = pd.read_csv(d / '08_signal_limit_fits.csv')
    Ns    = sorted(s.n_obs.unique())
    bands = [f'P<{SPLIT:g}', f'P>={SPLIT:g}']
    fig, axes = plt.subplots(len(Ns), 2, figsize=(W2, 2.0 * len(Ns) + 0.7), sharex=True, sharey=True,
                             layout='constrained')
    axes = np.atleast_2d(axes)
    sg   = np.linspace(np.log2(s.sigma.min()), np.log2(s.sigma.max()), 200)
    for i, n in enumerate(Ns):
        for j, band in enumerate(bands):
            ax = axes[i, j]; g = s[(s.n_obs == n) & (s.band == band)]
            rnd = g[g.cadence.str.startswith('rand')].groupby('sigma').alias_rate
            ax.fill_between(np.log2(rnd.min().index), rnd.quantile(0.1), rnd.quantile(0.9),
                            color=CAD['random']['color'], alpha=0.6, lw=0)
            for k in ('uniform', 'log', 'design'):
                q = g[g.cadence == k].sort_values('sigma'); st = CAD[k]
                ax.plot(np.log2(q.sigma), q.alias_rate, st['marker'], color=st['color'], ms=3, ls='none')
                p  = fit[(fit.n_obs == n) & (fit.cadence == k) & (fit.band == band)].iloc[0]
                yy = p.floor + (p.ceiling - p.floor) / (1 + np.exp(-(sg - p.log2_sigma_mid) / p.width))
                ax.plot(sg, yy, color=st['color'], lw=1.0)
                if k == 'design' and i == len(Ns) - 1 and j == 0:
                    # labelled once, in the bottom-left panel, where these data leave room
                    ax.text(sg[3], p.floor + 0.07, 'alias floor', ha='left', va='bottom', fontsize=FS,
                            color='0.25')
            ax.axvline(np.log2(NOISE_SIGMA), color='0.4', lw=0.6, ls=':')
            ax.set_ylim(0, 1.0)
            _tag(ax, f'{LO if j == 0 else HI}, ' + rf'$N = {n}$', 'upper left')
            if i == len(Ns) - 1:
                ax.set_xlabel(r'$\log_2\,\sigma$  ($\sigma$ in mag)')
            if j == 0:
                ax.set_ylabel(rf'${AR}$')
    for ax in axes[0]:
        # the inverse is called on the whole view, which can reach 0
        t_ = ax.secondary_xaxis('top', functions=(lambda v: 2.0 ** v,
                                                  lambda v: np.log2(np.maximum(v, 1e-12))))
        t_.set_xticks([0.004, 0.01, 0.03, 0.1, 0.3]); t_.set_xticklabels(['0.004', '0.01', '0.03', '0.1', '0.3'])
        t_.minorticks_off(); t_.set_xlabel(r'$\sigma$ (mag)', fontsize=9)
    fig.legend(handles=[Line2D([], [], color=CAD[k]['color'], marker=CAD[k]['marker'], ms=4, lw=1.0,
                               label=CAD[k]['label']) for k in ('uniform', 'log', 'design')]
               + [Patch(fc=CAD['random']['color'], alpha=0.6, label='random, 10–90%'),
                  Line2D([], [], color='0.4', lw=0.6, ls=':', label=rf'$\sigma = {NOISE_SIGMA:g}$ mag')],
               loc='outside upper center', ncol=5)
    return _save(fig, out, 'fig_signal')


# designs
def fig_cadences(data, out, bw=0.25):
    """per N: uniform and log; the recommended cadence (trained on every short-bin
    asteroid, in-sample); the median of the cross-validation winners (times sorted,
    median per position); every fold and replicate winner; and the pooled time density
    of the winners (Gaussian kernel, bw hours, end exposures excluded)."""
    from cadences import make_log
    d   = Path(data)
    cf  = pd.read_parquet(d / '07_crossfit_short.parquet')
    w   = cf[(cf.split == 'heldout') & (cf.role == 'run') & cf.winner.fillna(False).astype(bool)]
    w   = w.drop_duplicates(['n_obs', 'fold', 'rep'])
    rec = pd.read_csv(d / '10_design_short.csv').set_index('n_obs')
    Ns  = sorted(w.n_obs.unique())
    n_f, n_r = w.fold.nunique(), w.rep.nunique()
    fig, axes = plt.subplots(len(Ns), 1, figsize=(W1, 1.05 * len(Ns) + 0.6), sharex=True, layout='constrained')
    grid      = np.linspace(-0.3, T_BLOCK + 0.3, 400)
    for ax, n in zip(np.atleast_1d(axes), Ns):
        wins = np.array([_times(r.obs_times) for r in w[w.n_obs == n].sort_values(['fold', 'rep']).itertuples()])
        med  = np.median(np.sort(wins, axis=1), axis=0)
        kde  = np.exp(-0.5 * ((grid[:, None] - wins[:, 1:-1].ravel()[None]) / bw) ** 2).sum(1)
        ax.fill_between(grid, -1.6, -1.6 + 1.2 * kde / kde.max(), color=CAD['design']['color'], alpha=0.35, lw=0)
        for k, t, yy in (('uniform', np.linspace(0, T_BLOCK, n), 4.9), ('log', make_log(n), 4.3)):
            ax.plot(t, np.full(n, yy), CAD[k]['marker'], color=CAD[k]['color'], ms=3)
        if n in rec.index:
            ax.plot(_times(rec.loc[n, 'obs_times']), np.full(n, 3.6), 'o', color=CAD['design']['color'],
                    mec='k', mew=0.6, ms=4.5)
        ax.plot(med, np.full(n, 2.9), 'o', color=CAD['design']['color'], ms=4.0)
        ys = np.linspace(2.3, -0.2, len(wins))
        for t, yy in zip(wins, ys):
            ax.plot(t, np.full(n, yy), 'o', mfc='none', mec=CAD['design']['color'], ms=2.0, mew=0.5)
        ax.set_ylim(-1.7, 5.4); ax.set_yticks([]); ax.minorticks_off()
        ax.tick_params(axis='x', top=False)
        ax.set_ylabel(rf'$N = {n}$', rotation=0, ha='right', va='center', fontsize=FS)
    np.atleast_1d(axes)[-1].set_xticks(range(0, 9)); np.atleast_1d(axes)[-1].set_xlabel('time in night (h)')
    np.atleast_1d(axes)[0].legend(handles=[
        Line2D([], [], color=CAD['uniform']['color'], marker='s', ls='none', ms=3, label='uniform'),
        Line2D([], [], color=CAD['log']['color'], marker='D', ls='none', ms=3, label='log'),
        Line2D([], [], color=CAD['design']['color'], marker='o', mec='k', mew=0.6, ls='none', ms=4.5,
               label='recommended (in-sample)'),
        Line2D([], [], color=CAD['design']['color'], marker='o', ls='none', ms=4, label='median of winners'),
        Line2D([], [], mec=CAD['design']['color'], mfc='none', marker='o', ls='none', ms=3, mew=0.5,
               label=f'{n_f} folds × {n_r} replicates'),
        Patch(fc=CAD['design']['color'], alpha=0.35, label='density, ends excluded')],
        loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=FS,
        handletextpad=0.2, columnspacing=0.8)
    return _save(fig, out, 'fig_cadences')


# appendix figures, then fig_calibration (main text)
def fig_prior_size(data, out):
    """held-out excess A_R of ranking on a smaller population prior: the held-out A_R of the
    alias-mass top pick made on a subsample of a fold's training asteroids, minus that
    of the pick made on the whole training set. Mean over folds, pools and draws; 95%
    interval from resampling (fold, pool) units, then draws within each."""
    d = Path(data)
    p = pd.read_parquet(d / '06_prior_sweep_short.parquet')
    rng     = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(W1, 2.5), layout='constrained')
    Ns = list(cfg.N_OBS_VALUES)
    for n in (8, 12):
        st = _n_style(Ns.index(n), len(Ns))
        rows = []
        for n_pop, g in p[p.n_obs == n].groupby('n_pop'):
            units = [x.excess_pp.to_numpy() for _, x in g.groupby(['fold', 'pool'])]
            bs = [np.mean([units[i][rng.integers(0, len(units[i]), len(units[i]))].mean()
                           for i in rng.integers(0, len(units), len(units))]) for _ in range(500)]
            rows.append((n_pop, np.mean([u.mean() for u in units]), *np.percentile(bs, [2.5, 97.5])))
        r = np.array(rows)
        ax.fill_between(r[:, 0], r[:, 2], r[:, 3], color=st['color'], alpha=0.2, lw=0)
        ax.plot(r[:, 0], r[:, 1], ms=3.5, label=rf'$N = {n}$', **st)
    ax.set_xscale('log'); ax.axhline(0, color='0.4', lw=0.6)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'))
    ax.set_xlabel('training asteroids in the population prior')
    ax.set_ylabel(rf'held-out excess ${AR}$ (points)')
    ax.legend(loc='upper right')
    return _save(fig, out, 'fig_prior_size')


def fig_dropout(data, out):
    """increase in held-out A_R when the k-th exposure (in time order) of each
    cross-validation winner is dropped, against the mean time of that exposure; bars:
    +/- 1 paired SE over asteroids (the registry's dropout.* intervals are +/- 1.96 SE)."""
    d       = Path(data)
    g       = pd.read_parquet(d / '09_degradation_curve.parquet')
    fig, ax = plt.subplots(figsize=(W1, 2.6), layout='constrained')
    Ns      = sorted(g.n_obs.unique())
    for j, n in enumerate(Ns):
        q = g[g.n_obs == n].sort_values('drop_pos'); st = _n_style(j, len(Ns))
        ax.errorbar(q.drop_time_hr_mean, 100 * q.delta_ar, yerr=100 * q.delta_se, fmt='none',
                    ecolor=st['color'], elinewidth=0.6, capsize=0, alpha=0.7)
        ax.plot(q.drop_time_hr_mean, 100 * q.delta_ar, ms=3.5, lw=0.9, label=rf'$N = {n}$', **st)
    ax.axhline(0, color='0.4', lw=0.6)
    ax.set_xlim(-0.2, T_BLOCK + 0.2); ax.set_xticks(range(0, 9))
    ax.yaxis.set_major_locator(MaxNLocator(steps=[1, 2, 5, 10], integer=True))
    ax.set_xlabel('mean time of the lost exposure (h)'); ax.set_ylabel(rf'$\Delta {AR}$ (points)')
    fig.legend(ncol=5, loc='outside upper center', handlelength=1.0, columnspacing=0.7)
    return _save(fig, out, 'fig_dropout')


def fig_calibration(data, out):
    """alias-mass calibration for the short bin and its two sub-bands: Spearman rho of alias
    mass against Monte Carlo A_R over random cadences, per N, against the temperature in
    units of the analytic T* = 2 sigma^2 (tau / tau*, tau* = 2 / (N - 5))."""
    d         = Path(data)
    scopes    = [('short', 'short bin'), ('short_lo', LO), ('short_hi', HI)]
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.2), sharey=True, layout='constrained')
    lows      = []
    for ax, (sc, lab) in zip(axes, scopes):
        cur = pd.read_csv(d / f'03_calib_curve_{sc}.csv'); Ns = sorted(cur.n_obs.unique())
        for j, n in enumerate(Ns):
            q = cur[cur.n_obs == n]; st = _n_style(j, len(Ns))
            ax.plot(q.tau / (2.0 / (n - 5)), q.rho_am, lw=1.1, ms=3.5, markevery=max(len(q) // 6, 1),
                    label=rf'$N = {n}$', **st)
        ax.axvline(1, color='0.3', lw=0.6, ls=':'); ax.set_xscale('log')
        ax.set_xlabel(r'$T/2\sigma^2$'); _tag(ax, lab, 'lower left')
        lows.append(cur.rho_am.min())
    axes[0].set_ylim(np.floor(20 * min(lows)) / 20 - 0.02, 1.0)
    axes[0].set_ylabel(r'Spearman $\rho_\mathcal{R}$')
    h, l = axes[0].get_legend_handles_labels()
    h.append(Line2D([], [], color='0.3', lw=0.6, ls=':')); l.append(r'$T = 2\sigma^2$')
    fig.legend(h, l, loc='outside upper center', ncol=len(h))
    return _save(fig, out, 'fig_calibration')


# in the order of first appearance in the paper
MAIN = ('fig_corpus', 'fig_proxy', 'fig_calibration', 'fig_tradeoff', 'fig_mechanism', 'fig_cadences',
        'fig_harmonic')
APPENDIX = ('fig_pipeline', 'fig_generalization', 'fig_prior_size', 'fig_dropout', 'fig_signal')

# the checkpoints each figure reads; the plotting notebook's draw calls are generated from this
# (a literal: the generator reads it with ast, without importing this module)
FIG_INPUTS = {
    'fig_pipeline':       ['00_pipeline_funnel.csv', '02_filtered_meta.parquet', '07_folds.json', '01_inspect_page001.png'],
    'fig_corpus':         ['02_filtered_meta.parquet'],
    'fig_mechanism':      ['02_fourier_models.parquet', '07_crossfit_short.parquet'],
    'fig_calibration':    ['03_calib_curve_short.csv', '03_calib_curve_short_lo.csv', '03_calib_curve_short_hi.csv'],
    'fig_proxy':          ['06_proxy_vs_mc_curves_N12_short.csv'],
    'fig_generalization': ['07_crossfit_short.parquet'],
    'fig_tradeoff':       ['05_cloud.parquet', '07_crossfit_short.parquet'],
    'fig_harmonic':       ['08_harmonic_test.csv', '02_fourier_models.parquet'],
    'fig_signal':         ['08_signal_limit_sweep.parquet', '08_signal_limit_fits.csv'],
    'fig_cadences':       ['07_crossfit_short.parquet', '10_design_short.csv'],
    'fig_prior_size':     ['06_prior_sweep_short.parquet'],
    'fig_dropout':        ['09_degradation_curve.parquet'],
}
