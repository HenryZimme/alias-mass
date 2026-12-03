"""Accessibility check of every paper figure.

    python tests/figure_audit.py DATA_DIR OUT_DIR [fig_name ...]   (default: every figure)

Per figure, on the drawn artists:
  - every visible text >= 9 pt at print size (figures are drawn at print width);
  - text colour >= 4.5:1 contrast on white (WCAG AA, small text);
  - lines and markers carrying data >= 3:1 on white (WCAG non-text);
  - no axes titles (descriptions belong in the caption);
  - figure width equals an ApJ column or text width.
Writes <name>_gray.png into OUT_DIR for the black-and-white check.
Exit status 1 if anything fails.
"""
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.text import Text

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
ROOT      = Path(__file__).resolve().parent.parent
os.environ.setdefault('CADENCE_DATA_DIR', str(DATA))
sys.path[:0] = [str(ROOT / 'tests' / 'cpu_shim'), str(ROOT / 'lib')]
import paper_figures as pf
import plot_params as pp


def lum(c):
    # WCAG 2 relative luminance of an sRGB colour
    r, g, b = mcolors.to_rgb(c)
    f       = lambda u: u / 12.92 if u <= 0.03928 else ((u + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def contrast_between(c1, c2):
    """return the WCAG contrast ratio of two opaque colours (text drawn on a declared fill)."""
    l1, l2 = lum(np.array(mcolors.to_rgb(c1))), lum(np.array(mcolors.to_rgb(c2)))
    return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)


def contrast(c, alpha=1.0):
    rgb = np.array(mcolors.to_rgb(c)) * alpha + (1 - alpha)      # composite on white
    return 1.05 / (lum(rgb) + 0.05)


pf.style()
OUT.mkdir(parents=True, exist_ok=True)
widths = {round(pp.APJ_COL, 3), round(pp.APJ_TEXT, 3)}
fails  = 0
for name in sys.argv[3:] or pf.MAIN + pf.APPENDIX:
    fig = getattr(pf, name)(DATA, OUT)
    fig.canvas.draw()
    bad = []
    if round(fig.get_figwidth(), 3) not in widths:
        bad.append(f'width {fig.get_figwidth():.3f} in')
    for t in fig.findobj(Text):
        s = t.get_text().strip()
        if not s or not t.get_visible() or t.get_window_extent().width == 0:
            continue
        if t.get_fontsize() < 9 - 1e-6:
            bad.append(f'{t.get_fontsize():.1f} pt: {s[:30]!r}')
        a = t.get_alpha() if t.get_alpha() is not None else 1.0
        gid = t.get_gid() or ''
        c = (contrast_between(t.get_color(), gid.split(':', 1)[1]) if gid.startswith('background:')
             else contrast(t.get_color(), a))
        if c < 4.5:
            bad.append(f'text contrast {c:.1f}: {s[:30]!r}')
    for ax in fig.axes:
        if ax.get_title() or ax.get_title(loc='left') or ax.get_title(loc='right'):
            bad.append(f"axes title {ax.get_title(loc='left') or ax.get_title()!r}")
        for ln in ax.get_lines():
            if not ln.get_visible() or len(np.atleast_1d(ln.get_xdata())) < 2 and ln.get_marker() in (None, 'None', ''):
                continue
            if ln.get_linestyle() in ('--', ':', '-.') and ln.get_linewidth() <= 0.8:
                continue                                   # reference lines (diagonal, zero, sigma)
            a = ln.get_alpha() if ln.get_alpha() is not None else 1.0
            if ln.get_linestyle() in ('None', 'none', ' ', ''):        # markers only: what is drawn is the marker
                cols = [x for x in (ln.get_markeredgecolor(), ln.get_markerfacecolor())
                        if not (isinstance(x, str) and x.lower() == 'none')]
            else:
                cols = [ln.get_color()]
            c = max(contrast(x, a) for x in cols)
            if c < 3.0 - 1e-6:
                bad.append(f'line contrast {c:.1f}: {ln.get_label()!r}')
    gray = OUT / f'{name}_gray.png'
    fig.savefig(gray, dpi=110)
    img = plt.imread(gray)
    plt.imsave(gray, img[..., :3] @ np.array([0.2126, 0.7152, 0.0722]), cmap='gray', vmin=0, vmax=1)
    plt.close(fig)
    uniq = sorted(set(bad))
    fails += bool(uniq)
    print(('FAIL ' if uniq else 'ok   ') + name + (''.join('\n     ' + b for b in uniq[:12])), flush=True)
sys.exit(1 if fails else 0)
