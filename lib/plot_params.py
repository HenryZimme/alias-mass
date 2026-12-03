"""Matplotlib defaults for the paper figures: AAS column widths, fonts, one colour and marker per cadence.

Usage: pp.set_style('apj'), then plt.subplots(figsize=pp.figsize('apj', 1)).
"""
import matplotlib as mpl
import numpy as np

# AAS journal column and text widths (inches)
APJ_COL   = 3.365;  APJ_TEXT   = 7.127

_WIDTHS = {
    'apj':    (APJ_COL,    APJ_TEXT),
}

# Paul Tol bright (7 colours): default colour cycle
TOL_BRIGHT = ['#4477AA', '#EE6677', '#228833', '#CCBB44',
              '#66CCEE', '#AA3377', '#BBBBBB']

_BASE_RC = {
    'figure.dpi':             150,
    'savefig.dpi':            300,
    'savefig.bbox':           'tight',
    'savefig.pad_inches':     0.02,
    'font.family':            'serif',
    'font.serif':             ['Times New Roman', 'Times', 'STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset':       'stix',
    'axes.formatter.use_mathtext': True,
    'text.usetex':            False,
    'axes.linewidth':         0.8,
    'lines.linewidth':        1.3,
    'lines.markersize':       4.0,
    'patch.linewidth':        0.8,
    'xtick.direction':        'in',
    'ytick.direction':        'in',
    'xtick.top':              True,
    'ytick.right':            True,
    'xtick.minor.visible':    True,
    'ytick.minor.visible':    True,
    'xtick.major.size':       4.0,
    'xtick.minor.size':       2.0,
    'ytick.major.size':       4.0,
    'ytick.minor.size':       2.0,
    'xtick.major.width':      0.8,
    'xtick.minor.width':      0.6,
    'ytick.major.width':      0.8,
    'ytick.minor.width':      0.6,
    'legend.frameon':         False,
    'legend.handlelength':    1.5,
    'pdf.fonttype':           42,
    'ps.fonttype':            42,
    'axes.prop_cycle':        mpl.cycler(color=TOL_BRIGHT),
}

_JOURNAL_RC = {
    'apj':   {'font.size': 10, 'axes.labelsize': 10, 'axes.titlesize': 10,
              'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
              'figure.figsize': (APJ_COL, APJ_COL * 0.75)},
}


def set_style(journal: str = 'apj') -> None:
    """apply the base and journal rcParams; call once before any plot code."""
    journal = journal.lower()
    rc      = {**_BASE_RC, **_JOURNAL_RC[journal], 'text.usetex': False}
    mpl.rcParams.update(rc)


def figsize(journal: str = 'apj', columns: int = 1,
            aspect: float | None = None) -> tuple[float, float]:
    """(width, height) in inches: columns 1 is one column, any other value the full text width.

    aspect is height / width (default 0.75)."""
    col, text = _WIDTHS[journal.lower()]
    w         = col if columns == 1 else text
    return (w, w * (aspect or 0.75))


# text on white must reach 4.5:1 contrast; TOL_BRIGHT red (#EE6677) is 3.0:1, so
# red text uses Tol vibrant red.
TEXT_RED = '#CC3311'

# Paul Tol's sequential YlOrBr; the Pareto figure samples DENSITY_RANGE of it, so the
# palest points stay visible on white
TOL_YLORBR    = ['#FFFFE5', '#FFF7BC', '#FEE391', '#FEC44F', '#FB9A29', '#EC7014',
                 '#CC4C02', '#993404', '#662506']
DENSITY_RANGE = (0.3, 0.9)


def density_cmap():
    """YlOrBr colormap restricted to DENSITY_RANGE, for the random-cadence density."""
    import matplotlib.colors as mc
    base = mc.LinearSegmentedColormap.from_list('tol_ylorbr', TOL_YLORBR)
    lo, hi = DENSITY_RANGE
    return mc.LinearSegmentedColormap.from_list('tol_ylorbr_density', base(np.linspace(lo, hi, 256)))


# one colour, marker and name per cadence, in every figure; distinct in grayscale by
# marker, and design is the only saturated blue. Log is Tol's teal, a cool hue against
# the warm random-cadence density, and lighter than uniform so thin log and uniform
# lines separate in grayscale. Random is 0.55 grey (3.3:1 on white) so its points stay
# visible as a reference. No paper figure draws clustered.
CADENCE = {
    'design':    dict(color=TOL_BRIGHT[0], marker='o', label='design'),
    'uniform':   dict(color='0.25',        marker='s', label='uniform'),
    'log':       dict(color='#009988',     marker='D', label='log'),
    'clustered': dict(color=TOL_BRIGHT[2], marker='^', label='clustered'),
    'random':    dict(color='0.55',        marker=None, label='random'),
}
