"""Check that every PDF in figs/ matches what lib/paper_figures.py draws from the current data.

Each figure is redrawn into a temporary folder and compared with pymupdf (same
text, same number of vector paths and images, path coordinates within TOL
points). Needs pymupdf.

    python tests/figure_data_check.py DATA_DIR FIGS_DIR     exit 1 on any difference
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

TOL = 0.5  # PDF points (1/72 in); allows rounding, not a moved mark


def page_summary(pdf):
    import pymupdf
    page = pymupdf.open(pdf)[0]
    text = page.get_text('text').split()
    pts = []
    for dr in page.get_drawings():
        for it in dr['items']:
            for p in it[1:]:
                if hasattr(p, 'x'):
                    pts.append((p.x, p.y))
                elif hasattr(p, 'x0'):
                    pts += [(p.x0, p.y0), (p.x1, p.y1)]
    return text, len(page.get_drawings()), pts, len(page.get_images())


def compare(a, b, tol=TOL):
    """return the differences between two single-page PDFs (empty when they match)."""
    ta, na, pa, ia = page_summary(a)
    tb, nb, pb, ib = page_summary(b)
    out = []
    if ta != tb:
        out.append('text differs')
    if na != nb:
        out.append(f'{na} vs {nb} paths')
    if ia != ib:
        out.append(f'{ia} vs {ib} images')
    if len(pa) == len(pb) and pa:
        dmax = max(max(abs(x0 - x1), abs(y0 - y1)) for (x0, y0), (x1, y1) in zip(pa, pb))
        if dmax > tol:
            out.append(f'path coordinates differ by up to {dmax:.2f} pt')
    elif len(pa) != len(pb):
        out.append(f'{len(pa)} vs {len(pb)} path points')
    return out


def check(data_dir, figs_dir):
    os.environ.setdefault('MPLBACKEND', 'Agg')
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / 'tests' / 'cpu_shim'), str(root / 'lib')]
    import matplotlib.pyplot as plt
    import paper_figures as pf
    pf.style()
    res = {}
    with tempfile.TemporaryDirectory() as tmp:
        for f in pf.FIG_INPUTS:
            old = Path(figs_dir) / f'{f}.pdf'
            if not old.exists():
                res[f] = ['missing in figs/']
                continue
            getattr(pf, f)(data_dir, tmp)
            plt.close('all')
            res[f] = compare(old, Path(tmp) / f'{f}.pdf')
    return res


if __name__ == '__main__':
    r = check(sys.argv[1], sys.argv[2])
    for f, v in r.items():
        print(f"{'ok  ' if not v else 'DIFF'} {f}" + ('' if not v else ': ' + '; '.join(v)))
    bad = [f for f, v in r.items() if v]
    print('figure data check: ' + ('FAIL' if bad else 'PASS'))
    sys.exit(1 if bad else 0)
