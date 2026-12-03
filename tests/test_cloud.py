"""Tests the random-cadence cloud and the trade-off (Pareto) figure.

The cloud scores reproduce the cross-validation held-out baselines (shared
noise) and cover every asteroid; pareto_front and dominating pick the right
points; the figure's legend labels and design points match the held-out table.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests' / 'cpu_shim'), str(ROOT / 'lib')]
os.environ.setdefault('JAX_PLATFORMS', 'cpu'); os.environ.setdefault('MPLBACKEND', 'Agg')

import cloud
import corpus as corp
import cross_validation as cval
import heldout as ho
import folds as fo
from cadences import make_log


@pytest.fixture(scope='module')
def run():
    d = Path(tempfile.mkdtemp()) / 'data'
    shutil.copytree(ROOT / 'tests' / 'golden' / 'fixture', d)
    recs = corp.load_records(d, 'short')
    fo.write(fo.draw(recs, 2, 42, n_perm=99), recs, d)
    df = cval.run_cross_validation('short', n_obs_values=(8,), data_dir=d, verbose=False, max_fevals=40,
                         n_trials=20, n_random=2, n_reps=2)
    per = cloud.run_cloud('short', n_obs_values=(8,), n_cloud=30, n_trials=20, data_dir=d, verbose=False)
    yield d, recs, df, per
    shutil.rmtree(d.parent, ignore_errors=True)


def test_cloud_scoring_reproduces_heldout_baselines(run):
    d, recs, df, _ = run
    pos = {r.object_id: j for j, r in enumerate(recs)}
    x = cloud.score_block(recs, pos, {'uniform': np.linspace(0, 8, 8), 'log': make_log(8)}, 8, 20)
    h = df[(df.split == 'heldout') & df.role.isin(['uniform', 'log'])].set_index(['role', 'object_id'])
    got = x.set_index(['label', 'object_id'])
    for (role, oid), r in h.iterrows():
        g = got.loc[(role, str(oid))]
        assert (g.correct, g.halfperiod, g.oneday, g.other) == (r.correct, r.halfperiod, r.oneday, r.other)


def test_cloud_covers_every_asteroid(run):
    d, recs, _, per = run
    assert per.groupby('cadence').object_id.nunique().eq(len(recs)).all()
    assert per.cadence.nunique() == 30


def test_front_and_dominance():
    x = np.array([0.1, 0.2, 0.3, 0.15, 0.4]); y = np.array([0.5, 0.3, 0.2, 0.6, 0.1])
    assert list(ho.pareto_front(x, y)) == [0, 1, 2, 4]
    assert list(ho.dominating(x, y, 0.25, 0.55)) == [True, True, False, False, False]


def test_tradeoff_figure(run, tmp_path):
    import matplotlib.pyplot as plt
    import paper_figures as pf
    d, _, df, _ = run
    saved = {}
    keep = pf._save
    pf._save = lambda fig, out, name: saved.setdefault(name, fig)
    try:
        pf.fig_tradeoff(d, tmp_path)
    finally:
        pf._save = keep
    fig = saved['fig_tradeoff']
    labels = [t.get_text() for leg in fig.legends for t in leg.get_texts()]
    assert 'Pareto front' in labels and '30 random cadences' in labels
    assert not any('their' in s for s in labels)
    tab = ho.heldout_table(df)
    t = tab[tab.n_obs == 8]
    want = (t[t.period_hr < 4.4].design.mean(), t[t.period_hr >= 4.4].design.mean())
    ax = fig.axes[0]
    pts = [(l.get_xdata()[0], l.get_ydata()[0]) for l in ax.lines
           if l.get_marker() == pf.CAD['design']['marker'] and len(l.get_xdata()) == 1]
    assert any(np.allclose(p, want) for p in pts)
    plt.close(fig)


def test_cloud_refuses_more_cadences_than_int16_holds():
    with pytest.raises(ValueError, match='int16'):
        cloud.run_cloud(n_cloud=40000, verbose=False)


def test_block_dir_removes_blocks_stamped_by_other_code(tmp_path, capsys):
    old = tmp_path / '05_cloud'
    old.mkdir()
    (old / 'stamp.json').write_text('{"stamp": "old"}')
    (old / 'N8_00000.parquet').write_text('x')
    bd = cloud._block_dir(tmp_path, 'new', verbose=True)
    assert not (bd / 'N8_00000.parquet').exists()
    assert '"new"' in (bd / 'stamp.json').read_text()
    assert 'removed stale cloud blocks' in capsys.readouterr().out
