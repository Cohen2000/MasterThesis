#!/usr/bin/env python3
"""True persistence for 2 to 20 time windows instead of five (Figure 5.6 of the thesis).

Rebuilds the 12 graphs and their time-shuffled copies, checks that five windows give exactly
data/truth.json, and writes the share of pairs active in at least two of W windows per graph.

  python pipeline/windows.py      writes results/windows.csv (needs data/raw)
"""
import csv
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from study.common import DATA, OUT, REAL, read_json  # noqa: E402
from study.data import network, twin  # noqa: E402

GRID = (2, 3, 4, 5, 6, 8, 10, 12, 15, 20)


def rho_2(g, W):
    """Share of pairs active in at least two of W equal windows (a cut goes to the later window, as in the study)."""
    cuts = [g.horizon[0]+(g.horizon[1]-g.horizon[0])*j/W for j in range(1, W)]
    w = np.searchsorted(cuts, g.t, side='right')
    K = np.bincount(np.unique(g.pair*W+w)//W, minlength=g.D)
    return float(np.mean(K >= 2))


def main():
    truth = read_json(DATA/'truth.json')
    rows = []
    for key in REAL:
        g = network(key)
        for shuffled, h in ((0, g), (1, twin(g))):
            if rho_2(h, 5) != truth[h.key][0]: raise SystemExit(f'{h.key}: five windows do not reproduce data/truth.json')
            rows += [[key, shuffled, W, repr(rho_2(h, W))] for W in GRID]
    OUT.mkdir(exist_ok=True)
    with (OUT/'windows.csv').open('w', newline='') as f:
        csv.writer(f, lineterminator='\n').writerows([['network', 'shuffled', 'windows', 'rho_2']]+rows)
    same = (OUT/'windows.csv').read_text() == (DATA/'windows.csv').read_text()
    print('written results/windows.csv;', 'identical to data/windows.csv' if same else 'DIFFERS from data/windows.csv')


if __name__ == '__main__':
    main()
