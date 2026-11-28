#!/usr/bin/env python3
"""The tables of the thesis, from the frozen data in data/.

  python scripts/thesis.py

Writes thesis/tables/table_*.csv, numbered as in the thesis. No model, no raw data.

Conventions: the error is estimate minus true persistence (rho_2) in percentage points (pp). It is
averaged over the samples and answers of a graph first and then over the twelve graphs, so every
graph counts equally. Invalid answers (2 of 4,536) are left out.
"""
import csv
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from study.common import DATA, ONLINE, ROOT  # noqa: E402
from study.estimators import ratio  # noqa: E402
from study.sample import parse  # noqa: E402

OUT = ROOT/'thesis'
SAMPLERS = ['node', 'walk', 'truncation', 'event']
MAIN = ['observed', 'mle', 'gpt_6_sol', 'deepseek_v4_1_flash', 'qwen3_6', 'extratrees']
LLMS = ['gpt_6_sol', 'deepseek_v4_1_flash', 'qwen3_6']
FIVE = ['mle', 'extratrees'] + LLMS                       # "the five estimation methods" of Section 5.4
NAME = {'observed': 'Observed persistence', 'mle': 'MLE', 'gpt_6_sol': 'GPT-6 Sol', 'gpt_6_sol_python': 'GPT-6 Sol with Python',
        'deepseek_v4_1_flash': 'DeepSeek V4.1', 'qwen3_6': 'Qwen3.6', 'extratrees': 'ExtraTrees'}
SAMPLER_NAME = {'node': 'Node sampling', 'walk': 'Random walk', 'truncation': 'Time truncation', 'event': 'Event sampling'}
KIND = {'face-to-face': 'Contact sensor', 'Bluetooth': 'Bluetooth', 'email': 'Email', 'lkml_reply': 'Online, replies',
        'snap_collegemsg': 'Online, messages', 'snap_mathoverflow': 'Online, replies', 'nr_digg_reply': 'Online, replies'}


def f(x, d=1, sign=False):
    """A number as printed in the thesis."""
    s = f'{x:+.{d}f}' if sign else f'{x:.{d}f}'
    return '0.0' if s in ('-0.0', '+0.0') and d == 1 else s


# ---------------------------------------------------------------- data and error measures
def load():
    pred = pd.read_csv(DATA/'predictions.csv')
    truth = json.loads((DATA/'truth.json').read_text())
    key = pred.network + np.where(pred.shuffled == 1, '__pwt', '')
    for k in range(2, 6):
        pred[f'truth_{k}'] = [truth[x][k-2] for x in key]
        pred[f'err_{k}'] = 100*(pred[f'rho_{k}'] - pred[f'truth_{k}'])
    pred['err'], pred['abs'] = pred.err_2, pred.err_2.abs()
    nets = pd.read_csv(DATA/'networks.csv')
    samples = {p.stem: json.loads(p.read_text()) for p in sorted((DATA/'samples').glob('*.json'))}
    return pred, nets, samples


def per_graph(pred, value='abs'):
    """Mean of `value` per method, sampler and graph."""
    return pred[pred.valid].groupby(['method', 'sampler', 'network'])[value].mean()


def mae(pred):
    """Mean absolute error per method and sampler, every graph counting equally."""
    return per_graph(pred).groupby(['method', 'sampler']).mean()


def spread(pred):
    """Per graph the SD of all estimates of a method (samples x answers), median over graphs."""
    sd = pred[pred.valid].groupby(['method', 'sampler', 'network']).rho_2.std(ddof=0)*100
    return sd.groupby(['method', 'sampler']).median()


def answer_spread(pred, key):
    """Per graph the SD of the three answers to one sample (root of the mean variance), median over graphs."""
    g = pred[(pred.method == key) & pred.valid]
    var = g.groupby(['network', 'sampler', 'sample']).rho_2.var(ddof=0)
    return (np.sqrt(var.groupby(['network', 'sampler']).mean())*100).groupby('sampler').median()


def mean_of_three(pred, key):
    """Error when the three answers to a sample are averaged first."""
    g = pred[(pred.method == key) & pred.valid]
    m = g.groupby(['network', 'sampler', 'sample']).agg(est=('rho_2', 'mean'), truth=('truth_2', 'first'))
    return (100*(m.est - m.truth)).abs().groupby(['sampler', 'network']).mean().groupby('sampler').mean()


def spearman(x, y):
    return pd.Series(np.asarray(x, float)).corr(pd.Series(np.asarray(y, float)), method='spearman')


def walk_classes(pred, samples):
    """Which correction each random-walk answer matches within 0.5 pp (Figure 5.2)."""
    ref = {}
    for i, x in samples.items():
        if x['arm'] != 'S': continue
        o = parse(x['block'])
        share = lambda col: sum(r[col] for r in o['table'] if r[0].count('1') >= 2)/sum(r[col] for r in o['table'])
        ref[i] = {'textbook': ratio(o)[0], 'observed': share(1), 'events': share(3)}
    def label(r):
        if not r.valid: return 'invalid'
        for c in ('textbook', 'observed', 'events'):
            if abs(r.rho_2 - ref[r.sample_id][c]) <= .005: return c
        return 'other'
    walk = pred[pred.sampler == 'walk'].copy()
    walk['textbook'] = walk.sample_id.map(lambda i: ref[i]['textbook'])
    walk['observed_est'] = walk.sample_id.map(lambda i: ref[i]['observed'])
    walk['cls'] = walk.apply(label, axis=1)
    return walk


# ---------------------------------------------------------------- tables
def write_table(name, header, rows):
    with (OUT/'tables'/f'{name}.csv').open('w', newline='') as fh:
        w = csv.writer(fh, lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)


def window_text(days):
    if days < 1: return f'{24*days:.0f} hours'
    if days < 60: return f'{f(days)} days'
    return f'{days/30.44:.0f} months'


def tables(real, shuf, nets):
    r = nets[nets.shuffled == 0]
    rows = []
    for online, title in ((0, 'Other graphs'), (1, 'Online platforms')):
        rows.append([title])
        for _, x in r[r.online == online].sort_values('rho_2', ascending=False).iterrows():
            rows.append([x['name'], KIND[x.network] if online else KIND[x.kind], f'{int(x.nodes):,}', f'{int(x.pairs):,}',
                         f(x.interactions_per_pair), window_text(x.window_days), f'{100*x.share_one_interaction:.0f}%',
                         f'{f(100*x.rho_2)}%'])
    write_table('table_3_1', ['Graph', 'Kind', 'Nodes', 'Pairs', 'Events per pair', 'Window', 'One-off pairs', 'Persistence'], rows)

    m, s = mae(real), spread(real)
    keys = ['observed', 'mle', 'gpt_6_sol', 'gpt_6_sol_python', 'deepseek_v4_1_flash', 'qwen3_6', 'extratrees']
    write_table('table_5_1', ['Method'] + [SAMPLER_NAME[a] for a in SAMPLERS],
                [[NAME[k]] + [f'{f(m[k, a])} ({f(s[k, a])})' for a in SAMPLERS] for k in keys])

    rows = []
    for k in keys:
        m3 = mean_of_three(real, k) if k in LLMS + ['gpt_6_sol_python'] else None
        rows.append([NAME[k]] + [x for a in ('truncation', 'event') for x in (f(m[k, a]), f(m3[a]) if m3 is not None else '–')])
    write_table('table_5_2', ['Method', 'Time truncation: one answer', 'Time truncation: mean of three',
                              'Event sampling: one answer', 'Event sampling: mean of three'], rows)

    rows = []
    for k in MAIN:
        cells = []
        for a in SAMPLERS:
            sub = real[(real.sampler == a) & (real.method == k) & real.valid]
            cells.append(' / '.join(f(sub[f'err_{j}'].abs().groupby(sub.network).mean().mean()) for j in (3, 4, 5)))
        rows.append([NAME[k]] + cells)
    write_table('table_5_3', ['Method'] + [f'{SAMPLER_NAME[a]}: ρ₃ / ρ₄ / ρ₅' for a in SAMPLERS], rows)

    ms = mae(shuf)
    write_table('table_5_4', ['Method'] + [SAMPLER_NAME[a] for a in SAMPLERS], [[NAME[k]] + [f(ms[k, a]) for a in SAMPLERS] for k in MAIN])

    pn, order = per_graph(real), list(r.sort_values('rho_2', ascending=False).network)
    names = dict(zip(r.network, r.name))
    rows = []
    for a in SAMPLERS:
        rows.append([SAMPLER_NAME[a]])
        rows += [[names[n]] + [f(pn[k, a, n]) for k in MAIN] for n in order]
    write_table('table_B_1', ['Graph', 'Observed', 'MLE', 'GPT-6 Sol', 'DeepSeek', 'Qwen', 'ExtraTrees'], rows)


def main():
    (OUT/'tables').mkdir(parents=True, exist_ok=True)
    pred, nets, _ = load()
    tables(pred[pred.shuffled == 0], pred[pred.shuffled == 1], nets)
    print('Tables written to thesis/tables/')


if __name__ == '__main__':
    main()
