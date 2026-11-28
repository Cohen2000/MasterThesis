#!/usr/bin/env python3
"""Every table and every result number of the thesis, from the frozen data in data/.

  python scripts/thesis.py

Writes the tables as thesis/tables/table_*.csv (numbered as in the thesis) and checks each number
in the text of Chapters 1 to 6 against the value printed in the thesis. The comparison goes to
thesis/numbers.md; the script stops with an error if any number differs. No model, no raw data.

Conventions: the error is estimate minus true persistence (rho_2) in percentage points (pp). It is
averaged over the samples and answers of a graph first and then over the twelve graphs, so every
graph counts equally. Invalid answers (2 of 4,536) are left out.
"""
import csv
import itertools
import json
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from study.common import DATA, ONLINE, REAL, ROOT, TRAIN, TRAIN_DRAWS  # noqa: E402
from study.estimators import mle, ratio  # noqa: E402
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
CHECKS = []                                               # (section, claim, thesis, computed)


def f(x, d=1, sign=False):
    """A number as printed in the thesis."""
    s = f'{x:+.{d}f}' if sign else f'{x:.{d}f}'
    return '0.0' if s in ('-0.0', '+0.0') and d == 1 else s


def pct(x, d=0):
    return f(100*x, d)


def check(section, claim, thesis, computed):
    CHECKS.append((section, claim, thesis, str(computed)))


def agrees(thesis, computed):
    """Equal, part by part; 'about x' allows 5%, 'below x', 'at least x', 'no more than x' and 'x or higher' are bounds."""
    t, c = thesis.split(', '), computed.split(', ')
    if len(t) != len(c): return False
    for a, b in zip(t, c):
        if a == b: continue
        num = lambda x: float(x.split()[-1].replace(',', '')) if not x.endswith('higher') else float(x.split()[0])
        try: x, y = num(a), float(b.replace(',', ''))
        except ValueError: return False
        ok = {'about': abs(y - x) <= .05*x, 'below': y < x, 'at': y >= x, 'no': y <= x}.get(a.split()[0], y >= x if a.endswith('higher') else False)
        if not ok: return False
    return True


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


def mae(pred, graphs=None, value='abs'):
    """Mean error per method and sampler, every graph counting equally."""
    per = per_graph(pred, value)
    if graphs is not None: per = per[per.index.get_level_values('network').isin(graphs)]
    return per.groupby(['method', 'sampler']).mean()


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


# ---------------------------------------------------------------- the numbers in the text
def numbers(pred, nets, samples):
    real, shuf = pred[pred.shuffled == 0], pred[pred.shuffled == 1]
    nr = nets[nets.shuffled == 0].set_index('network')
    other = [n for n in nr.index if n not in ONLINE]
    on = list(ONLINE)
    m, s, ms = mae(real), spread(real), mae(shuf)
    sg, sgs = mae(real, value='err'), mae(shuf, value='err')
    pn, pe = per_graph(real), per_graph(real, 'err')
    obs = lambda a: pn['observed', a]
    walk = walk_classes(real, samples)
    cls = lambda k: walk[walk.method == k].cls.value_counts()
    rng = lambda x, d=0: f'{f(x.min(), d)} to {f(x.max(), d)}'

    # Chapter 1 and 3
    eu = real[(real.network == 'snap_email_eu') & (real.method == 'observed')].groupby('sampler').rho_2.mean()
    check('1.2', 'Email EU: true persistence, under the random walk, under event sampling (%)', '51, 92, 26',
          f"{pct(nr.rho_2['snap_email_eu'])}, {pct(eu['walk'])}, {pct(eu['event'])}")
    h = nr.loc['sp_hospital']
    check('3.1', 'hospital ward: nodes, pairs, events', '75, 1,139, 32,424', f'{h.nodes}, {h.pairs:,}, {h.interactions:,}')
    one = nr.share_one_interaction
    check('3.1', 'one-off pairs: online platforms, other graphs (%)', '38 to 99, 14 to 33', f'{rng(100*one[on])}, {rng(100*one[other])}')
    check('3.2', 'persistence: hospital, Digg, Linux mailing list (%)', '45, 0.3, 15',
          f"{pct(h.rho_2)}, {pct(nr.rho_2['nr_digg_reply'], 1)}, {pct(nr.rho_2['lkml_reply'])}")
    check('3.2', 'persistence of the sensor and email graphs (%)', '29 to 61', rng(100*nr.rho_2[other]))
    check('3.2', 'window length: hospital (hours), Linux mailing list (months)', '19, 19',
          f"{24*h.window_days:.0f}, {nr.window_days['lkml_reply']/30.44:.0f}")
    check('3.2', 'mean persistence: graphs, time-shuffled copies (%)', '35, 61',
          f'{pct(nr.rho_2.mean())}, {pct(nets[nets.shuffled == 1].rho_2.mean())}')
    eu_walk = parse(samples['snap_email_eu__S-interaction-p888-access-v10-20260923__s1']['block'])
    cells = sum(r[0].count('1')*r[1] for r in eu_walk['table'])
    check('3.3', 'Email EU, first walk: steps, pairs, active pair windows', '1,362, about 900, about 3,250',
          f"{eu_walk['parameter']:,}, {eu_walk['D_obs']}, {cells:,}")
    check('3.3', 'samples: twelve graphs, with copies', '144, 288', f"{real.sample_id.nunique()}, {pred.sample_id.nunique()}")
    hb = parse(next(x for x in samples.values() if x['graph_id'] == 'sp_hospital' and x['arm'] == 'B' and x['sample_index'] == 1)['block'])
    rows = {r[0]: r for r in hb['table']}
    persistent = sum(r[1] for r in hb['table'] if r[0].count('1') >= 2)
    check('3.4', 'hospital sample (event sampling): p (%), pairs, events', '0.8, 163, 250', f"{100*hb['parameter']:.1f}, {hb['D_obs']}, {hb['M_obs']}")
    check('3.4', 'row 01000: pairs, events', '36, 40', f"{rows['01000'][1]}, {rows['01000'][2]}")
    check('3.4', 'persistent pairs, observed persistence (%)', '21 of 163, 13', f"{persistent} of {hb['D_obs']}, {pct(persistent/hb['D_obs'])}")
    check('3.4', 'pairs with one visible window', '142 of 163', f"{sum(r[1] for r in hb['table'] if r[0].count('1') == 1)} of {hb['D_obs']}")
    hw = parse(samples['sp_hospital__S-interaction-p888-access-v10-20260923__s1']['block'])
    r = next(x for x in hw['table'] if x[0] == '00011')
    check('3.4', 'walk example, hospital: row 00011', '00011,3,381,0.164,6,0.219', f'{r[0]},{r[1]},{r[2]},{r[3]:.3f},{r[4]},{r[5]:.3f}')

    # Chapter 4
    cb = parse(samples['copenhagen_bluetooth__B-p888-access-v9-20260922__s1']['block'])
    seen = sum(x[0].count('1')*x[1] for x in cb['table'])
    rate = next(x for x in np.linspace(1e-4, 5, 500001) if x/-math.expm1(-x) >= cb['M_obs']/seen)
    lam = rate/cb['parameter']
    check('4.2', 'Copenhagen sample: pairs in more than one window (%), events per visible window', '25, 1.36',
          f"{pct(sum(x[1] for x in cb['table'] if x[0].count('1') >= 2)/cb['D_obs'])}, {cb['M_obs']/seen:.2f}")
    check('4.2', 'Copenhagen sample: λ (events), δ (%), MLE estimate (%)', 'about 80, about 49, 45',
          f"{lam:.0f}, {pct(-math.expm1(-rate)/-math.expm1(-lam))}, {pct(mle(cb)[0])}")
    llm = pred[pred.method.isin(LLMS + ['gpt_6_sol_python', 'gpt_6_sol_no_walk_log'])]
    check('4.3', 'LLM answers, invalid', '3,672, 2', f'{len(llm):,}, {int((~llm.valid).sum())}')
    check('4.4', 'ExtraTrees: real training graphs (of them test graphs), training samples per sampler', '16 (9), about 2,000',
          f"{len(TRAIN)} ({len(set(TRAIN) & set(REAL))}), {(len(TRAIN)+400)*TRAIN_DRAWS:,}")
    se = (pn.groupby(['method', 'sampler']).std(ddof=1)/math.sqrt(12))[MAIN]
    check('4.5', 'standard error of a mean error: usually, at most (pp)', 'about 2, 4', f'{se.median():.0f}, {se.max():.0f}')

    # 5.1
    check('5.1', 'mean signed error of the observed persistence: node, walk, truncation, event (pp)', '−0.9, +28.4, −5.3, −16.4',
          ', '.join(f(sg['observed', a], sign=True) for a in SAMPLERS).replace('-', '−'))
    check('5.1', 'node sampling: hospital, Village (pp)', '7.8, 8.1', f"{f(obs('node')['sp_hospital'])}, {f(obs('node')['sp_malawi'])}")
    check('5.1', 'random walk: error on the eight other graphs, online platforms (pp)', '33 to 43, 0.5 to 21',
          f"{rng(obs('walk')[other])}, {f(obs('walk')[on].min())} to {obs('walk')[on].max():.0f}")
    wo = real[(real.method == 'observed') & (real.sampler == 'walk')].groupby('network').rho_2.mean()
    check('5.1', 'random walk: the eight other graphs look this persistent (%)', '67 to 94', rng(100*wo[other]))
    check('5.1', 'time truncation: persistent pairs losing their return, pairs hidden (%)', '51, 40',
          f'{pct(nr.truncation_persistent_pairs_losing_return.mean())}, {pct(nr.truncation_pairs_hidden.mean())}')
    check('5.1', 'time truncation: graphs that look too persistent', 'Radoslaw, CollegeMsg',
          ', '.join(nr.name[n] for n in pe['observed', 'truncation'].sort_values(ascending=False).index if pe['observed', 'truncation'][n] > 0))
    check('5.1', 'event sampling: error on the eight other graphs, online platforms (pp)', '12 to 33, below 8',
          f"{rng(obs('event')[other])}, {f(obs('event')[on].max())}")
    rm = real[(real.network == 'reality_mining') & (real.method == 'observed')].groupby('sampler').rho_2.mean()
    check('5.1', 'Reality Mining: under the random walk, under event sampling, true (%)', '93, 28, 61',
          f"{pct(rm['walk'])}, {pct(rm['event'])}, {pct(nr.rho_2['reality_mining'])}")
    check('5.1', 'event sampling: pairs still seen are persistent, all pairs, seen as persistent (%)', '64, 35, 19',
          f'{pct(nr.event_rho_2_of_pairs_still_seen.mean())}, {pct(nr.rho_2.mean())}, {pct(nr.event_rho_2_seen.mean())}')

    # 5.2
    ref = real[real.method == 'observed'].set_index('sample_id').rho_2
    node = real[(real.sampler == 'node') & real.method.isin(LLMS) & real.valid]
    check('5.2', 'node sampling: LLM answers equal to the observed persistence', '318 of 324',
          f"{int(((node.rho_2 - node.sample_id.map(ref)).abs() <= 5e-5).sum())} of {len(node)}")
    check('5.2', 'node sampling: ExtraTrees, MLE, observed persistence (pp)', '2.8, 3.7, 2.7',
          f"{f(m['extratrees', 'node'])}, {f(m['mle', 'node'])}, {f(m['observed', 'node'])}")
    check('5.2', 'random walk: GPT-6 Sol, with Python matches the textbook correction', '97 of 108, 100 of 108',
          f"{cls('gpt_6_sol')['textbook']} of 108, {cls('gpt_6_sol_python')['textbook']} of 108")
    check('5.2', 'random walk: GPT-6 Sol with Python, MLE, ExtraTrees (pp)', '8.1, 6.9, 5.0',
          f"{f(m['gpt_6_sol_python', 'walk'])}, {f(m['mle', 'walk'])}, {f(m['extratrees', 'walk'])}")
    sm = pd.read_csv(DATA/'sample_properties.csv')
    wp = sm[(sm.shuffled == 0) & (sm.sampler == 'S') & sm.network.isin(['sp_malawi', 'sp_hospital', 'reality_mining'])].D_obs
    check('5.2', 'random walk: pairs found on Village, Hospital and Reality Mining', '11 to 170', rng(wp))
    vill = next(i for i, x in samples.items() if x['graph_id'] == 'sp_malawi' and x['arm'] == 'S' and parse(x['block'])['D_obs'] == 11)
    vo = parse(samples[vill]['block'])
    check('5.2', 'Village walk with 11 pairs: textbook correction, MLE (%)', '100, 85', f'{pct(ratio(vo)[0])}, {pct(mle(vo)[0])}')
    g = walk[(walk.method == 'gpt_6_sol') & (walk.cls != 'textbook')]
    closer = g[(g.rho_2 - g.truth_2).abs() < (g.textbook - g.truth_2).abs()]
    check('5.2', 'GPT-6 Sol answers off the textbook correction, closer to the truth, of these on Village',
          '11, 7, 5', f"{len(g)}, {len(closer)}, {(closer.network == 'sp_malawi').sum()}")
    gv = g[g.sample_id == vill]
    check('5.2', 'GPT-6 Sol on the Village walk with 11 pairs: answers off the formula, range (%)', '3, 74 to 86',
          f'{len(gv)}, {rng(100*gv.rho_2)}')
    nl = real[(real.method == 'gpt_6_sol_no_walk_log') & real.valid]
    high = nl[nl.network.isin(pe['observed', 'walk'][pe['observed', 'walk'] > 5].index)]      # sample more than 5 pp too high
    check('5.2', 'without walk log: answers below the sample, of answers where the sample looks too persistent',
          '90 of 90', f'{int((high.rho_2 < high.sample_id.map(ref)).sum())} of {len(high)}')
    check('5.2', 'without walk log: error of the sample, of GPT-6 Sol (pp); share of the improvement (%)', '30.1, 10.7, 90',
          f"{f(m['observed', 'walk'])}, {f(m['gpt_6_sol_no_walk_log', 'walk'])}, "
          f"{pct((m['observed', 'walk'] - m['gpt_6_sol_no_walk_log', 'walk'])/(m['observed', 'walk'] - m['gpt_6_sol', 'walk']))}")
    check('5.2', 'DeepSeek V4.1: textbook correction, weighted by events only', '73, 29',
          f"{cls('deepseek_v4_1_flash')['textbook']}, {cls('deepseek_v4_1_flash')['events']}")
    ds_eu = walk[(walk.method == 'deepseek_v4_1_flash') & (walk.network == 'snap_email_eu')].rho_2
    check('5.2', 'DeepSeek V4.1, random walk: error (pp), highest answer on Email EU (%)', '9.0, 92',
          f"{f(m['deepseek_v4_1_flash', 'walk'])}, {pct(ds_eu.max())}")
    qc = cls('qwen3_6')
    qo = walk[(walk.method == 'qwen3_6') & (walk.cls == 'observed')]
    check('5.2', 'Qwen3.6: textbook correction, no correction, weighted by events only', '22, 37, 39',
          f"{qc['textbook']}, {qc['observed']}, {qc['events']}")
    check('5.2', 'Qwen3.6 without correction: mean error of these answers (pp)', '34', f'{qo["abs"].mean():.0f}')

    # 5.3
    check('5.3', 'MLE: event sampling (pp), time truncation signed (pp)', '7.6, +6.8',
          f"{f(m['mle', 'event'])}, {f(sg['mle', 'truncation'], sign=True)}")
    check('5.3', 'time truncation, MLE vs observed: graphs, copies (pp)', '7.1 vs 6.4, 4.9 vs 9.4',
          f"{f(m['mle', 'truncation'])} vs {f(m['observed', 'truncation'])}, {f(ms['mle', 'truncation'])} vs {f(ms['observed', 'truncation'])}")
    check('5.3', 'GPT-6 Sol: time truncation, event sampling (pp)', '5.4, 10.8', f"{f(m['gpt_6_sol', 'truncation'])}, {f(m['gpt_6_sol', 'event'])}")
    wins = [int((pn['gpt_6_sol', a] < pn['mle', a]).sum()) for a in ('truncation', 'event')]
    check('5.3', 'graphs where GPT-6 Sol beats the MLE: truncation, event', '6, 6', f'{wins[0]}, {wins[1]}')
    check('5.3', 'event sampling, Copenhagen: MLE, GPT-6 Sol (pp)', '0.5, 17.5',
          f"{f(pn['mle', 'event', 'copenhagen_bluetooth'])}, {f(pn['gpt_6_sol', 'event', 'copenhagen_bluetooth'])}")
    asd = {k: answer_spread(real, k) for k in LLMS}
    check('5.3', 'answer spread of GPT-6 Sol: event, walk, node (pp)', '8.2, 0.2, 0.0',
          ', '.join(f(asd['gpt_6_sol'][a]) for a in ('event', 'walk', 'node')))
    def answers(key, net, arm):
        g = real[(real.method == key) & (real.network == net) & (real.sampler == arm)].groupby('sample').rho_2
        return [sorted(round(100*v) for v in x) for _, x in g]
    check('5.3', 'GPT-6 Sol, three answers to one Copenhagen sample, event sampling (%)', '[40, 67, 80]',
          next((a for a in answers('gpt_6_sol', 'copenhagen_bluetooth', 'event') if a == [40, 67, 80]), 'not found'))
    g3, d3 = mean_of_three(real, 'gpt_6_sol'), mean_of_three(real, 'deepseek_v4_1_flash')
    check('5.3', 'GPT-6 Sol, mean of three: event, truncation (pp)', '8.2, 4.6', f"{f(g3['event'])}, {f(g3['truncation'])}")
    check('5.3', 'GPT-6 Sol with Python: truncation, event (pp)', '6.1, 15.1',
          f"{f(m['gpt_6_sol_python', 'truncation'])}, {f(m['gpt_6_sol_python', 'event'])}")
    cheap = all(m[k, a] > m['observed', a] for k in ('deepseek_v4_1_flash', 'qwen3_6') for a in ('truncation', 'event'))
    check('5.3', 'DeepSeek V4.1 and Qwen3.6 worse than the observed persistence (truncation, event)', 'yes', 'yes' if cheap else 'no')
    qt = real[(real.method == 'qwen3_6') & (real.sampler == 'truncation') & real.valid]
    same = (qt.rho_2 - qt.sample_id.map(ref)).abs() <= .005
    check('5.3', 'Qwen3.6, time truncation: answers equal to the sample, error of the others (pp)', '76 of 108, 39',
          f"{int(same.sum())} of {len(qt)}, {qt[~same]['abs'].mean():.0f}")
    check('5.3', 'DeepSeek V4.1, three answers to one CollegeMsg sample, event sampling (%)', '[13, 14, 99]',
          next((a for a in answers('deepseek_v4_1_flash', 'snap_collegemsg', 'event') if a == [13, 14, 99]), 'not found'))
    check('5.3', 'event sampling: answer spread of DeepSeek V4.1 relative to GPT-6 Sol', 'two and a half times',
          'two and a half times' if round(2*asd['deepseek_v4_1_flash']['event']/asd['gpt_6_sol']['event']) == 5 else 'no')
    check('5.3', 'DeepSeek V4.1, event sampling: one answer, mean of three (pp)', '17.2, 10.9',
          f"{f(m['deepseek_v4_1_flash', 'event'])}, {f(d3['event'])}")

    # 5.4 (Figure 5.5): median error of the five methods per graph against the strongest property
    net = pd.read_csv(DATA/'network_properties.csv')
    sp = pd.read_csv(DATA/'sample_properties.csv').drop(columns=['sample_id', 'sampler']).groupby(['shuffled', 'network']).mean()
    props = set(net.columns) - {'network', 'shuffled'} | {c for c in sp.columns if sp[c].nunique() >= 3} | {'observed_bias_signed', 'observed_bias_abs'}
    check('5.4', 'properties per graph', '99', len(props))
    corr = {}
    for sh in (0, 1):
        e = per_graph(pred[pred.shuffled == sh])
        med = e[e.index.get_level_values('method').isin(FIVE)].groupby(['sampler', 'network']).median().unstack('sampler')
        p = net[net.shuffled == sh].set_index('network').reindex(med.index)
        for a, col in (('node', 'nodes'), ('walk', 'events_per_pair'), ('truncation', 'abs_early_late_mismatch_2'), ('event', 'rho2')):
            corr[sh, a] = spearman(p[col], med[a])
            if sh == 0: corr['loo', a] = min(abs(spearman(p[col].drop(n), med[a].drop(n))) for n in p.index)
        if sh == 1: hot, med1 = p.rho2, med
    sr = lambda sh, keys: ', '.join(f(corr[sh, a], 2, sign=a != 'node').replace('-', '−') for a in keys)
    check('5.4', 'rank correlation, graphs: node, walk, truncation, event', '−0.87, +0.77, +0.78, +0.85', sr(0, SAMPLERS))
    check('5.4', 'smallest |r| when one graph is left out', '0.7 or higher', f(min(corr['loo', a] for a in SAMPLERS), 2))
    check('5.4', 'rank correlation, copies: node, walk, truncation, event', '−0.80, +0.69, +0.91, +0.13', sr(1, SAMPLERS))
    hot = hot[hot > .45]
    check('5.4', 'copies above 45% persistence; their error under event sampling without Village (pp)', '10 of 12, 16 to 25',
          f"{len(hot)} of 12, {rng(med1.event[[n for n in hot.index if n != 'sp_malawi']])}")
    rmg = [pn[k, a, 'reality_mining'] for k in ('mle', 'gpt_6_sol')]
    check('5.4', 'Reality Mining, MLE and GPT-6 Sol: node and truncation, walk and event (pp)', '2 to 5, 10 to 17',
          f"{rng(pd.Series([pn[k, a, 'reality_mining'] for k in ('mle', 'gpt_6_sol') for a in ('node', 'truncation')]))}, "
          f"{rng(pd.Series([pn[k, a, 'reality_mining'] for k in ('mle', 'gpt_6_sol') for a in ('walk', 'event')]))}")
    three, sd, md, wins = ['mle', 'gpt_6_sol', 'extratrees'], [], [], {}
    for n in nr.index:
        by_s = {k: np.mean([abs(pn[k, a, n] - pn[k, b, n]) for a, b in itertools.combinations(SAMPLERS, 2)]) for k in three}
        sd.append(np.mean(list(by_s.values())))
        md.append(np.mean([abs(pn[x, a, n] - pn[y, a, n]) for a in SAMPLERS for x, y in itertools.combinations(three, 2)]))
        for k in three:
            wins[k] = wins.get(k, 0) + (by_s[k] > np.mean([abs(pn[k, a, n] - pn[x, a, n]) for a in SAMPLERS for x in three if x != k]))
    check('5.4', 'same graph: errors of two samplers vs. of two methods differ by (pp)', '5.0 vs 2.9', f'{f(np.mean(sd))} vs {f(np.mean(md))}')
    check('5.4', 'graphs where the sampler matters more, per method', '8 to 10 of 12', f"{min(wins.values())} to {max(wins.values())} of 12")
    check('5.4', 'MLE overshoots the Linux mailing list by (pp)', '11', f"{pe.loc['mle', :, 'lkml_reply'].max():.0f}")
    mo = mae(real, on)
    gap = {k: max(mo[k, a] - min(mo[x, a] for x in MAIN) for a in SAMPLERS) for k in MAIN}
    check('5.4', 'online platforms: largest gap of GPT-6 Sol to the best, smallest such gap of any other method (pp)',
          '0.7, at least 4', f"{f(gap['gpt_6_sol'])}, {f(min(v for k, v in gap.items() if k != 'gpt_6_sol'))}")

    # 5.5
    w = pd.read_csv(DATA/'windows.csv')
    w = w[w.shuffled == 0].pivot(index='network', columns='windows', values='rho_2')
    change = {W: 100*(w[W] - w[5]).abs().mean() for W in w.columns}
    rank = {W: spearman(w[W], w[5]) for W in w.columns}
    other_w = [W for W in w.columns if W not in (2, 5)]
    check('5.5', '3 to 20 windows: largest mean change (pp), smallest rank correlation', 'no more than 6, at least 0.97',
          f"{f(max(change[W] for W in other_w))}, {f(min(rank[W] for W in other_w), 2)}")
    check('5.5', 'two windows: mean change (pp), rank correlation', '10.4, 0.88', f'{f(change[2])}, {f(rank[2], 2)}')
    check('5.5', 'copies, event sampling: signed error of the observed persistence (pp)', '−32.5', f(sgs['observed', 'event'], sign=True).replace('-', '−'))

    # 6
    best_other = min(m[k, a] for k in MAIN[:-1] for a in ('walk', 'truncation', 'event'))
    check('6.1', 'node sampling uncorrected vs. best method without training data under another sampler (pp)', '2.7 vs 5.4',
          f"{f(m['observed', 'node'])} vs {f(best_other)}")


def main():
    (OUT/'tables').mkdir(parents=True, exist_ok=True)
    pred, nets, samples = load()
    tables(pred[pred.shuffled == 0], pred[pred.shuffled == 1], nets)
    numbers(pred, nets, samples)
    bad = [c for c in CHECKS if not agrees(c[2], c[3])]
    lines = ['# Numbers in the thesis', '', 'Written by `python scripts/thesis.py`. Each line is a number from the text,',
             'next to the value computed from `data/`. "About" allows 5%.', '',
             '| Section | What | Thesis | Computed | |', '|---|---|---|---|---|']
    lines += [f'| {s} | {c} | {t} | {v} | {"✗" if (s, c, t, v) in bad else "✓"} |' for s, c, t, v in CHECKS]
    (OUT/'numbers.md').write_text('\n'.join(lines) + '\n')
    print(f'{len(CHECKS)} numbers checked, tables in thesis/tables/, comparison in thesis/numbers.md')
    for s, c, t, v in bad: print(f'  MISMATCH {s} {c}: thesis {t}, computed {v}')
    if bad: sys.exit(1)


if __name__ == '__main__':
    main()
