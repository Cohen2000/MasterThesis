#!/usr/bin/env python3
"""Every figure of the thesis, from the frozen data in data/.

  python scripts/figures.py

Writes thesis/figures/fig_*.png, numbered as in the thesis. No model, no raw data.
Figures 1.1 and 3.1 are drawn overviews; all others plot data/.
"""
import sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import thesis as T  # noqa: E402  (data and error measures)

OUT = T.ROOT/'thesis/figures'
CM = 1/2.54
INK, MUTED, GRID, BOX, EDGE = '#0b0b0b', '#52514e', '#e4e3de', '#f4f3ef', '#b9b7b0'
BLUE, ORANGE = '#2a78d6', '#eb6834'
COLOR = {'observed': '#6b6a66', 'mle': BLUE, 'gpt_6_sol': ORANGE, 'extratrees': '#1baf7a',
         'deepseek_v4_1_flash': '#6250d6', 'qwen3_6': '#e87ba4'}
SUB = {'node': 'no bias', 'walk': 'sampling bias', 'truncation': 'lost history', 'event': 'both'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.linewidth': .6, 'xtick.major.width': .6,
                     'ytick.major.width': .6, 'legend.frameon': False, 'savefig.dpi': 300, 'axes.titlesize': 8.5,
                     'axes.titleweight': 'bold'})
MINUS = FuncFormatter(lambda v, _: f'{v:g}'.replace('-', '−'))


def de(x, d=1):
    return f'{x:.{d}f}'.replace('-', '−')


def clean(ax, grid='x'):
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    if grid: ax.grid(axis=grid, color=GRID, lw=.6); ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT/name, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def box(ax, x, y, w, h, r):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0.02,rounding_size={r}', lw=.9, facecolor=BOX, edgecolor=EDGE))


# ---------------------------------------------------------------- Figure 1.1: the study at a glance
def fig_1_1():
    steps = [('Full record', '12 temporal\ngraphs, true\npersistence known'), ('Sampler', 'node sampling\nrandom walk\ntime truncation\nevent sampling'),
             ('Sample', 'description\nof the sampler\n+ summary table'), ('Method', '3 LLMs,\nMLE,\nExtraTrees'), ('Estimate', 'persistence of\nthe whole graph')]
    fig, ax = plt.subplots(figsize=(15.8*CM, 4.6*CM))
    w, h, gap, y = 2.75, 1.55, .45, .9
    xs = [k*(w+gap) for k in range(5)]
    for k, (x, (t, b)) in enumerate(zip(xs, steps)):
        box(ax, x, y, w, h, .12)
        ax.text(x+w/2, y+h-.27, t, ha='center', va='center', fontsize=8, weight='bold')
        ax.text(x+w/2, y+h/2-.17, b, ha='center', va='center', fontsize=6.3, linespacing=1.25)
        if k: ax.annotate('', xy=(x-.05, y+h/2), xytext=(x-gap+.05, y+h/2), arrowprops=dict(arrowstyle='-|>', lw=1, color='#4a4945', mutation_scale=9))
    x0, x1 = xs[0]+w/2, xs[-1]+w/2
    ax.plot([x0, x0, x1], [y, .3, .3], color='#6b6a66', lw=.9, ls=(0, (3, 2)))
    ax.annotate('', xy=(x1, y-.03), xytext=(x1, .3), arrowprops=dict(arrowstyle='-|>', lw=.9, color='#6b6a66', mutation_scale=9))
    ax.text((x0+x1)/2, .12, 'compare with the true persistence (error in percentage points, pp)', ha='center', va='center', fontsize=7,
            color='#4a4945', bbox=dict(facecolor='white', edgecolor='none', pad=1.5))
    ax.set_xlim(-.1, xs[-1]+w+.1); ax.set_ylim(-.1, y+h+.1); ax.axis('off')
    save(fig, 'fig_1_1.png')


# ---------------------------------------------------------------- Figure 3.1: the four samplers as a 2 x 2 design
def fig_3_1():
    fig, ax = plt.subplots(figsize=(15.8*CM, 6.8*CM))
    w, h, X, Y = 3.9, 1.6, [1.9, 6.0], [2.0, 0.2]
    cells = {(0, 0): ('Node sampling', 'like a user panel', 'no distortion (control)'),
             (1, 0): ('Time truncation', 'like a recent-search API', '↓ earlier returns hidden,\npersistence looks too low'),
             (0, 1): ('Random walk', 'like a crawler', '↑ busy pairs favoured,\npersistence looks too high'),
             (1, 1): ('Event sampling', 'like a 1% stream', '↑ busy pairs favoured\n↓ quiet windows lost, net too low')}
    for (i, j), (t, s, b) in cells.items():
        x, y = X[i], Y[j]
        box(ax, x, y, w, h, .1)
        ax.text(x+w/2, y+h-.28, t, ha='center', va='center', fontsize=9, weight='bold')
        ax.text(x+w/2, y+h-.6, s, ha='center', va='center', fontsize=7, style='italic', color=MUTED)
        ax.text(x+w/2, y+.5, b, ha='center', va='center', fontsize=7, linespacing=1.3)
    for i, t in enumerate(['History complete', 'History lost']): ax.text(X[i]+w/2, Y[0]+h+.25, t, ha='center', fontsize=8, weight='bold')
    for j, t in enumerate(['No sampling\nbias', 'Sampling\nbias']): ax.text(X[0]-.15, Y[j]+h/2, t, ha='right', va='center', fontsize=8, weight='bold')
    ax.set_xlim(0, 10.1); ax.set_ylim(0, 4.1); ax.axis('off')
    save(fig, 'fig_3_1.png')


# ---------------------------------------------------------------- Figures 5.1 and 5.7: observed against true persistence
KIND_COLOR = {'face-to-face': BLUE, 'Bluetooth': '#1baf7a', 'email': ORANGE, 'online': '#6250d6'}
MARKERS = ['o', 's', '^', 'D']


def graph_style(nets):
    """Colour by kind of graph, marker by rank of true persistence within the kind; the same for real graphs and copies."""
    n0, style = nets[nets.shuffled == 0], {}
    for kind in KIND_COLOR:
        for mk, (_, r) in zip(MARKERS, n0[n0.kind == kind].sort_values('rho_2', ascending=False).iterrows()):
            style[r.network] = (KIND_COLOR[kind], mk, r['name'], kind)
    return style


def observed_vs_true(pred, nets, shuffled, name):
    truth = nets[nets.shuffled == shuffled].set_index('network').rho_2
    style = graph_style(nets)
    o = pred[(pred.shuffled == shuffled) & (pred.method == 'observed')]
    fig, axes = plt.subplots(1, 4, figsize=(16*CM, 6.6*CM), sharey=True)
    for ax, arm in zip(axes, T.SAMPLERS):
        g = o[o.sampler == arm].groupby('network').rho_2
        m, lo, hi = g.mean()*100, g.min()*100, g.max()*100
        x = truth.reindex(m.index)*100
        ax.fill_between([0, 100], [0, 100], [100, 100], color='#f9eee8', zorder=0)
        ax.fill_between([0, 100], [0, 0], [0, 100], color='#e9f1fb', zorder=0)
        ax.plot([0, 100], [0, 100], color=EDGE, lw=1, zorder=1)
        ax.vlines(x, lo, hi, color='#9b9a96', lw=1, zorder=2)
        for net in m.index:
            c, mk, _, _ = style[net]
            ax.scatter(x[net], m[net], s=17, marker=mk, color=c, edgecolors='white', linewidths=.5, zorder=3)
        d = o[o.sampler == arm].groupby('network').err.mean().mean()
        ax.set_title(T.SAMPLER_NAME[arm]+'\n\n', loc='left')
        ax.text(0, 1.03, f'{SUB[arm]}\non average {"+" if d > 0 else ""}{de(d)} pp', transform=ax.transAxes, fontsize=7,
                color=MUTED, style='italic', va='bottom')
        ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect('equal'); ax.set_xticks([0, 50, 100]); ax.set_yticks([0, 50, 100])
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
    axes[0].set_ylabel('Observed persistence (%)')
    axes[0].text(4, 92, 'looks too high', fontsize=6.5, color='#c4512a')
    axes[0].text(96, 6, 'looks too low', fontsize=6.5, color=BLUE, ha='right')
    fig.subplots_adjust(wspace=.28)
    y0 = axes[0].get_position().y0
    fig.text(.5, y0 - .14, 'True persistence' + (' of the copy' if shuffled else '') + ' (%)', ha='center', fontsize=8)
    for xpos, kind in zip([.12, .35, .56, .76], KIND_COLOR):  # one small legend per kind of graph
        ks = [k for k, v in style.items() if v[3] == kind]
        hs = [plt.Line2D([], [], marker=style[k][1], ls='', color=style[k][0], mec='white', mew=.5, ms=5) for k in ks]
        lg = fig.legend(hs, [style[k][2] for k in ks], loc='upper left', bbox_to_anchor=(xpos, y0 - .2), fontsize=7,
                        title=kind[0].upper()+kind[1:], title_fontsize=7, alignment='left', handletextpad=.2, labelspacing=.3,
                        borderaxespad=0, borderpad=0)
        lg.get_title().set_color(KIND_COLOR[kind]); lg.get_title().set_fontweight('bold')
    save(fig, name)


# ---------------------------------------------------------------- Figure 5.2: which correction the walk answers match
def fig_5_2(pred, samples):
    walk = T.walk_classes(pred[pred.shuffled == 0], samples)
    cats = [('textbook', 'Textbook correction', BLUE), ('events', 'Weighted by events only', '#8fb8ea'),
            ('observed', 'No correction', EDGE), ('other', 'Other or invalid', GRID)]
    fig, ax = plt.subplots(figsize=(15.8*CM, 4.0*CM))
    for i, k in enumerate(T.LLMS):
        n = walk[walk.method == k].cls.replace('invalid', 'other').value_counts()
        y, left = 2-i, 0
        for key, _, col in cats:
            v = int(n.get(key, 0))
            if v:
                ax.barh(y, v, left=left, color=col, height=.62, edgecolor='white', lw=.8)
                if v >= 4: ax.text(left+v/2, y, str(v), ha='center', va='center', fontsize=7, color='white' if key == 'textbook' else INK)
            left += v
    ax.set_yticks([2, 1, 0]); ax.set_yticklabels([T.NAME[k] for k in T.LLMS]); ax.tick_params(axis='y', length=0)
    ax.set_xlim(0, 108); ax.set_xticks([0, 27, 54, 81, 108]); ax.set_xlabel('Answers under the random walk (of 108)')
    clean(ax, grid=None); ax.spines['left'].set_visible(False)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for *_, c in cats], [l for _, l, _ in cats], loc='upper center',
              bbox_to_anchor=(.45, -.42), ncol=4, fontsize=7, handlelength=1)
    save(fig, 'fig_5_2.png')


# ---------------------------------------------------------------- Figure 5.3: spread of the three answers to one sample
def fig_5_3(pred):
    real = pred[pred.shuffled == 0]
    fig, ax = plt.subplots(figsize=(16*CM, 5.4*CM))
    width = .24
    for j, k in enumerate(T.LLMS):
        sd = T.answer_spread(real, k).reindex(T.SAMPLERS)
        xs = [i+(j-1)*width for i in range(4)]
        ax.bar(xs, sd.values, width=width*.88, color=COLOR[k], label=T.NAME[k])
        for x, v in zip(xs, sd.values): ax.text(x, v+.4, de(v), ha='center', fontsize=6.5, color=MUTED)
    clean(ax, grid='y')
    ax.set_xticks(range(4)); ax.set_xticklabels([T.SAMPLER_NAME[a] for a in T.SAMPLERS])
    ax.set_ylabel('Answer spread (pp)'); ax.legend(loc='upper left', fontsize=7)
    save(fig, 'fig_5_3.png')


# ---------------------------------------------------------------- Figure 5.4: error per graph
def fig_5_4(pred, nets):
    d = pred[(pred.shuffled == 0) & pred.valid]
    truth = nets[nets.shuffled == 0].set_index('network').rho_2
    name = dict(zip(nets.network, nets.name))
    order = list(truth.sort_values().index)
    methods = [('observed', 0.0, 'o', 'Observed persistence'), ('mle', .27, 's', 'MLE'), ('gpt_6_sol', -.27, 'o', 'GPT-6 Sol')]
    fig, axes = plt.subplots(1, 4, figsize=(16*CM, 9*CM), sharey=True)
    for ax, arm in zip(axes, T.SAMPLERS):
        ax.axvline(0, color=INK, lw=.7, zorder=1)
        sub = d[d.sampler == arm]
        for key, off, mk, _ in methods:
            g = sub[sub.method == key].groupby('network').err
            mean, lo, hi = g.mean(), g.min(), g.max()
            for i, s in enumerate(order):
                if key != 'observed': ax.plot([max(lo[s], -42), min(hi[s], 47)], [i+off, i+off], color=COLOR[key], alpha=.45, lw=1, zorder=2)
                ax.plot(mean[s], i+off, mk, ms=3.6 if key != 'observed' else 3.4, color=COLOR[key],
                        mfc='white' if key == 'observed' else COLOR[key], mew=.9, zorder=3)
        ax.set_xlim(-42, 47); ax.set_xticks([-30, 0, 30]); ax.set_xticks([-15, 15], minor=True); ax.xaxis.set_major_formatter(MINUS)
        ax.grid(axis='x', which='both', color=GRID, lw=.6); ax.set_axisbelow(True)
        ax.set_title(f'{T.SAMPLER_NAME[arm]}\n', loc='left')
        ax.text(0, 1.015, SUB[arm], transform=ax.transAxes, fontsize=7, color=MUTED, style='italic', va='bottom')
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([f'{name[s]} · {100*truth[s]:.0f}%' if truth[s] >= .01 else f'{name[s]} · {de(100*truth[s])}%' for s in order])
    axes[0].invert_yaxis(); axes[0].tick_params(axis='y', length=0)
    fig.text(.5, .0, 'Estimate minus true persistence (pp)', ha='center', fontsize=7.5, color=MUTED)
    hs = [plt.Line2D([], [], marker=mk, ls='', color=COLOR[k], mfc='white' if k == 'observed' else COLOR[k], ms=4.5) for k, _, mk, _ in methods]
    fig.legend(hs + [plt.Line2D([], [], color=MUTED, lw=1, alpha=.6)], [l for *_, l in methods] + ['Range over samples and answers'],
               loc='lower center', ncol=4, bbox_to_anchor=(.5, -.07), fontsize=7)
    fig.subplots_adjust(wspace=.1, bottom=.13)
    save(fig, 'fig_5_4.png')


# ---------------------------------------------------------------- Figure 5.5: what makes a graph hard
def fig_5_5(pred):
    prop = pd.read_csv(T.DATA/'network_properties.csv')
    panels = [('node', 'nodes', 'Nodes (log)', True), ('walk', 'events_per_pair', 'Events per pair (log)', True),
              ('truncation', 'abs_early_late_mismatch_2', 'Error of extrapolating\nfrom the three late windows (pp)', False),
              ('event', 'rho2', 'True persistence (%)', False)]
    fig, axes = plt.subplots(2, 4, figsize=(16*CM, 10.5*CM))
    for r, shuf in enumerate((0, 1)):
        q = pred[(pred.shuffled == shuf) & pred.valid & pred.method.isin(T.FIVE)]
        med = q.groupby(['method', 'sampler', 'network'])['abs'].mean().groupby(['sampler', 'network']).median().unstack('sampler')
        net = prop[prop.shuffled == shuf].set_index('network')
        for c, (arm, col, xl, log) in enumerate(panels):
            ax = axes[r, c]
            x = net[col].reindex(med.index)*(100 if col in ('abs_early_late_mismatch_2', 'rho2') else 1)
            y = med[arm]
            rr = T.spearman(x, y)
            on = x.index.isin(T.ONLINE)
            ax.scatter(x[~on], y[~on], s=14, color=BLUE, edgecolors='white', linewidths=.5, zorder=3, label='Other graphs')
            ax.scatter(x[on], y[on], s=14, color=ORANGE, edgecolors='white', linewidths=.5, zorder=3, label='Online platforms')
            if log: ax.set_xscale('log'); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
            else: ax.xaxis.set_major_formatter(MINUS)
            ax.yaxis.set_major_formatter(MINUS)
            ax.set_title((f'{T.SAMPLER_NAME[arm]}\n' if r == 0 else '') + f'r = {de(rr, 2) if rr < 0 else "+"+de(rr, 2)}', fontsize=8)
            if r == 1: ax.set_xlabel(xl, fontsize=7)
            clean(ax, grid='y')
        axes[r, 0].set_ylabel(('Real graphs' if r == 0 else 'Time-shuffled copies') + '\nmedian error (pp)', fontsize=7.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=2, bbox_to_anchor=(.5, -.1), fontsize=7)
    fig.subplots_adjust(wspace=.35, hspace=.45)
    save(fig, 'fig_5_5.png')


# ---------------------------------------------------------------- Figure 5.6: true persistence for 2 to 20 windows
def fig_5_6(nets):
    w = pd.read_csv(T.DATA/'windows.csv')
    w = w[w.shuffled == 0]
    name = dict(zip(nets.network, nets.name))
    fig, ax = plt.subplots(figsize=(15.8*CM, 8.6*CM))
    ax.axvline(5, color=MUTED, lw=.8, ls=(0, (3, 2)), zorder=1)
    ax.text(5.2, 101, 'five windows\n(this thesis)', fontsize=6.5, color=MUTED, va='top')
    end = {}
    for k, g in w.groupby('network'):
        g = g.sort_values('windows')
        ax.plot(g.windows, 100*g.rho_2, '-', color=ORANGE if k in T.ONLINE else BLUE, lw=1.1, marker='o', ms=2.4, zorder=3)
        end[k] = 100*g.rho_2.iloc[-1]
    ys = []
    for k, v in sorted(end.items(), key=lambda t: t[1]):                        # labels at the right, without overlap
        ys.append(max(v, ys[-1]+3.6) if ys else v)
        ax.text(20.5, ys[-1], name[k], fontsize=6.2, va='center', color=ORANGE if k in T.ONLINE else BLUE)
    ax.set_xticks([2, 3, 4, 5, 6, 8, 10, 12, 15, 20]); ax.set_xlim(1.5, 20.3); ax.set_ylim(0, 100)
    ax.set_xlabel('Number of time windows'); ax.set_ylabel('True persistence (%)'); ax.yaxis.set_major_formatter(MINUS)
    clean(ax, grid='y')
    save(fig, 'fig_5_6.png')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pred, nets, samples = T.load()
    fig_1_1()
    fig_3_1()
    observed_vs_true(pred, nets, 0, 'fig_5_1.png')
    fig_5_2(pred, samples)
    fig_5_3(pred)
    fig_5_4(pred, nets)
    fig_5_5(pred)
    fig_5_6(nets)
    observed_vs_true(pred, nets, 1, 'fig_5_7.png')
    print(f'Figures written to {OUT}')


if __name__ == '__main__':
    main()
