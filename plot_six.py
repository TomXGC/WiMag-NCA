"""Render the six-channel presentation charts from held-out results only."""
import argparse
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from wimag_reliability_plot import _font, INK, MUTED, GRID, TEAL, RUST

FULL = 'WiMag-NCA-6'
BLUE = '#3261A1'
COLORS = {FULL: TEAL, 'MLP': BLUE, 'ModernNCA': '#8461A3', 'RBF-SVR': '#BA591F'}


def chart(size):
    fig = Figure(figsize=size, facecolor='white')
    FigureCanvasAgg(fig)
    return fig


def panel(fig, rect):
    ax = fig.add_axes(rect)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=GRID, lw=.85)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=12)
    return ax


def distribution(distances):
    n = len(distances)
    counts = distances.le(20).sum()
    fig = chart((13, 5.7))
    fig.text(.045, .91, '四种方法的累计定位命中率', color=INK, size=21, weight='bold')
    fig.text(.045, .83, f'同一批 {n} 次折外预测，误差上限相同时，曲线越高表示达标次数越多。', color=MUTED, size=13)
    ax = panel(fig, [.083, .18, .54, .58])
    limit = np.ceil(distances.max().max() / 10) * 10
    ax.set(xlim=(0, limit), ylim=(0, 1.03))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel('定位误差上限（米）', labelpad=10, fontsize=13, color=INK)
    ax.axvline(20, color=MUTED, lw=1.2, ls='--')
    ax.tick_params(axis='x', colors=MUTED)
    for i, (name, color) in enumerate(COLORS.items()):
        x = np.sort(distances[name].to_numpy())
        ax.step(np.r_[0, x, limit], np.r_[np.arange(n + 1) / n, 1.], where='post',
                lw=2.25 if name == FULL else 1.55, color=color, zorder=5-i)
        ax.scatter(20, counts[name]/n, s=65, c=color, edgecolor='white', zorder=6)
        y = .625 - i * .10
        fig.text(.675, y, name.replace('-6', ''), color=color, size=14, weight='bold')
        fig.text(.87, y, f'{counts[name]} 次', ha='right', size=13, color=INK)
        fig.text(.96, y, f'{counts[name]/n:.1%}', ha='right', size=13, color=INK)
    fig.text(.675, .735, '误差不超过 20 米', size=16, color=INK, weight='bold')
    fig.text(.675, .18, f'WiMag-NCA 比 ModernNCA 多命中 {counts[FULL]-counts["ModernNCA"]} 次',
             color=TEAL, size=12.5, weight='bold')
    return fig


def diagnostics(scores, samples):
    fig = chart((14, 6.2))
    a = panel(fig, [.063, .24, .402, .53])
    b = panel(fig, [.559, .24, .403, .53])
    fig.text(.043, .91, '打分方式与平均定位误差', size=19, color=INK, weight='bold')
    fig.text(.536, .91, '邻居离散度与实际定位误差', size=19, color=INK, weight='bold')
    for i, (name, label, color) in enumerate([('linear', '线性打分', BLUE), (FULL, '非线性打分', TEAL)]):
        bars = a.bar(scores.index + (i-.5)*.39, scores[name], width=.36, color=color, label=label)
        a.bar_label(bars, fmt='%.1f', padding=3, fontsize=10, color=color)
    a.set_xticks(scores.index, [f'第 {i} 折' for i in scores.index])
    a.set_ylabel('平均定位误差（米）', color=INK, fontsize=12, labelpad=8)
    a.set_ylim(0, scores.max().max()*1.15)
    a.margins(x=.025)
    a.legend(loc='lower left', bbox_to_anchor=(0, 1.015), ncol=2, borderaxespad=0,
             frameon=False, fontsize=12, labelcolor=INK, handlelength=1.3)
    avg = scores.mean()
    fig.text(.043, .083, f'五折均值从 {avg.linear:.2f} 米降至 {avg[FULL]:.2f} 米，降幅 {1-avg[FULL]/avg.linear:.2%}。',
             size=13, color=TEAL, weight='bold')
    rho = samples.u.corr(samples.distance, method='spearman')
    fig.text(.536, .81, f'{len(samples)} 次定位    Spearman ρ = {rho:.4f}', size=13, color=MUTED)
    b.scatter(samples.u, samples.distance, s=15, c=TEAL, alpha=.46, linewidths=0)
    b.axhline(20, ls='--', lw=1, color=RUST)
    b.text(.98, 20, '20 米', transform=b.get_yaxis_transform(), ha='right', va='bottom', color=RUST, size=11)
    b.set_xlim(left=-1)
    b.set_ylim(bottom=0)
    b.set_ylabel('定位误差（米）', fontsize=12, color=INK, labelpad=6)
    b.set_xlabel('邻居离散度 U（米）', fontsize=12, color=INK, labelpad=7)
    rates = samples.distance.gt(20).groupby(samples.quartile).mean()
    fig.text(.536, .077, '按 U 从低到高分组，误差超过 20 米的比例依次为', color=MUTED, size=12)
    fig.text(.536, .028, '    /    '.join(f'{v:.2%}' for v in rates), size=12, color=TEAL, weight='bold')
    return fig


def render(directory):
    oof = pd.read_csv(directory/'oof_predictions.csv', usecols=['row_id', 'model', 'distance'])
    distances = oof.pivot(index='row_id', columns='model', values='distance')[list(COLORS)]
    samples = pd.read_csv(directory/'reliability.csv', usecols=['row_id', 'distance', 'u', 'quartile'])
    samples = samples.set_index('row_id', verify_integrity=True).sort_index()
    scores = pd.read_csv(directory/'fold_metrics.csv').pivot(index='fold', columns='model', values='mae')
    scores = scores[['linear', FULL]]
    if len(distances) != 957 or not samples.index.equals(distances.index) or len(scores) != 5:
        raise ValueError('Expected 957 aligned test scans and five folds')
    np.testing.assert_allclose(samples.distance, distances[FULL], atol=1e-10)
    with mpl.rc_context({'font.family': _font(), 'axes.unicode_minus': False}):
        distribution(distances).savefig(directory/'distribution.png', dpi=300)
        diagnostics(scores, samples).savefig(directory/'diagnostics.png', dpi=300)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/'results_six')
    render(parser.parse_args().out)
