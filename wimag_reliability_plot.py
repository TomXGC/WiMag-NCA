"""Plot the held-out WiMag-NCA predictions and the observed 20 m failure rate."""

from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd


INK = '#10334F'
MUTED = '#47647B'
TEAL = '#007670'
RUST = '#B94B1B'
GRID = '#D9E5EA'


def _font():
    families = set(font_manager.get_font_names())
    for name in ('Microsoft YaHei', 'Noto Sans CJK SC', 'Source Han Sans SC',
                 'PingFang SC', 'WenQuanYi Micro Hei', 'SimHei', 'Arial Unicode MS'):
        if name in families:
            return name
    raise RuntimeError('请先安装支持中文的字体，例如 Noto Sans CJK SC。')


def _axes(fig, left, width):
    ax = fig.add_axes([left, .184, width, .554])
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=.8)
    ax.spines[['top', 'left', 'right']].set_visible(False)
    ax.spines['bottom'].set_color('#8DA6B4')
    ax.tick_params(axis='both', length=0, pad=7, colors=MUTED, labelsize=12)
    return ax


def _draw(samples, groups, rho):
    fig = Figure(figsize=(14.4, 8.1), facecolor='white')
    FigureCanvasAgg(fig)
    a, b = .083, .677
    fig.text(a, .957, '邻居空间离散程度与实际定位误差', fontsize=24, fontweight='bold',
             va='top', color=INK)
    fig.text(a, .882, f'五折交叉验证，共 {len(samples):,} 次定位。计算 U 只需要参考点的坐标和权重，'
             '真实位置仅用于检验预测。', fontsize=14, color=MUTED, va='top')
    fig.text(a, .779, '每个点代表一次定位', fontsize=16, color=INK, fontweight='bold')
    fig.text(.583, .779, f'Spearman ρ = {rho:.3f}', fontsize=15, color=TEAL,
             fontweight='bold', ha='right')
    fig.text(b, .779, '定位误差超过 20 米的比例', fontsize=16, color=INK, fontweight='bold')

    ax = _axes(fig, a, .5)
    ax.scatter(samples.u, samples.distance, s=26, linewidths=0, alpha=.50, color=TEAL)
    xmax = max(1., samples.u.max() * 1.045)
    ax.set_xlim(-.012 * xmax, xmax)  # Leave room for dots at or very near zero.
    ax.set_ylim(0, max(25., samples.distance.max() * 1.055))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 5, 10]))
    ax.axhline(20, linestyle=(0, (5, 3)), linewidth=1.55, color=RUST)
    ax.set_xlabel('邻居空间离散程度 U（米）', labelpad=15)
    ax.set_ylabel('实际定位误差（米）', labelpad=12)

    right = _axes(fig, b, .282)
    rates = groups.over20_rate.to_numpy()
    target = min(1., max(.05, rates.max() * 1.23))
    step = next(s for s in (.01, .02, .05, .1, .2) if 5 * s >= target)
    upper = min(1., np.ceil(target / step) * step)
    right.set_ylim(0, upper)
    right.set_yticks(np.arange(0., upper + step * .1, step))
    right.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))
    bars = right.bar(groups.quartile, rates, width=.60, color=TEAL)
    for bar, rate in zip(bars, rates):
        right.annotate(f'{rate:.1%}', xy=(bar.get_x() + bar.get_width() / 2, rate),
                       xytext=(0, 6), textcoords='offset points', ha='center',
                       va='bottom', fontsize=13, color=INK, fontweight='bold')
    labels = [f'第 {int(g.quartile)} 组\n{int(g.over20_count)}/{int(g.n)}'
              for g in groups.itertuples()]
    right.set_xticks(groups.quartile, labels)
    right.set_xlabel('按 U 从低到高分为四组', labelpad=12)
    return fig


def plot_reliability(directory):
    """Read the three analysis tables, cross-check their denominators and render."""
    directory = Path(directory)
    samples = pd.read_csv(directory / 'reliability.csv')
    groups = pd.read_csv(directory / 'quartiles.csv').sort_values('quartile')
    corr = pd.read_csv(directory / 'correlations.csv')
    rho = float(corr.loc[corr.scope == 'all', 'spearman'].item())
    if not np.isfinite(samples[['u', 'distance']].to_numpy()).all() or not np.isfinite(rho):
        raise ValueError('Non-finite distance, uncertainty or correlation.')
    counts = samples.groupby('quartile').distance
    np.testing.assert_array_equal(groups.quartile, [1, 2, 3, 4])
    np.testing.assert_array_equal(groups.n, counts.size())
    np.testing.assert_array_equal(groups.over20_count, counts.apply(lambda x: (x > 20).sum()))
    np.testing.assert_allclose(groups.over20_rate, groups.over20_count / groups.n, atol=1e-6)
    output = directory / 'fig3_reliability.png'
    with mpl.rc_context({'font.family': _font(), 'axes.unicode_minus': False,
                         'axes.labelsize': 14, 'axes.labelcolor': INK}):
        fig = _draw(samples, groups, rho)
        fig.savefig(output, dpi=300, facecolor='white')
        fig.clear()
    return output


if __name__ == '__main__':
    print(plot_reliability(Path(__file__).resolve().parent / 'results_wimag_studies'))
