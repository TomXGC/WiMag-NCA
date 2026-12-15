"""Visual comparisons aligned with the metrics from the B1 course report."""
from pathlib import Path
import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from wimag_reliability_plot import INK, MUTED, TEAL, RUST, GRID, _font

def page(title, sub):
    fig=Figure(figsize=(14.4,8.1),facecolor='white')
    FigureCanvasAgg(fig)
    fig.text(.064,.951,title,va='top',fontsize=24,color=INK,fontweight='bold')
    fig.text(.064,.865,sub,va='top',fontsize=14,color=MUTED)
    return fig

def axes(fig,rect,horizontal):
    ax=fig.add_axes(rect)
    ax.set_axisbelow(True)
    ax.grid(axis='x' if horizontal else 'y',color=GRID,lw=.85)
    ax.tick_params(axis='both',length=0,pad=8,colors=MUTED,labelsize=13)
    ax.spines[:].set_visible(False)
    return ax

def features(s):
    rows=['drop_common','drop_strong','drop_difference']
    fig=page('强信号重合对定位的贡献最大',
             '每次只去掉一组 Wi-Fi 特征。图中数字表示误差相对完整模型的变化，正值表示定位变差。')
    keys=['mae_mean','rmse_mean','p90']
    for i,(name,col) in enumerate(zip(['平均误差','平面 RMSE','P90 误差'],keys)):
        ax=axes(fig,[.236+.251*i,.215,.223,.45],True)
        x=s.loc[rows,col]-s.loc['full',col]
        ax.set_xlim(-1.8,5.4)
        ax.set_xticks([-1,0,1,2,3,4])
        ax.set_ylim(-.53,2.53)
        ax.set_yticks([2,1,0],['去掉共同热点','去掉强信号重合','去掉强度差'] if not i else ['','',''])
        ax.tick_params(axis='y',labelsize=15,colors=INK,pad=19)
        ax.axvline(0,color=MUTED,lw=1.1)
        for y,value in zip([2,1,0],x):
            color=RUST if value>0 else TEAL
            ax.barh(y,value,height=.37,color=color)
            ax.text(value + (.12 if value>=0 else -.12),y,f'{value:+.2f}',ha='left' if value>=0 else 'right',
                    va='center',fontweight='bold',color=color,fontsize=14)
        ax.set_title(name+'（米）',pad=42,color=INK,fontsize=16,fontweight='bold')
        ax.text(.5,1.045,f'完整模型 {s.loc["full",col]:.2f} 米',ha='center',
                color=MUTED,fontsize=13,transform=ax.transAxes)
    fig.text(.064,.078,'平均误差和 RMSE 取五折均值，P90 由全部 957 次测试合并计算。各项差值在四舍五入之前计算。',color=MUTED,fontsize=13)
    return fig

def scoring(s,f):
    gain=1-s.loc['full','mae_mean']/s.loc['linear','mae_mean']
    fig=page('五折中，非线性打分的平均定位误差都更低',
             f'保持相同的 11 项输入、温度网络和训练设置。加入 24 个隐藏单元和 SiLU 激活后，平均误差降低 {gain:.2%}。')
    a=axes(fig,[.104,.209,.454,.466],False)
    b=axes(fig,[.653,.209,.304,.466],False)
    a.set_title('各折平均定位误差（米）',fontsize=16,color=INK,fontweight='bold',pad=18)
    b.set_title('全部测试的 P90 误差（米）',fontsize=16,color=INK,fontweight='bold',pad=18)
    for ax in [a,b]:
        ax.set_ylim(0,22 if ax is a else 36)
        ax.set_yticks(range(0,21,5) if ax is a else range(0,36,10))
    for j,(model,color,label) in enumerate([('linear','#64839C','线性打分  11 → 1'),
                                           ('full',TEAL,'非线性打分  11 → 24 → 1')]):
        vals=f[f.model==model].sort_values('fold')
        bars=a.bar(vals.fold+(j-.5)*.36,vals.mae,.336,color=color,label=label)
        a.bar_label(bars,fmt='%.1f',fontsize=11,padding=4,color=INK)
        bars=b.bar([j],[s.loc[model,'p90']],width=.55,color=color)
        b.bar_label(bars,fmt='%.2f',fontsize=15,fontweight='bold',padding=5,color=INK)
    a.set_xticks(range(1,6),[f'第 {i} 折' for i in range(1,6)])
    b.set_xlim(-.65,1.65)
    b.set_xticks([0,1],['线性打分','非线性打分'])
    fig.legend(loc='upper center',bbox_to_anchor=(.50,.827),ncol=2,frameon=False,fontsize=13,labelcolor=INK)
    fig.text(.064,.071,'两个版本都保留自适应温度和 Softmax 归一化。这里的“线性”仅指计算匹配分数的那一层。',color=MUTED,fontsize=13)
    return fig

def plot_comparisons(directory):
    directory=Path(directory)
    summary=pd.read_csv(directory/'summary.csv').set_index('model')
    folds=pd.read_csv(directory/'fold_metrics.csv')
    with mpl.rc_context({'font.family':_font(),'axes.unicode_minus':False}):
        for name,fig in [('fig1_feature_ablation',features(summary)),('fig2_scorer',scoring(summary,folds))]:
            fig.savefig(directory/(name+'.png'),dpi=300,facecolor='white')
            fig.clear()

if __name__=='__main__':
    plot_comparisons(Path(__file__).resolve().parent/'results_wimag_studies')
