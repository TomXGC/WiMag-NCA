"""Verify and summarize saved WiMag-NCA-7 predictions without training."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_wimag_studies import reliability, write_table
from ilc_baselines import planar_scores
from ilc_data import checksum
from run_wimag7 import FULL, MAIN, OUT, VARIANTS

LABELS = {
    FULL: 'WiMag-NCA 七维版', 'original_11': '原版 11 维',
    'masked_11': '11 维中四项置零', 'drop_common': '去共同热点',
    'drop_strong': '去强信号重合', 'no_magnetic': '去地磁',
    'fixed_beta': '固定 β = 1', 'planar_mse': '仅用平面 MSE',
    'linear': '线性打分',
}


def check_data(out, info, full_name=FULL, main=MAIN, variants=VARIANTS):
    for name, digest in info['artifacts'].items():
        if checksum(out/name) != digest:
            raise ValueError(f'Changed run artifact: {name}')
    oof = pd.read_csv(out/'oof_predictions.csv', float_precision='round_trip')
    assert set(oof.model) == set(main) | set(variants) | set(info['controls'])
    assert np.isfinite(oof.select_dtypes('number').values).all()
    assert oof.groupby('model').size().eq(957).all()
    samples = oof[oof.model == full_name].set_index('row_id', verify_integrity=True).sort_index()
    assert samples.index.tolist() == list(range(957))
    for _, rows in oof.groupby('model'):
        a = rows.set_index('row_id', verify_integrity=True).sort_index()
        keys = ['trace', 'point', 'x', 'y', 'fold']
        pd.testing.assert_frame_equal(samples[keys], a[keys])
    for f in info['folds']:
        test = samples.index[samples.fold == f['fold']]
        np.testing.assert_array_equal(test, f['test'])
        for tr, te in [('outer', 'test'), ('fit', 'validation')]:
            for k in ('trace', 'point'):
                assert set(samples.loc[f[tr], k]).isdisjoint(samples.loc[f[te], k])
    return oof, samples


def summarize(oof, info, full_name=FULL):
    rows = []
    for (model, fold), g in oof.groupby(['model', 'fold'], sort=False):
        y = g[['x', 'y']].values
        pred = g[['pred_x', 'pred_y']].values
        d = np.linalg.norm(pred-y, axis=1)
        np.testing.assert_allclose(d, g.distance, rtol=0, atol=1e-10)
        m = planar_scores(y, pred)
        np.testing.assert_allclose(m['r2'], 1 - (d*d).sum()/np.square(y-y.mean(0)).sum())
        within = {f'within_{k}m': (d <= k).mean() for k in (2, 5, 10)}
        rows.append(dict(model=model, fold=fold, n=len(d), **m, **within, p90=np.quantile(d,.9),
                         over20=int((d > 20).sum()), excess20=np.maximum(d-20,0).mean()))
    detail = pd.DataFrame(rows)
    assert detail.groupby('model').size().eq(5).all()
    full = detail[detail.model == full_name].set_index('fold')
    for k in ['mae', 'rmse', 'p90', 'r2']:
        detail['delta_'+k] = detail[k] - detail.fold.map(full[k])
    by = detail.groupby('model')
    summary = by[['mae', 'rmse', 'r2', 'within_2m', 'within_5m', 'within_10m', 'excess20']].agg(['mean', 'std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    distances = oof.pivot(index='row_id', columns='model', values='distance')
    summary['pooled_mae'] = distances.mean()
    summary['p90'] = distances.quantile(.9)
    for threshold in (2,5,10,20):
        summary[f'hits_{threshold}m'] = distances.le(threshold).sum()
    summary['over20'] = distances.gt(20).sum()
    summary['over20_rate'] = distances.gt(20).mean()
    assert summary.over20.eq(by.over20.sum()).all()
    for k in ['mae_mean','rmse_mean','p90','r2_mean','over20']:
        summary['delta_'+k] = summary[k] - summary.loc[full_name,k]
    summary['folds_lower_mae_than_7'] = by.delta_mae.apply(lambda a: (a<0).sum())
    summary['folds_higher_mae_than_7'] = by.delta_mae.apply(lambda a: (a>0).sum())
    assert np.isfinite(summary.values).all()
    specs = info['variants']
    params = info.get('control_params', {name:417 for name in info['controls']})
    summary['params'] = [specs[m]['parameters'] if m in specs else params[m] if m in params
                         else '基线未统计' for m in summary.index]
    return detail, summary


def report(out, s, info):
    q = pd.read_csv(out/'quartiles.csv')
    rho = pd.read_csv(out/'correlations.csv').iloc[0].spearman
    def table(names):
        lines = ['| 模型 | 平均误差 ± 折间标准差（米） | RMSE（米） | R² | P90（米） | 10 米内 | 超过 20 米 |',
                 '|---|---:|---:|---:|---:|---:|---:|']
        for name in names:
            v = s.loc[name]
            lines.append(f'| {LABELS.get(name,name)} | {v.mae_mean:.3f} ± {v.mae_std:.3f} | '
                         f'{v.rmse_mean:.3f} | {v.r2_mean:.4f} | {v.p90:.3f} | {v.hits_10m} | {v.over20} |')
        return '\n'.join(lines)

    full = s.loc[FULL]
    top = s.loc[MAIN[:-1]].mae_mean.idxmin()
    reduction = 100*(1-full.mae_mean/s.loc[top].mae_mean)
    best = s.loc[list(VARIANTS)].mae_mean.idxmin()
    u_ref = Path(__file__).parent/'reference/studies/correlations.csv'
    u_note = ''
    if u_ref.exists():
        prior = pd.read_csv(u_ref).query("scope == 'all'").iloc[0].spearman
        u_note = f'原 11 维版存档中的相关系数为 {prior:.4f}。'
    controls = []
    if info['controls']:
        controls = [
            '', '## 输入维度对照', '', table(info['controls']+[FULL]), '',
            '相对原 11 维版，七维版平均误差变化 '
            f"{-s.loc['original_11'].delta_mae_mean:+.3f} 米，P90 变化 "
            f"{-s.loc['original_11'].delta_p90:+.3f} 米。相对四项置零版，平均误差变化 "
            f"{-s.loc['masked_11'].delta_mae_mean:+.3f} 米，P90 变化 "
            f"{-s.loc['masked_11'].delta_p90:+.3f} 米。置零版保留原网络宽度。"
            '真正删列后，第一层的尺寸和初始化会改变，即使固定种子，结果也可能略有差异。'
        ]
    report_lines = [
        '# WiMag-NCA 七维输入复测', '',
        f'在原有五折上，七维版平均误差为 {full.mae_mean:.3f} 米。相对平均误差最低的基线 {top}，'
        f'降幅为 {reduction:.2f}%，五折中有 {s.loc[top].folds_higher_mae_than_7} 折更低。',
        '', '## 主实验', '', table(MAIN), '',
        '七维版保留一项共同热点、两项强信号重合、同机型标记和三项地磁差异。'
        '同机型标记在本数据中恒为 1。打分器为 7 → 24 → 1，温度网络为 7 → 8 → 1，'
        '参数共 216 + 73 = 289，相比原版的 417 个减少了 30.7%。',
        *controls,
        '', '## 逐项消融', '', table(list(VARIANTS)), '',
        f'平均误差最低的设置是「{LABELS[best]}」，为 {s.loc[best].mae_mean:.3f} 米。'
        f"改为线性打分，平均误差变化 {s.loc['linear'].delta_mae_mean:+.3f} 米。"
        f"去掉强信号重合，平均误差变化 {s.loc['drop_strong'].delta_mae_mean:+.3f} 米。",
        '',
        '每行仅相对七维版改一项。两组 Wi-Fi 消融在两网络输入前将指定通道置零，'
        '去地磁沿用原实验的缩维方式，输入缩至 4 维。线性组保留温度网络，参数总数为 80。'
        '各组独立重训，效果不可累加。CSV 中的 delta 列按对照减七维版计算。',
        '', '## 预测可靠性', '',
        f'邻居空间离散度 U 与实际误差的 Spearman 秩相关为 {rho:.4f}。{u_note}'
        '按 U 从低到高分四组，超过 20 米的比例依次为 '
        + '、'.join(f'{v:.2%}' for v in q.over20_rate)+'。'
        + ('各组大误差率未随 U 单调升高。' if not q.over20_rate.is_monotonic_increasing else '')
        + '分组用于事后分析，不能当作单次定位的置信半径。',
        '', '## 评测范围', '',
        '杭州西溪银泰城 B1，159 条路线、364 个位置、957 次定位。按路线五折，种子 42，'
        '剔除训练侧同址记录，基线在训练侧选参。七维模型沿用 35 轮、批量 256、AdamW 学习率 0.025。'
        '平均误差、RMSE 和两轴方差加权 R² 取五折等权均值，P90 和命中次数合并全部折外预测。'
        '大误差严格指距离超过 20 米。',
        '', '**解释范围**　四项特征的移除依据来自此前同一批路线的消融结果。'
        '本轮属于探索性复测，尚未在全新路线或其他商场上独立验证，也未做统计显著性检验。',
    ]
    (out/'report_summary.md').write_text('\n'.join(report_lines)+'\n', encoding='utf8')


def analyze(out):
    out = Path(out)
    info = json.loads((out/'run_manifest.json').read_text(encoding='utf8'))
    oof, samples = check_data(out, info)
    detail, summary = summarize(oof, info)
    write_table(out, 'fold_metrics', detail)
    tables = {'main_results': MAIN, 'ablation_results': list(VARIANTS),
              'version_comparison': info['controls']+[FULL],
              'summary': list(dict.fromkeys(MAIN+list(VARIANTS)+info['controls']))}
    for name, models in tables.items():
        write_table(out, name, summary.loc[models].reset_index())
    reliability(oof[oof.model==FULL], out, samples=samples, reported=info)
    report(out, summary, info)
    print(summary.loc[tables['summary'], ['mae_mean','mae_std','rmse_mean','r2_mean','p90',
                                        'hits_10m','over20','params']].round(5).to_string())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=OUT)
    analyze(p.parse_args().out)

