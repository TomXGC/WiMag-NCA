"""Audit all folded predictions. Summarize means per fold and tails over all scans."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_wimag7 as old
from run_fusion import OUT, MAIN, FULL, CONTROL, VARIANTS
from analyze_wimag7 import check_data, summarize
from analyze_wimag_studies import reliability, write_table
from ilc_data import checksum

LABELS = {FULL:'WiMag-NCA 新融合', CONTROL:'原七维直接拼接', 'drop_common':'去共同热点',
          'drop_strong':'去强信号重合', 'no_magnetic':'去地磁', 'fixed_beta':'固定逆温度',
          'planar_mse':'仅用平面 MSE', 'linear':'线性打分', 'no_map':'去空间平滑',
          'no_gate':'去 Wi-Fi 门控'}
N_BOOT = 5000


def bootstrap(oof, replicates=N_BOOT, *, full=FULL):
    """Paired, by whole test route, stratified within each fold. Models not refit."""
    rng = np.random.default_rng(42)
    frame = oof.pivot(index=['fold','trace','row_id'], columns='model', values='distance')
    delta = frame.subtract(frame[full], axis=0)
    means = []
    estimates = []
    for _, part in delta.groupby(level='fold'):
        tr = part.groupby(level='trace')
        n = tr.ngroups
        counts = rng.multinomial(n, np.ones(n)/n, size=replicates)
        means.append((counts @ tr.sum().values)/(counts @ tr.size().values[:, None]))
        estimates.append(part.mean().values)
    dist = np.mean(means, axis=0)
    lower, upper = np.quantile(dist, [.025,.975], axis=0)
    return pd.DataFrame(dict(model=frame.columns, delta_mae=np.mean(estimates, axis=0),
                             lower95=lower, upper95=upper, n_replicates=replicates)).set_index('model')


def compare_archive(out, oof, info, previous):
    parent = previous/'run_manifest.json'
    if not parent.exists():
        return None
    orig = json.loads(parent.read_text(encoding='utf8'))
    if orig['snapshot'] != info['snapshot']:
        return None
    path = previous/'oof_predictions.csv'
    if checksum(path) != orig['artifacts'][path.name]:
        raise ValueError('Seven-channel archive does not match its saved hash')
    archive = pd.read_csv(path, float_precision='round_trip')
    rows = []
    for name in MAIN[:-1]+[CONTROL, 'no_magnetic']:
        key = old.FULL if name == CONTROL else name
        def by_sample(data, model):
            return data[data.model==model].set_index('row_id', verify_integrity=True).sort_index()
        a, b = by_sample(oof, name), by_sample(archive,key)
        pd.testing.assert_frame_equal(a[['fold','trace','x','y']], b[['fold','trace','x','y']])
        diff = np.abs(a[['pred_x','pred_y']].values-b[['pred_x','pred_y']].values)
        rows.append(dict(model=name, archived_model=key, n=len(a), max_abs_coordinate_delta=diff.max()))
    write_table(out, 'reproduction_check', pd.DataFrame(rows))
    return max(row['max_abs_coordinate_delta'] for row in rows)


def compare(s, *, full=FULL):
    others = s.drop(index=full)
    wins = pd.DataFrame({key: s.loc[full, key] < others[key] for key in ('mae_mean','rmse_mean','p90')})
    wins['r2_mean'] = s.loc[full,'r2_mean'] > others.r2_mean
    wins['wins'] = wins.sum(axis=1)
    wins['all_four'] = wins.wins.eq(4)
    return wins


def report(out, info, scores, boot, wins, delta_ref):
    s = scores.loc
    full = s[FULL]
    top = s[MAIN[:-1]].mae_mean.idxmin()
    others = list(VARIANTS)[1:]
    losers = [LABELS[m] for m in others if wins.loc[m,'all_four']]
    better = [LABELS[m] for m in others if wins.loc[m,'wins']==0]
    q = pd.read_csv(out/'quartiles.csv')
    rho = pd.read_csv(out/'correlations.csv').iloc[0].spearman

    def table(models):
        lines = ['| 设置 | 平均误差 ± 折间标准差（米） | RMSE（米） | R² | P90（米） | 超过 20 米 |',
                 '|---|---:|---:|---:|---:|---:|']
        for m in models:
            a = s[m]
            lines.append(f'| {LABELS.get(m,m)} | {a.mae_mean:.4f} ± {a.mae_std:.3f} | '
                         f'{a.rmse_mean:.4f} | {a.r2_mean:.6f} | {a.p90:.4f} | {a.over20} |')
        return '\n'.join(lines)

    lines = [
        '# WiMag-NCA 地磁融合复测', '',
        f'在 {len(others)} 个单项消融中，完整模型有 {len(losers)} 组四项全胜'
        f'（{"、".join(losers) or "无"}）。四项均优于完整模型的设置为「{"、".join(better) or "无"}」。'
        '四项按未四舍五入的平均定位误差、平面 RMSE、方差加权 R² 和 P90 判断。最后一列为补充统计。',
        '', '## 主实验与旧模型', '', table(MAIN+[CONTROL]), '',
        f'相对平均误差最低的基线 {top}，平均误差下降 {1-full.mae_mean/s[top].mae_mean:.2%}。'
        f'相对原七维版，平均误差变化 {-s[CONTROL].delta_mae_mean:+.4f} 米，'
        f'P90 变化 {-s[CONTROL].delta_p90:+.4f} 米。', '',
        '## 地磁的独立贡献', '',
        f'同一套 Wi-Fi 打分器和温度网络，关闭地磁后平均误差为 {s["no_magnetic"].mae_mean:.4f} 米。'
        f'加入地磁的平均误差收益为 {100*s["no_magnetic"].delta_mae_mean:.2f} 厘米，'
        f'在 {s["no_magnetic"].folds_higher_mae_than_full} 折上平均误差更低。'
        f'按路线配对重采样，收益的 95% 区间为 [{100*boot.loc["no_magnetic","lower95"]:.2f}, '
        f'{100*boot.loc["no_magnetic","upper95"]:.2f}] 厘米。'
        + ('区间跨过零，当前样本不足以确认地磁带来稳定提升。'
           if boot.loc['no_magnetic','lower95']<=0<=boot.loc['no_magnetic','upper95'] else ''),
        '', '## 单项消融', '', table(list(VARIANTS)), '',
        '去共同热点或强信号重合时，对应 Wi-Fi 通道在打分器和温度网络中同时置零，'
        '门控仅对保留通道求平均。去地磁时退回四维 Wi-Fi 与机型模型。'
        '线性对照只把 Wi-Fi 打分换成线性映射，温度和地磁分支保留。去空间平滑只比较单个参考点；'
        '去门控让所有候选都得到相同强度的地磁修正系数。每个版本独立重训。',
        '', '## 融合方式', '',
        '1. 先用共同热点、两项强信号重合和同机型标记计算 Wi-Fi 得分与自适应逆温度。同机型标记在本数据上恒为 1。',
        '2. 从原三轴均值构造总场强、手机 XY 平面模长和手机 Z 分量。总场强与方向无关，后两项仍可能受倾斜影响。'
        '三项各用训练折的中位绝对偏差估算尺度，配对相似度为 1 / (1 + (差值 / 尺度)²)。',
        f'3. 用已知训练参考点位置，将每个候选附近的磁相似度按高斯核加权平均。核标准差固定为 {info["radius_m"]:g} 米，'
        '训练时先排除自身和同坐标点。测试坐标不用于计算相似度或作参考。',
        '4. 用 Wi-Fi 相似度均值作门控，将三项磁相似度减 0.5 后各乘一个可学习的 0 到 1 之间的系数。'
        '修正量绝对值不超过 1.5，加到温度缩放后的 Wi-Fi 打分上。最后用 softmax 对参考坐标加权求和。'
        f'新模型有 {full.params} 个参数，原七维版有 289 个。地磁增益用去地磁组衡量，'
        '与原七维的差值还包括网络结构变化。',
        '', '## 可靠性复核', '',
        f'邻居空间离散度 U 与定位误差的 Spearman 相关系数为 {rho:.4f}。'
        '按 U 从低到高分四组，误差超过 20 米的比例为 '
        + '、'.join(f'{v:.2%}' for v in q.over20_rate)+'。该分组为事后分析。',
    ]
    if (out/'seed_manifest.json').exists():
        extra = json.loads((out/'seed_manifest.json').read_text(encoding='utf8'))
        if extra['source_manifest']==checksum(out/'run_manifest.json'):
            seed = pd.read_csv(out/'seed_summary.csv').set_index('model')
            lines += ['', '## 初始化敏感性', '',
                      '在同一五折上用训练基础种子 '+ '、'.join(map(str,extra['seeds']))+
                      ' 复测，每折加折号减一。只变初始化和批次顺序。以下是各次指标的均值，主表保留种子 42。'
                      '这些重复实验共用相同测试路线，不能当作独立新数据。','',
                      '| 设置 | 平均误差（米） | RMSE（米） | R² | P90（米） | 完整版平均误差更低的次数 | 四项均胜的次数 |',
                      '|---|---:|---:|---:|---:|---:|---:|']
            for m in [FULL,CONTROL,*others]:
                a=seed.loc[m]
                counts = '— | —' if m==FULL else f'{int(a.full_mae_better)} | {int(a.full_all_four_better)}'
                lines.append(f'| {LABELS[m]} | {a.mae:.4f} | {a.rmse:.4f} | {a.r2:.6f} | {a.p90:.4f} | {counts} |')
    if (out/'cross_manifest.json').exists() and (out/'seed_manifest.json').exists():
        cross = json.loads((out/'cross_manifest.json').read_text(encoding='utf8'))
        if (extra['source_manifest']==checksum(out/'run_manifest.json')
                and cross['source']==checksum(out/'seed_manifest.json')
                and cross['table']==checksum(out/'crossed_controls.csv')):
            records = pd.read_csv(out/'crossed_controls.csv')
            lines += ['', '## 共同热点与地磁的交叉对照（探索性）', '',
                      '观察到去掉共同热点的平均误差较低后，补跑同时去掉共同热点和地磁的版本。'
                      '下表固定主实验种子，收益为去地磁减保留地磁。共同热点关闭时仍保留两项强信号重合特征。', '',
                      '| 共同热点特征 | 保留地磁的平均误差 | 去地磁的平均误差 | 地磁收益 | 保留地磁的 P90 | 去地磁的 P90 |',
                      '|---|---:|---:|---:|---:|---:|']
            for r in records[records.seed==info['seed']].itertuples():
                lines.append(f'| {"开" if r.common else "关"} | {r.mae_on:.4f} 米 | {r.mae_off:.4f} 米 | '
                             f'{100*r.mae_gain_m:.2f} 厘米 | {r.p90_on:.4f} 米 | {r.p90_off:.4f} 米 |')
            no_common = records[~records.common]
            lines += ['',f'关闭共同热点后，{len(no_common)} 组训练种子中有 {sum(no_common.mae_gain_m>0)} 组'
                      f'因引入地磁而降低平均误差，平均收益 {100*no_common.mae_gain_m.mean():.2f} 厘米。'
                      '该对照沿用相同路线，不能代替独立验证。']
    lines += ['', '## 评测和核验', '',
              '杭州西溪银泰城 B1，159 条路线、364 个位置、957 个样本。按路线五折，训练侧剔除与测试同址的记录。'
              '基线沿用训练侧内层选参。WiMag-NCA 训练 35 轮，批量 256，AdamW 学习率 0.025。'
              '平均误差、RMSE、R² 取五折等权均值，P90 和大误差次数合并各折测试预测。'
              f'按折分层，对整条路线配对有放回重采样 {N_BOOT} 次。区间只反映当前折外预测的路线抽样波动，'
              '不包含重新训练的波动。CSV 中 delta 均为对照减新版。', '',
              '本次设计参考了这批数据之前的结果，属于探索性复测。未使用外折分数为每折挑选模型，'
              '尚无独立商场或全新路线的验证。']
    if delta_ref is not None:
        lines += ['', f'三个基线、旧七维和去地磁对照各 957 个坐标与旧实验逐条对齐，最大坐标差 {delta_ref:.3g} 米。']
    (out/'report_summary.md').write_text('\n'.join(lines)+'\n', encoding='utf8')


def analyze(out=OUT, previous=old.OUT):
    out = Path(out)
    info = json.loads((out/'run_manifest.json').read_text(encoding='utf8'))
    oof, samples = check_data(out, info, FULL, MAIN, VARIANTS)
    detail, scores = summarize(oof, info, FULL)
    scores = scores.rename(columns=lambda c:c.replace('_than_7','_than_full'))
    all_models = list(dict.fromkeys(MAIN + [CONTROL] + list(VARIANTS)))
    write_table(out,'fold_metrics',detail)
    for table, names in [('main_results', MAIN), ('ablation_results', list(VARIANTS)),
                         ('version_comparison',[CONTROL,'no_magnetic',FULL]), ('summary', all_models)]:
        write_table(out,table,scores.loc[names].reset_index())
    boot = bootstrap(oof)
    np.testing.assert_allclose(boot.delta_mae, scores.loc[boot.index,'delta_mae_mean'], atol=1e-10)
    write_table(out,'route_bootstrap',boot.loc[all_models].reset_index())
    wins = compare(scores)
    write_table(out,'full_vs_controls',wins.reset_index())
    delta_ref = compare_archive(out,oof,info,Path(previous))
    reliability(oof[oof.model==FULL],out,samples=samples,reported=info)
    report(out, info, scores, boot, wins, delta_ref)
    print(scores.loc[all_models,['mae_mean','rmse_mean','r2_mean','p90','over20','params']].round(6).to_string())
    print('Full vs ablations, strictly better on all four:',wins.loc[list(VARIANTS)[1:], 'all_four'].sum())
    print('Report:',out/'report_summary.md')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--previous', type=Path, default=old.OUT)
    args=p.parse_args()
    analyze(args.out,args.previous)

