"""Verify the six-input study and recompute its metrics from held-out coordinates."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ilc_data import ROOT, checksum
from run_six import OUT, MAIN, FULL, CONTROLS, VARIANTS
from analyze_fusion import bootstrap, compare, N_BOOT
from analyze_wimag7 import check_data, summarize
from analyze_wimag_studies import reliability, write_table


LABELS = {FULL:'WiMag-NCA 六维', 'fusion_7':'七维融合', 'masked_7':'七维屏蔽共同热点',
          'drop_strong':'去全部强信号重合', 'no_magnetic':'去地磁', 'fixed_beta':'固定逆温度',
          'planar_mse':'仅用平面 MSE', 'linear':'线性打分', 'no_map':'去空间平滑',
          'no_gate':'去 Wi-Fi 门控'}


def check_archive(out,info,oof):
    folder = ROOT/'results_fusion'
    if not (folder/'run_manifest.json').exists():
        return
    prior = json.loads((folder/'run_manifest.json').read_text(encoding='utf8'))
    if prior['snapshot'] != info['snapshot']:
        return
    archive = folder/'oof_predictions.csv'
    if checksum(archive) != prior['artifacts'][archive.name]:
        raise ValueError('Archived seven-channel predictions have changed')
    old = pd.read_csv(archive,float_precision='round_trip')
    pairs = {m:m for m in MAIN[:-1]}
    pairs.update(fusion_7='WiMag-NCA-Fusion', masked_7='drop_common')
    results = []
    for model,source in pairs.items():
        a = oof[oof.model==model].sort_values('row_id').reset_index(drop=True)
        b = old[old.model==source].sort_values('row_id').reset_index(drop=True)
        keys = ['row_id','trace','point','x','y','fold']
        pd.testing.assert_frame_equal(a[keys],b[keys])
        fields=['pred_x','pred_y']
        delta=np.abs(a[fields].values-b[fields].values)
        results.append(dict(model=model,archived_model=source,n=len(a),max_abs_coordinate_delta=delta.max()))
    write_table(out,'reproduction_check',pd.DataFrame(results))


def threshold_transitions(oof):
    """Pair each baseline with the six-input model on exactly the same test events."""
    distances = oof.pivot(index=['fold', 'row_id'], columns='model', values='distance')[MAIN]
    if not np.isfinite(distances.values).all():
        raise ValueError('Incomplete paired predictions')
    outside = distances.gt(20)
    rows = []
    for name in MAIN[:-1]:
        before, after = outside[name], outside[FULL]
        rows.append(dict(baseline=name, n=len(before),
                         both_within20=(~before & ~after).sum(),
                         recovered=(before & ~after).sum(),
                         newly_over20=(~before & after).sum(),
                         both_over20=(before & after).sum(),
                         net_reduction=before.sum()-after.sum()))
    return pd.DataFrame(rows)


def seed_thresholds(out, samples, manifest):
    """Use the original distance cutoffs on every initialization, with no refitting."""
    path = out/'seed_predictions.csv'
    if checksum(path) != manifest['predictions']:
        raise ValueError('Seed predictions have changed')
    preds = pd.read_csv(path, float_precision='round_trip')
    models = [*CONTROLS, *VARIANTS]
    expected = pd.MultiIndex.from_product([manifest['seeds'], models, samples.index],
                                          names=['seed', 'model', 'row_id'])
    preds = preds.set_index(expected.names, verify_integrity=True)
    if len(preds) != len(expected) or not expected.isin(preds.index).all():
        raise ValueError('Incomplete seed grid')
    preds = preds.join(samples[['x', 'y', 'fold']], on='row_id', rsuffix='_truth')
    if not preds.fold.eq(preds.fold_truth).all():
        raise ValueError('Inconsistent fold assignment')
    distance = np.hypot(preds.pred_x-preds.x, preds.pred_y-preds.y)
    if not np.isfinite(distance).all():
        raise ValueError('Non-finite distance')
    hits = pd.DataFrame({f'hits_{k}m': distance.le(k) for k in (2, 5, 10, 20)})
    result = hits.groupby(level=['seed', 'model']).sum()
    result.insert(0, 'n', len(samples))
    write_table(out, 'seed_thresholds', result.reset_index())
    return result


def report(out,info,scores,boot,wins,samples):
    s=scores.loc
    full=s[FULL]
    q=pd.read_csv(out/'quartiles.csv')
    rho=pd.read_csv(out/'correlations.csv').iloc[0].spearman
    def table(models):
        rows=['| 模型 | 平均定位误差 ± 折间标准差（米） | RMSE（米） | R² | P90（米） | ≤2 米 | ≤10 米 | >20 米 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
        for m in models:
            a=s[m]
            rows.append(f'| {LABELS.get(m,m)} | {a.mae_mean:.4f} ± {a.mae_std:.3f} | {a.rmse_mean:.4f} | '
                        f'{a.r2_mean:.6f} | {a.p90:.4f} | {a.hits_2m} | {a.hits_10m} | {a.over20} |')
        return '\n'.join(rows)
    top=s[MAIN[:-1]].mae_mean.idxmin()
    variants=list(VARIANTS)[1:]
    b=boot.loc['no_magnetic']
    lines=[
        '# 六维 WiMag-NCA 室内定位实验', '',
        '## 主实验', '', table(MAIN), '',
        f'六维模型的平均定位误差为 {full.mae_mean:.3f} 米。相对平均误差最低的基线 {top}，'
        f'平均误差降低 {1-full.mae_mean/s[top].mae_mean:.2%}，误差超过 20 米的次数减少 {s[top].over20-full.over20} 次。'
        f'相对 ModernNCA，平均误差降低 {1-full.mae_mean/s["ModernNCA"].mae_mean:.2%}。', '',
        '## 真正删列和屏蔽输入', '', table(CONTROLS+[FULL]), '',
        '保留两项强热点重合、同机型标记和三项地磁比较量。旧七维屏蔽组仍有普通热点这一输入槽，'
        '将其置零并从门控中移除。六维组直接从原始信号构造两项余弦，网络中没有该输入槽。'
        '同机型标记在这批数据中恒为 1，不能验证跨机型效果。'
        '七维模型有 196 个参数，六维模型有 164 个。', '',
        '## 消融', '', table(list(VARIANTS)), '',
        f'在 {len(variants)} 个消融中，完整模型对 {int(wins.loc[variants,"all_four"].sum())} 个版本的四项主指标均占优。'
        '四项指标按未舍入的平均误差、RMSE、R² 和 P90 判断。'
        f'线性打分的平均误差比完整模型高 {s["linear"].delta_mae_mean:.3f} 米。', '',
        f'在同一批 {len(samples)} 次定位中，开启和关闭门控时，2 米内命中分别为 '
        f'{full.hits_2m} 次和 {s["no_gate"].hits_2m} 次，平均误差分别为 '
        f'{full.mae_mean:.4f} 米和 {s["no_gate"].mae_mean:.4f} 米。', '',
        f'地磁分支带来的平均误差收益为 {100*b.delta_mae:.2f} 厘米，'
        f'按路线配对重采样的 95% 区间为 [{100*b.lower95:.2f}, {100*b.upper95:.2f}] 厘米。'
        + ('区间跨零，数据不足以确认这一小幅收益能在新路线复现。' if b.lower95<=0<=b.upper95 else ''), '',
        '去强信号重合时，两项有效无线输入均被屏蔽，门控固定为 1，避免间接读取已移除特征。'
        '此时只剩受限的地磁修正和同机型常量，不能代表专门优化的纯地磁模型。'
        '线性对照把 Wi-Fi 打分器换成三维无偏置线性映射，仍保留温度网络、门控与地磁分支。', '',
        '## 可靠性检验', '',
        f'邻居位置离散度 U 与实际误差的 Spearman 秩相关系数为 {rho:.5f}。'
        '按 U 从低到高分四组，超过 20 米的比例依次为 '
        + '、'.join(f'{v:.2%}' for v in q.over20_rate)+'。'
        + ('各组比例没有单调上升，不能据此为单次定位提供可靠告警。'
           if not q.over20_rate.is_monotonic_increasing else ''), '',
        '## 算法和验证协议', '',
        '1. 对来自训练折热点词表的扫描，取 q = max(RSSI + 100, 0)。'
        '分别比较 q 和 q² 的余弦相似度。两项重合量和同机型标记送入 3 → 24 → 1 的 Wi-Fi 打分器。'
        '得分最高的合法候选所对应的三个输入送入 3 → 8 → 1 的温度网络，'
        '用 0.25 + 1.75 × sigmoid 将逆温度限制在 0.25 至 2 之间。两个网络的隐藏层均用 SiLU。',
        '2. 三项地磁量为三轴均值向量的总模长、手机 XY 平面模长和手机 Z 分量。'
        '各通道在训练侧估计尺度 max(1, 1.4826 × MAD)，形成相似度 1 / (1 + (差值 / 尺度)²)。'
        '根据训练参考点之间的实际距离，用标准差 5 米的高斯核平滑磁相似度。'
        '训练时先剔除自身及同坐标点，测试时仅使用训练点作为参考。',
        '3. 两项 Wi-Fi 重合量取均值得到门控。三项平滑后的磁相似度各减 0.5，'
        '分别乘以 0 至 1 间的可学习增益后求和，再乘门控。该修正加到温度缩放后的 Wi-Fi 得分上。'
        '对所有合法参考点用 softmax 归一化权重，输出二维坐标加权和。', '',
        '杭州西溪银泰城 B1，159 条路线、364 个位置、957 个样本。按整条路线五折分组，种子 42，'
        '训练侧剔除与测试同址的参考点。三个基线沿用原训练侧内层验证选参。WiMag-NCA 固定训练 35 轮，'
        '批量 256，AdamW 学习率 0.025。平均误差、平面 RMSE 和两轴方差加权 R² 取五折等权均值。'
        'P90、阈值计数和 U 的相关系数合并所有折外预测。'
        f'按折分层、以整条路线为单位有放回配对重采样 {N_BOOT} 次，区间只反映现有模型的路线抽样波动。'
        '本轮根据同一批数据上先前的消融探索设计，仍需独立新路线验证。']
    if (out/'seed_manifest.json').exists():
        m=json.loads((out/'seed_manifest.json').read_text(encoding='utf8'))
        if m['source_manifest']==checksum(out/'run_manifest.json'):
            counts = seed_thresholds(out, samples, m)
            seeds=pd.read_csv(out/'seed_summary.csv').set_index('model')
            lines += ['', '## 多次初始化复测', '',
                      '固定路线与分折，基础种子为 '+ '、'.join(map(str,m['seeds']))+
                      '，每折再加上折号减一。仅改变随机初始化和批次顺序，各次共用测试路线。', '',
                      '| 设置 | 平均误差（米） | RMSE（米） | R² | P90（米） | 完整模型平均误差更低的次数 | 四项都胜的次数 |',
                      '|---|---:|---:|---:|---:|---:|---:|']
            for model in [FULL,*CONTROLS,*variants]:
                a=seeds.loc[model]
                count='— | —' if model==FULL else f'{int(a.full_mae_better)} | {int(a.full_all_four_better)}'
                lines.append(f'| {LABELS[model]} | {a.mae:.4f} | {a.rmse:.4f} | {a.r2:.6f} | {a.p90:.4f} | {count} |')
            lines += ['', '### 门控与 2 米内命中次数', '',
                      '各次均使用同一批测试路线，统计已有的 2 米阈值。完整阈值表见 [seed_thresholds.csv](seed_thresholds.csv)。', '',
                      '| 基础种子 | 完整模型（次） | 去门控（次） | 命中次数差 |', '|---:|---:|---:|---:|']
            for seed in m['seeds']:
                row = counts.loc[seed, 'hits_2m']
                lines.append(f'| {seed} | {row[FULL]} | {row["no_gate"]} | {row[FULL]-row["no_gate"]:+d} |')
    (out/'report_summary.md').write_text('\n'.join(lines)+'\n',encoding='utf8')



def analyze(out=OUT):
    out = Path(out)
    info = json.loads((out/'run_manifest.json').read_text(encoding='utf8'))
    oof, samples = check_data(out,info,FULL,MAIN,VARIANTS)
    detail, scores = summarize(oof,info,FULL)
    scores = scores.rename(columns=lambda c:c.replace('_than_7','_than_full'))
    all_models = list(dict.fromkeys(MAIN+CONTROLS+list(VARIANTS)))
    write_table(out,'fold_metrics',detail)
    write_table(out,'threshold_transitions',threshold_transitions(oof))
    for table, models in [('main_results',MAIN),('ablation_results',list(VARIANTS)),
                          ('version_comparison',CONTROLS+[FULL]),('summary',all_models)]:
        write_table(out,table,scores.loc[models].reset_index())
    boot = bootstrap(oof,full=FULL)
    np.testing.assert_allclose(boot.delta_mae, scores.loc[boot.index,'delta_mae_mean'], atol=1e-10)
    write_table(out,'route_bootstrap',boot.loc[all_models].reset_index())
    wins = compare(scores,full=FULL)
    write_table(out,'full_vs_controls',wins.reset_index())
    reliability(oof[oof.model==FULL],out,samples=samples,reported=info)
    check_archive(out,info,oof)
    report(out,info,scores,boot,wins,samples)
    print(scores.loc[all_models,['mae_mean','mae_std','rmse_mean','r2_mean','p90','hits_10m','over20','params']].round(6).to_string())
    print(boot.round(6).to_string())
    return info,oof,scores,boot,wins


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    analyze(p.parse_args().out)

