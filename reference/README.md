# 早期实验记录

当前汇报使用[六维 WiMag-NCA](../README.md)，汇总结果见 [six/](six/)。本页保留十一维模型及七维过渡实验的运行方法。不同版本的邻居权重不同，不能混用可靠性分析的结果。所有命令都从仓库根目录运行。

## 十一维历史实验

| 方法 | 平均定位误差 ± 折间标准差（米） | 平面 RMSE（米） | R² | P90（米） | 误差不超过 10 米 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP | 14.70 ± 2.16 | 17.76 | 0.9341 | 27.24 | 36.78% |
| RBF-SVR | 24.74 ± 6.60 | 30.39 | 0.7997 | 52.63 | 19.85% |
| ModernNCA | 18.54 ± 1.42 | 26.34 | 0.8514 | 37.79 | 37.30% |
| **WiMag-NCA** | **12.99 ± 1.28** | **15.65** | **0.9483** | **24.48** | **43.57%** |

WiMag-NCA 的平均误差在五折中均低于三个基线。按未四舍五入的五折均值计算，相比 MLP 降低 11.65%，相比 ModernNCA 降低 29.95%。957 次预测中 417 次落在 10 米内，只有 27 次落在 2 米内。这个精度可以帮助缩小寻找范围，仍难分清相邻店门。

[主结果](../reference/main/main_results.csv) · [逐折指标](../reference/main/fold_metrics.csv) · [模型组件消融](../reference/main/ablation_results.csv) · [筛选统计](../reference/main/selection.json)

### 指标口径

- 表中前三项对五折等权平均，标准差按五折样本标准差计算。每折的 `mae` 是平面欧氏距离的平均值，RMSE 是平面距离的均方根，R² 按两轴方差加权。
- P90 是合并 957 次折外预测后的第 90 百分位距离。10 米内比例按 `hits_10m / 957` 计算。各折大小不同，因此该值与 `within_10m_mean` 有差别。

### 十一维模型方法

ModernNCA 把扫描映射成向量，让距离近的历史扫描获得更高权重。本项目的 ModernNCA 基线用两个模型分别预测横、纵坐标。WiMag-NCA 保留了邻居加权投票的思路，调整了三个环节。

1. **比较两次扫描。** 两部手机都没扫到某个热点，不能据此判断它们在同一个地方。模型用 7 项 Wi-Fi 特征比较共同热点、强信号重合和信号强度差，另加 3 项地磁差异及 1 项同机型标记。本次实验机型固定，该标记恒为 1。
2. **用一组权重估计两个坐标。** 11 → 24 → 1 的打分网络给每对扫描打分，另一个网络根据最佳匹配调节逆温度。对同层候选点得分施加 softmax，再用同一组权重对二维坐标加权平均。
3. **训练时同时看邻居与预测点。** 距离真实位置很远的两个参考点，也可能碰巧把平均位置算对。空间损失同时奖励投给真实位置附近的票，并惩罚最终坐标误差。

主实验还比较了固定温度、只用平面均方误差、去掉地磁三种设置。去掉地磁后平均误差略降至 12.92 米，但 P90 从 24.48 米升至 25.50 米。地磁在本场景下对平均误差的改善没有得到验证。

### 十一维版的三个补充实验

### 1. 哪一组 Wi-Fi 特征最有用？

[每次只去掉一组特征](../reference/studies/feature_ablation.csv)，打分网络和温度网络同时屏蔽该组。去掉强信号重合后，平均多偏 1.71 米，五折都变差。去掉四项强度差后平均误差降至 12.67 米，但只有三折改善，仍需用新路线验证。

![三组 Wi-Fi 特征消融](../reference/studies/fig1_feature_ablation.png)

### 2. 给每项特征一个固定系数够吗？

[把打分网络替换为 11 → 1 的线性层](../reference/studies/scoring_comparison.csv)，保持温度网络、空间损失和训练参数不变。非线性版本的平均误差从 15.74 米降至 12.99 米，降低 17.45%，五折均改善。P90 从 31.78 米降至 24.48 米。

![线性打分与非线性打分的逐折比较](../reference/studies/fig2_scorer.png)

### 3. 邻居越分散，定位就越不可靠吗？

用完整模型的参考点位置和邻居权重计算离散程度，无需测试点真实坐标。

$$
\hat p_i = \sum_j w_{ij} p_j, \qquad
U_i = \sqrt{\sum_j w_{ij}\lVert p_j-\hat p_i\rVert^2}
$$

U 与实际误差的 [Spearman 相关系数](../reference/studies/correlations.csv) 为 0.257。按 U 从小到大[划分为四组](../reference/studies/quartiles.csv)，误差超过 20 米的比例依次为 9.58%、12.97%、16.74%、32.22%。U 可以提示风险，单次误差仍难预测。分组使用全部折外样本的四分位点，属于事后分析。

![邻居离散程度与实际误差的关系](../reference/studies/fig3_reliability.png)

## 复现实验

### 1. 安装与离线检查

参考环境使用 Python 3.13.5、PyTorch 2.9.1 和 CUDA 12.8。CPU 也可运行。先创建并激活虚拟环境，在仓库根目录执行以下命令。若使用 CUDA，先按本机环境安装匹配的 PyTorch 2.9.1。

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

默认测试使用模拟输入和已提交的汇总表，检查邻居掩码、训练与测试隔离、特征分组、温度网络、误差计算和指标汇总，不需要下载数据集。只想核对汇总表时，安装 NumPy、pandas、pytest 后运行 `python -m pytest -q test_reference.py` 即可。

### 2. 主实验

```bash
python run_ilc.py --device cpu
```

首次运行从 [Indoor Location Competition 2.0 的 site1/B1](https://github.com/location-competition/indoor-location-competition-20/tree/8ab177cd7be2700442714b7d13fa452bedc685f5/data/site1/B1) 获取固定版本数据，在 `data/ilc/site1/B1/` 缓存，按 [SHA-256 清单](../ilc_sha256.json) 校验。如果网络受限，可从同一版本手动取得该目录，保留相对路径。完成一次预处理和主实验后，`--offline` 可以复用本地生成的信号矩阵和样本表。

- 160 条原始轨迹含 1,034 次人工打点。排除没有 Wi-Fi、时间差超过 2 秒、有效热点不足 3 个及重复使用同一次扫描的记录后，剩余 159 条轨迹、957 次观测、364 个不同位置。地磁取打点前后各 0.25 秒的三轴均值。
- 使用 `GroupKFold(n_splits=5, shuffle=True, random_state=42)` 按整条轨迹分折，再从训练集剔除与测试点坐标完全相同的记录。内层按轨迹留出 15% 用于基线选参，同样剔除重合坐标。保留在对应训练集出现至少 5 次的热点列，基线标准化仅在训练集拟合。
- 主程序同时运行三个基线、WiMag-NCA 和三种组件消融。WiMag-NCA 固定训练 35 轮，批量大小 256，AdamW 学习率为 0.025。

### 3. 补充实验和逐样本核验

```bash
python run_wimag_studies.py --device cpu --train-only
python analyze_wimag_studies.py --no-figures
python -m pytest -q audit_main.py audit_studies.py
```

使用 GPU 时，把两个训练命令的 `--device cpu` 都改为 `--device cuda`。两次运行应保持设备与依赖版本一致。补充实验会检查源文件哈希、折划分和完整模型的 float32 预测，以排除对照组变化。不同硬件重训的结果可能与 `reference/` 中的原始 CUDA 结果不同。需要逐一对照原始案例数值时，在执行核验前设置环境变量 `WIMAG_CHECK_EXACT_CASE=1`。

已安装微软雅黑、黑体或 Noto Sans CJK SC 等中文字体时，运行 `python analyze_wimag_studies.py` 即可重绘三张 300 DPI 图。该步骤直接使用本地保存的邻居权重和折外预测，无需再次训练。

### 4. 七维 WiMag-NCA 复测（可选）

上文和 `reference/main/`、`reference/studies/` 保存原 11 维实验。完成第 2 步后，可用同一份样本和分折记录重训七维模型、三个基线、六项消融和两个 11 维对照。

```bash
python run_wimag7.py --device cuda --snapshot results_wimag_ilc
```

七维模型在构建配对特征时跳过四项信号强度差，打分和温度网络都直接接收七维输入。加入 `--skip-legacy` 可跳过原版与四项置零版的重训。CPU 环境使用 `--device cpu`。所有结果单独写入 `results_wimag7/`，先看 `report_summary.md`。使用 `python analyze_wimag7.py` 可以从已保存的预测和邻居权重复核指标，无需重训。

### 5. 七维地磁融合实验（可选）

使用第 2 步的传感器快照，保留原来的路线划分、同址排除、训练轮数和三个基线。新模型先计算 Wi-Fi 得分，再用参考点周围的地磁信息修正得分。三个磁特征由原三轴均值计算，总场强替代原三轴向量差。空间平滑核的标准差固定为 5 米。Wi-Fi 相似度控制地磁修正的强度。详见 [magnetic_fusion.py](../magnetic_fusion.py)。

```bash
python run_fusion.py --device cuda --snapshot results_wimag_ilc
python check_fusion_seeds.py --snapshot results_wimag_ilc
python check_fusion_cross.py --snapshot results_wimag_ilc
python analyze_fusion.py
```

第一条命令独立完成五折主实验和八组单项消融。第二条命令固定原划分，增加四组训练种子，第三条补充共同热点和地磁同时移除的探索性对照。最后一条汇总所有已完成的实验。结果在 `results_fusion/` 下，包含 `report_summary.md`、逐折指标、逐样本预测以及按路线配对重采样的区间。后续两组复测沿用第一条命令的设备。若在 CPU 运行，将第一条改为 `--device cpu`。
