# 任务四 Bonus · 看到第几笔再作答？

[在线查看任务四全部 23 项对比](task4_comparison.csv)

[完整模型对比表（Excel）](CS182_模型对比.xlsx) · [三种子汇总](quick_exit/extend/history/summary.csv) · [逐种子结果](quick_exit/extend/history/metrics.csv) · [真实案例与消融](quick_exit/extend/README.md)

同一个冻结的灰度 ResNet-18 + LSTM 在三笔预算下，加入类别历史统计后，**准确率从 65.81% 提升到 66.99%**。相对 Mori 线性策略，平均多看 0.0036 笔，提前答错的画占比下降 1.30 个百分点。三个种子均满足 0.01 笔的对齐标准。按原画配对的增益为 +1.17 个百分点，95% 区间为 [0.90, 1.43]。[配对明细](quick_exit/extend/history/paired.csv) · [合并区间](quick_exit/extend/history/paired_seeds.csv)

|冻结 LSTM 上的策略|平均笔数|准确率|提前答错占全部画|与 Mori 严格对齐|
|---|---:|---:|---:|---:|
|SPN|2.5477|53.86%|35.45%|1/3|
|固定最多三笔|2.5662|63.07%|27.13%|固定预算参照|
|置信度|2.5581|64.38%|25.03%|3/3|
|Mori|2.5601|65.81%|23.65%|基准|
|多步等待|2.5737|66.51%|22.85%|0/3|
|历史统计，不加 Mori|2.5558|67.12%|22.11%|1/3|
|HistoryMori|2.5637|66.99%|22.35%|3/3|
|等到画完|4.982|78.43%|0%|终图参照|

三笔档允许针对每幅画提前或延后作答，目标均笔由校准集的固定三笔策略确定。未通过全部种子对齐的结果仅供探索。所有任务四结果使用 Track A 课程数据和 G-only 特征。停止器拟合、校准、评估分别使用 34,500、13,800、12,075 张画。种子 5511、5512、5513 共用评估画，验证集已反复使用，结果属于探索性验证。Excel 另列其他任务及历史测试集汇总，请按实验组和识别器筛选。

## 实验索引

- [TRN 顺序消融与 SPN](k3.csv) · [训练耗时和因果检查](execution.csv) · [SPN 对照](spn_contrasts.csv) · [逐种子波动](seed_stats.json)
- [固定笔数、置信度与终图](early_and_final/mean.csv) · [逐种子结果](early_and_final/per_seed.csv) · [校准诊断](early_and_final/policy_cal_diagnostics.csv)。TRN R3 的五笔和终图结果采用滑动窗口外推。
- [FrameExit 改编、多步等待与多尺度注意力](quick_exit/README.md) · [视觉头对照](quick_exit/progressive/summary.csv) · [文献与改编范围](literature_task4.md)
- [几何特征与历史统计](quick_exit/extend/README.md) · [类别置换](quick_exit/extend/history/scramble.csv) · [后缀置 99 及真实轨迹复核](quick_exit/extend/checked.json)
- [TRN 与 CPU 入口](../../../../study/temporal51_bonus4.py) · [SPN](../../../../study/temporal51_bonus4_spn.py) · [特征导出](../../../../study/temporal51_bonus4_export.py) · [CUDA 训练实现](cuda_v1/train_paced.py) · [历史统计拟合](quick_exit/extend/history_fit.py)

## 核验与复现实验

在仓库的 `course345` 目录执行。第一条只用 Python 标准库检查已发布的汇总和审计记录。第二条用 NumPy 运行梯度、前缀不变性、角色划分等合成测试。

```sh
python -B runs/temporal51/stage4_bonus/v2/verify_snapshot.py
python -B -m study.temporal51_bonus4_checks
```

真实训练需要课程数据、原始划分、灰度 128px ResNet-18 权重和逐笔特征。用 [prepare.py](prepare.py) 核对任务二、三缓存及验证角色，用导出脚本分别生成 train 和 val 缓存。具备这些私有输入后可用以下 CPU 命令复现单个种子，输出目录需为空。其余种子将 5511 替换为 5512 或 5513。历史实验中后两个种子在 CUDA 上训练，设备不同可能产生数值差异。

```sh
D=runs/temporal51/stage4_bonus/v2
python -B -m study.temporal51_bonus4 both --train "$D/train" --val "$D/val" --roles "$D/roles.csv" --seed 5511 --out "$D/replay5511"
```

本分支保留了历史运行路径。请在独立副本运行会写入结果的脚本。原始画、样本 ID 清单、逐画预测缓存、模型权重、服务器配置和调度许可未发布。CUDA 共享训练与任务二交接代码仅供审阅，依赖原环境的调度器和授权文件。表格生成脚本使用的其它任务本地汇总可能不在此分支，可直接查看已生成的 Excel 和 [整理后的数值](comparison_build/rows.json)。
