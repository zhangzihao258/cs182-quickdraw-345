# 任务四文献筛选与实验建议

本次只做选型，未训练下列新模型。项目基准为 345 类 Track A、冻结的 G-only 灰度 ResNet-18。5511、5512、5513 共享 12,075 张已复用的验证画。论文数据不与本项目直接比较。

## 先区分两个问题

- **看见这些笔，能否猜得更准？** 取前三笔时，R3 比原始 CNN 高 1.23 个百分点，但比同样带分类头的历史均值 R2 只高 0.24 个百分点，三个种子的逐画配对区间都覆盖零。第一笔没有笔序可学。R3 超过三笔的结果是滑窗外推。见 [原始逐种子对照](k3.csv) 与 [全程回放](early_and_final/mean.csv)。
- **现在交卷是否值得？** 在 13,800 张校准画上，自然画完平均 4.951 笔，原 SPN 按训练时的采样规则计算期望停止笔数为 4.950、4.870、4.223。三笔目标只有 2.561 笔。把停止概率阈值压得很低可以缩短等待，但没有保证这些极小概率能按答对的把握排序。见 [校准集诊断](early_and_final/policy_cal_diagnostics.csv)。这不能证明强化学习普遍无效。

## 原论文与迁移判断

| 论文 | 原文方法或证据 | 对本项目的适用性和限制 |
|---|---|---|
| [TemPr，CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Stergiou_The_Wisdom_of_Crowds_Temporal_Progressive_Attention_for_Early_Action_CVPR_2023_paper.pdf) | 从已观察到的视频中构造长短不同的前缀，用注意力模块作多尺度预测并按一致性与置信度聚合。 | 首选视觉实验。用已有逐笔特征，测试短历史与长历史能否互补。原文研究提前识别，仍需独立的停笔规则。 |
| [FrameExit，CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Ghodrati_FrameExit_Conditional_Early_Exiting_for_Efficient_Video_Recognition_CVPR_2021_paper.pdf) | 用当前和上一时刻的聚合特征训练退出门，训练监督来自分类损失。 | 首选停止实验。原视频从中间、首尾等位置采样，不能沿用。逐笔按到达顺序处理，控制器仅见当前和过去。 |
| [FIRMBOUND，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/54a1495b06c4ee2f07184afb9a37abda-Paper-Conference.pdf) | 有限时域的序贯检验，用密度比估计和反向递推比较分类与等待成本，包含视频动作实验。 | 高优先级备选。可研究等待多笔的价值。真实结束未知，需用固定的公开决策上限或建模随机结束。简化版不能继承原论文的最优性主张。 |
| [SPN-V2，IEEE TNNLS](https://pubmed.ncbi.nlm.nih.gov/35816519/) | 多导联 ECG 片段表示与决策分开，用膝点引导的神经进化折中准确率和早晚。 | 依据作者摘要。保留原 LSTM，比较策略在多个笔数预算下的表现。完整进化搜索开销较大，先用监督门控做参照。 |
| [Recognition of Partial Drawing Sequences，Electronics 2026](https://www.mdpi.com/2079-9292/15/6/1189) | Quick, Draw! 的 44 个动物类，按完整笔画边界截断坐标序列，比较单向 LSTM 与 Transformer。作者报告 Transformer 在早期有优势。 | 直接相关，但输入是点坐标。固定前缀预测没有解决何时交卷，且项目任务三已有坐标 Transformer。 |
| [SketchMamba，预印本](https://arxiv.org/abs/2607.23580) | 在 58 类 Quick, Draw! 上逐步监督因果状态空间模型，并联合学习续画。论文消融强调逐步监督。 | 优先借鉴每步监督。当前 LSTM 已包含逐步分类，单换 Mamba 的增益不确定。禁止把画完标志、总长度或进度作为输入。 |
| [TDN，CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Wang_TDN_Temporal_Difference_Networks_for_Efficient_Action_Recognition_CVPR_2021_paper.pdf) | 以短程和长程差分提取变化，有双向模块。 | 只做向后差分。每次前缀会重新居中和缩放，缓存特征差混有构图变化。严格对照可把过去和当前的可见画面都用当前前缀边界框重绘，或单独绘制新一笔，需额外编码。 |
| [Online TSM，ICCV 2019](https://openaccess.thecvf.com/content_ICCV_2019/papers/Lin_TSM_Temporal_Shift_Module_for_Efficient_Video_Understanding_ICCV_2019_paper.pdf) | 在线版把部分上一帧通道移到当前帧。 | 可保留 CNN 空间信息，但需改动卷积层内部并重跑骨干，当前的池化缓存不够。只用单向版。 |
| [ELECTS，遥感时序](https://arxiv.org/abs/1901.10681) | 按首次停止的概率对各时刻的分类与早停损失加权。 | 适合处理单次采样梯度的波动。仓库 study/joint42.py 已有相似的软停止分布，复用为对照。不能向在线头输入最终长度。 |
| [Early Time Classification with Accumulated Accuracy Gap Control，ICML 2024](https://proceedings.mlr.press/v235/ringel24a.html) | 校准早停相对完整输入的准确率差，同时关注早停样本中的风险。 | 可增加“准确率最多下降给定百分点时，能省多少笔”。本次验证组已经复用，不能直接宣称论文中的统计保证。 |

## 两个最小实验

### A. 停止策略先行

1. 固定每个种子的 LSTM 分类器，重放已有前缀。输入取当前和上一笔隐状态、最高类别概率、前两名差距及是否换类。首笔使用空历史标记。
2. 仅在 fit 上构造监督信号。比较低分类损失门与预测当前是否正确的门，离线训练可用标签，在线绝不输入标签。两者均按首次达阈值停笔。第一版只用一个跨笔共享的小门，避免给少见的长画单独拟合大量参数。
3. 必须与相同分类器的置信度、Mori、原 SPN 配对。另加只读当前概率的同容量门，检验历史信息的增益。任务三不同骨干的 Meta8 数据只作背景。
4. 若门控没有改善，再考虑 FIRMBOUND 启发的递推。只在 fit 的独立折上生成继续策略的未来成本标签。若下一笔未到就自然结束，直接回退到当前预测，不扣虚构笔数。模型输入不能有剩余长度。和项目已有的一步收益、软停止对照。

### B. 时序识别单独验证

1. 冻结视觉编码器，复用 512 维特征与 345 维 logits。以当前笔 t 定义已见序列，从中取前半段和完整已见段，另留当前帧残差。首笔只使用单路。共享因果注意力层，按尺度融合预测。此为 TemPr 启发的课程改编。
2. 所有时序头训练到实际自然结束，每幅画等权，评估每个真实前缀。对照同容量单尺度、均值历史、历史打乱与原 LSTM。另测加入向后差分，不能把它解释成纯笔画特征。
3. 先在固定笔数上确认增益，再接同一停止器，避免混合两种改动。第一笔若有提升，应归于分类头等因素。

## 验收边界

仅用课程数据从零训练。fit 34,500 张，cal 13,800 张，eval 12,075 张。所有方案、代价和阈值在查看新 eval 结果前冻结。保持原划分和预留组，不访问测试集。未来特征置 99、替换和删延后缀的因果误差均须为 0.0，画间状态清零。

固定 k=1/2/3/5 和自然画完单列。早停以校准集的 k=2/3/5 实际均笔及置信度 0.80 的均笔为目标，主比较 k=3。报告实际均笔、总体准确率、触发率、触发后准确率、提前正确与提前错误占全体比例、回退率。偏差超过 0.01 笔则标记未对齐，不在 eval 上改阈值。三个种子分列，按类别分层、按原画配对给出区间。
