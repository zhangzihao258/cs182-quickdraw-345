# CS182 · Quick, Draw! Recognition from Early Strokes (345 Classes)

> **[任务四 Bonus · 三种子完整结果与代码](course345/runs/temporal51/stage4_bonus/v2/README.md)** · [Excel 模型对比表](course345/runs/temporal51/stage4_bonus/v2/CS182_模型对比.xlsx)。任务四已完成三种子评估，下方早期快照中的等待状态已过期。

> **上海科技大学 CS182 Introduction to Machine Learning (Fall 2026) — Problem #1 组内协作与成果交接仓库**
>
> 本仓库汇集了 **345 类课程数据（690,000 张草图）** 上的实验代码、评测结果、图表、交互汇报和可编辑 PPT。纯课程训练与使用 ImageNet 初始化的迁移实验分开报告。

## 新增完整图识别实验 · QD42–QD48

[方法与主要结论](course345/docs/full_sketch_qd42_48.md) · [71 项实验明细](course345/outputs/qd42-47-summary/README.md) · [可筛选总表，下载后用浏览器打开](course345/outputs/qd42-47-summary/index.html)

在相同的 103,500 张测试原图上，保持三主干权重不变、只训练重排头，完整图 Top-1 从 **82.14%** 提至 **83.07%**。允许 ImageNet 预训练且移除 Bonus 笔迹扰动后，验证集选定的 39 路融合达到 **85.30%**。这就是下文 Track B 的终图 `plus`。完整图模型只在确认画完后使用。

[QD48 六组消融](course345/outputs/top1_qd48/README.md) 中，39 路等权平均为 83.98%，纯课程 25 路重排为 84.84%，移除 SketchXAI 和轻量 Sketch-R2CNN 分支后为 85.04%。这些实验评估模型家族的贡献，尚未检验减少训练数据能否超过论文原架构。

---

## 1. 给组员的快速入口（做 Pre / 写 Report / 接管实验先看这 6 个文件）

| 用途 | 文件路径 | 说明 |
|---|---|---|
| **🔥 最新主线纠偏与时序早停总报告（最先读）** | [`course345/docs/temporal51_report.md`](course345/docs/temporal51_report.md) | 回归纯课程 345 类零外部预训练：**固定置信度主评价标准（含温度校准）**、`128px 3 通道时序笔序 ResNet-18`、`1D-TCN`、`2-Layer LSTM`、`笔画增量 GRU`、`Causal_GRU/LSTM/TCN/Transformer` 真时序停手家族与**早停策略多架构融合（`StopEns`）** |
| **双代理零重复协作分工说明** | [`course345/docs/ANTIGRAVITY_CODEX_SYNC.md`](course345/docs/ANTIGRAVITY_CODEX_SYNC.md) | 明确 Antigravity 与 Codex 互不重叠的目录、实验边界与统一固定置信度指标口径 |
| **原题必交图：345 类早猜难度 & 真实案例** | [`fig5`](course345/outputs/temporal51/fig5_class_early_difficulty.png) · [`fig6`](course345/outputs/temporal51/fig6_early_prediction_cases.png) | Top-15 易/难早猜类别与混淆对 + 6 组真实测试草图逐笔演进（有效早猜 vs 置信度早错/等待救回） |
| **课堂 Pre 矢量 PPT（可直接编辑）** | [`presentation/CS182-QuickDraw-345-Pre.pptx`](presentation/CS182-QuickDraw-345-Pre.pptx) | **11 页**极简学术风格（100% PowerPoint 原生可编辑矢量，后续随 Wave-2 完训继续刷新） |
| **双线整合总报告（含 Track B 参照）** | [`course345/docs/unified_report.md`](course345/docs/unified_report.md) | 汇总 `drift32` 与 Codex `Round 30–49`（外部预训练对照/强线性基线/同节奏风险审计/EOF 级联），附冷水四问与十大反例 |
| **交互式网页汇报 & 通俗自读讲稿** | [`进度汇报.html`](presentation/CS182-QuickDraw-345-进度汇报.html) · [`自读通俗讲稿.md`](presentation/CS182-QuickDraw-345-自读通俗讲稿.md) | 6 页离线单文件交互汇报 + 大白话答辩高频追问速查 |

---

## 1.5 最新主线纠偏核心突破（`temporal51` · 全部纯课程零外部预训练，103,500 冻结测试集）

- **128px 3 通道时序笔序 `ResNet-18`（累计轮廓 + 相对笔序渐变 + 最新一笔高亮）**：严格单变量相对纯灰度 `r18_combo` 完整图 **`79.66% (+0.53 pp)`**、前 3 笔 **`63.13% (+0.72 pp)`**；在固定置信度 `τ=0.80` 且校准温度完全一致（`T=1.05`）下实现**停笔更早（`3.61` vs `3.65` 笔）+ 成功率更高（`75.84%` vs `75.38%`）**双赢！
- **补齐纯时序坐标分类家族（24 轮从零）**：**`1D-TCN`（`79.02%` / `k3 62.24%` / `±8 偏滑 49.72%`）**、**`2-Layer Causal-LSTM`（`78.35%` / `k3 61.43%`）**、**`Stroke-Level Causal-GRU`（`77.48%` / `k3 60.78%`）**全部在 `k3` 击败同轮 `2-Layer GRU (60.20%)`；零视觉纯坐标 3M 融合（`Coord + 1D-TCN + Stroke-GRU`）达 **`81.84%`**（`τ=0.80`: `78.74% @ 3.78 笔`，完美校准 `T=1.00`）。
- **真·时序早停家族 & 早停策略多架构融合（`StopEns`，全部 `0.0` 因果误差）**：`Causal_GRU / Causal_LSTM / Causal_TCN / Causal_Transformer` 4/4 稳超静态 `Wait_MLP` 与 `Mori` 强基线；早停策略融合 `StopEns_RNN / Temp4 / All6` 在 `Pure-8M` 上将 `k=3` 推至 **`71.51%`**（纯课程在线新高），并在对齐 `τ=0.80` 同等平均笔数下比固定置信度净高 **`+1.35 ~ +1.95 pp`**（单模 `76.03% → 77.98%`、Pure-5M `80.97% → 82.41%`、Pure-8M `81.33% → 82.68%`）。

---

## 2. 核心实验成果总览（103,500 张冻结测试图，按预训练条件分组）

### 2.1 四大模型家族与纯课程升级帕累托前沿

| 梯队 / 家族 | 具体模型 | 关键设置 | 完整图 Top-1 | 最多三笔 Top-1 | 原始冻结文件 |
|---|---|---|---:|---:|---|
| 经典手工特征 | `HOG + Ridge` / `52D Geo + LR` | 324D HOG / 52D 几何 | 30.10% / 42.42% | 22.98% / 28.96% | `course345/outputs/results.json` |
| 32px 卷积基准 | `8-Layer CNN (Gray / Order)` | 32×32，16 轮 | 74.63% / 75.77% | 58.56% / 59.57% | `course345/outputs/results.json` |
| 顶会结构复现 | `SketchXAI Tiny (Mixed)` / `Sketch-R2CNN` | 笔画级混合前缀 / 可微墨迹 | 75.59% / 75.99% | 60.20% / 60.46% | `course345/outputs/{stroke29,hybrid29}/` |
| 128px 视觉 & 序列 | `ConvNeXt` / `DenseNet-BC` | 128×128，50 轮 | 76.33% / 78.04% | 59.49% / 60.41% | `course345/outputs/l40s_128_long/` |
| **通用轨迹预处理 (4/4 收益)** | **`ViT 6-Layer (Combo)`** | 128px 栅格前双机制预处理 | **77.54%** *(+0.24)* | **60.70%** | `course345/outputs/drift32/vit/` |
| **通用轨迹预处理 (4/4 收益)** | **`2-Layer GRU (Combo)`** | 0.65M，24 轮从零 | **77.71%** *(+0.12)* | 60.38% | `course345/outputs/drift32/gru_scratch/` |
| **通用轨迹预处理 (4/4 收益)** | **`ResNet-18 (Combo)`** | 128px 栅格前双机制预处理 | **79.14%** *(+0.15)* | 62.41% | `course345/outputs/drift32/vision/` |
| **单模型冠军 (0.80M)** | **`Coord Transformer (Combo)`** | 50 轮从零完整余弦 | **80.73%** *(+1.31 vs旧50ep)* | **64.26%** | `course345/outputs/drift32/tr50_scratch/` |
| **纯课程升级 3M 融合** | `tr50 + r18 + vit` (4∶4∶2) | `new_smooth_3m` / `new_combo_3m` | **82.69%** / 82.67% *(Top-5 96.81%)* | **65.98%** / 65.78% | `course345/outputs/drift32/flagship_final/` |
| **纯课程升级 4M (性价比拐点)** | 上述 3M + `tr50_static3x` (+0.80M) | 仅多 0.80M 参数 | **83.12%** *(Top-5 96.95%)* | **66.36%** | `course345/outputs/drift32/pareto_finale/` |
| **纯课程 8M 全集成（在线）** | 8 纯课程异构模型（零外部预训练） | 序列+视觉+笔画全融合 | **83.36%** *(Top-5 **97.12%**)* | **66.53%** | `course345/outputs/drift32/pareto_finale/` |
| **纯课程终图专用（已知画完）** | 课程扩展融合 + 联合微调 (当前+上笔) | 仅限画完，绝不用于早停 | **84.46%** *(87,421张)* | — | `course345/outputs/round30/进度.md` |
| **含 ImageNet 预训练（25 路在线）** | 25 路重加权 + 多步续看（无外部草图） | Track B 独立对照 | 83.25% | **67.81%** | `course345/outputs/round41/改答案还是改时刻.md` |
| **含 ImageNet 预训练（终图专用）** | 23 路 (`85.06%`) / 39 目录 `plus` | Track B 仅限画完 | **85.30%** *(Top-5 **97.94%**)* | — | `course345/outputs/round47/请求下一笔而画已结束.md` |

### 2.2 通用矢量轨迹预处理：全图平滑手抖 × 局部突发偏滑（`drift32`）

- **两类物理正交机制**：将真实手绘偏差拆分为**全图平滑手抖**（逐笔隔离 3 遍 `[0.25, 0.50, 0.25]` 低通平滑 + 单笔微平移，通用预处理）与**局部突发偏滑**（单笔连续 ≤8 点高频尖刺）。
- **跨模态脆弱性物理不对称（等幅 $L_\infty \le 8$）**：序列模型抗全图平滑（随机仅 `−1.01 pp`）但惧局部高频偏滑（最难 `−20.57 pp`）；像素 CNN 对全图平滑的跌幅超序列 **2×**（随机 `−2.19 pp`，最难 `−16.23 pp`）。
- **4 类异构架构 4/4 全线收益**：双机制 `Combo` 在干净完整图上 4/4 全部正向，在 `±8` 首笔定向偏滑上 `Coord Transformer` **+10.10 pp**（未见 `±12` **+11.90 pp**、未见多笔 **+9.08 pp**）、`2-Layer GRU` **+11.55 pp**、`ResNet-18` **+7.11 pp**、`ViT` **+5.52 pp**。
- **静态扩容 vs 在线生成**：24 轮短预算下离线静态 **`3×`** 登顶（80.11%）；50 轮完整余弦下零存储在线 `Combo` 反超（**80.73%**）且多赚 **+8.89 pp** 抗偏滑红利；拉大平滑幅值（至 `amp=7.5`）仍无法代替局部偏滑训练（跨机制无免费午餐）。

### 2.3 Bonus 1：解耦等待、零算力类别笔数先验与跨视角一致（均值 ≈ 2.56 笔，3 种子）

- **零视觉算力跃升**：仅在 0.80M 单模型上加入训练集 345 类笔数分布先验（`ClassPrior`），`Wait-Self` 即从 65.69% 跳至 **67.18% (+1.49 pp)**，超越需 11.35M ResNet-18 辅助的 `CrossView (66.88%)`。
- **单模超旧 3M**：单 0.80M `tr50_online_combo + ClassPrior` 达 **68.67%**（超越旧版 3 模型融合 Bonus 1 的 68.22%）。
- **集成新高**：升级 `3M` 达 **70.69% ~ 71.05%**，`4M` 达 **71.29%**，`8M` 达 **71.40%**（`k=5` 达 **81.03%**）。

### 2.4 Bonus 2：严格零重叠独立盲测（`n=10,350`, `seed=32901`）与 `MultiShift-RiskHead`

- **诚实发现并修复紧预算盲点**：仅在干净数据训练的 `Wait-MLP` 在紧预算 `k=2`（≈1.9 笔）面对 `±8 / ±12` 强偏滑时易提前抢答（`17.47% / 22.99%` 高于置信度基线）；外挂轻量 **`MultiShift-RiskHead`** 后，`k=2` 提前误判立降 **−6.03 pp**（`±8`）与 **−7.16 pp**（未见 `±12`），且所有阈值仍冻结在干净验证集。
- **旗舰 3M 盲测 `k=3` 五级防线**：首笔 `±8` 提前误判从 `12.03% →` **6.22%**（准度 `48.78% → 58.55%`，拦截样本中 **83.2% = 430/517 真正反败为胜答对**）；未见 `±12` `13.93% →` **8.16%**；未见多笔 `9.83% →` **5.89%**；全图平滑 `7.57% →` **5.52%**（86.3% 真救回）。

### 2.5 Codex Round 30–49 深化审计与系统优化亮点

- **强线性基线反虚高（Round 40）**：参考 Mori 规则构造 `前两名分差 + 0.2×已追加笔数`（`66.44%` / 对数版 `66.53%`），将两路 `Wait-MLP (67.33%)` 相对分差的净优从弱基线 `3.92 pp` 校准至真实的 `+0.80 pp`；允许难图多次追加时优势扩至 `+0.84 pp`。
- **流式结束事件（EOF）条件级联路由（Round 47–48，Track B 25 路）**：主动早停绝不调用终图模型；仅当策略求下一笔却收到 EOF（18.23%）时触发。仅复用已有 25 路做 `prior` 重排（零新增视觉）即达 **`73.82%`**（`+0.93 pp`）；按分差仅对 **4.41%** 全部决策转交重型 `plus`（**省 75.8% 重型调用**）即达 **`73.99%`**（五笔档 **`83.18%`**）。
- **同节奏反事实风险审计 & 位移重排印证（Round 40/42/45）**：逐笔强制匹配校准交卷人数后，风险头仍压降提前误判 **`−2.56 ~ −2.96 pp`**（编辑均准 `+0.31 pp`）；固定相同位移向量集仅重排为方向聚集平滑偏离，图像模型分类回升 **`+3.81 pp`**（从反向独立印证 `drift32` 的物理正交发现）。
- **双线十大诚实反例（Where It Fails）**：详见 [`course345/docs/unified_report.md`](course345/docs/unified_report.md) 第五节（含 `TTA-Stability` OOD 反伤、图像连续一致 `54.88%` 假稳定、39 路 EOF 分布错配、6 种终图前二重排与 `ModDrop` 证伪淘汰等）。

---

## 3. 核心科研图表预览

- `course345/outputs/drift32/figures/fig1_4arch_universal_preprocessing.png`：4 类异构架构普适预处理收益与跨模态不对称；
- `course345/outputs/drift32/figures/fig2_static_vs_online_and_pareto.png`：静态扩容倍数、幅值无免费午餐与纯课程帕累托前沿；
- `course345/outputs/drift32/figures/fig3_blind_bonus2_defense_ladder.png`：零重叠独立盲测集 `k=2/3` 防线与 `MultiShift-RiskHead` 真救回拆分；
- `course345/outputs/drift32/figures/fig4_unified_codex_drift32_synthesis.png`：双线整合总览（纯课程 vs 预训练分轨、强基线审计、流式 EOF 条件级联）；
- `presentation/figures/`：真实测试草图的全图平滑手抖 & 首笔 ±8 局部扰动肉眼可辨校验图。

---

## 4. 环境安装、预训练权重下载与快速复现

```bash
python -m venv .venv
pip install -r course345/requirements.txt
python -m unittest discover -s course345/tests -v
```

- **下载预训练权重（GitHub Releases）**：
  - `v1.0-weights`（~153 MB）：原 13 类核心模型与 20 个 `Wait-MLP` 权重；
  - `v1.1-drift32-weights`（~63 MB）：5 份 `drift32` 旗舰升级权重（`tr50_online_combo.pt`、`tr50_static3x.pt`、`r18_combo_128px.pt`、`vit_combo_128px.pt`、`gru_combo_24ep.pt` + SHA-256 校验表）。
- **课程原始数据**：本仓库不包含原始数据集，请从课程 ePan 下载 `01-quickdraw-345.zip` 放入 `course345/data/raw/01-quickdraw-345.zip`。
