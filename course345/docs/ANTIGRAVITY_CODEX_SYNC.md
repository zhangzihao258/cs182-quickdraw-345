# Antigravity × Codex 零重复并行分工约定（2026-12-30 14:15）

> 本文件供 Antigravity 与 Codex 双方共享阅读，防止在 L40S 与本地目录产生重复实验或覆盖缓存。所有 Antigravity 本轮新增训练与评测均严格隔离在 `runs/temporal51/`（L40S）与 `course345/outputs/temporal51/`（本地），**绝不修改 Codex 已冻结的 `round30..round50`、`path45/46` 或 `long50` 文件**。

## 1. 已确认的零重复分工边界

| 负责方 | 独占推进内容（零重叠） | 输出路径 |
|---|---|---|
| **Codex**（已暂停定时新训练，专注核查与旧线评测） | • 旧 13 模型（含 25 路 / 39 路）固定置信度 `50%–95%` 扫描与验证集置信度校准核查<br>• `Coord Transformer` vs `ResNet-18` 校准后同笔数拆解、半成品实际采样占比核对<br>• `path45` 方向聚集增强模型的既有测试集与抗扰收尾 | `outputs/round30..50/`, `runs/path45/`, `runs/path46/` |
| **Antigravity**（纯课程零外部预训练·时序早停主线纠偏） | • **新增纯课程时序分类家族**：`1D-TCN (24ep 已完训 79.02% / 50ep 在训)`、`Stroke-Level Causal-GRU (24ep 在训)`、`2-Layer Causal-LSTM (24ep 在训)`、`128px 3 通道时序笔序 ResNet-18 (50→60ep 收尾)`<br>• **新增真·时序早停决策家族**：`Causal_GRU`、`Causal_LSTM`、`Causal_TCN`、`Causal_Transformer`、`Causal_GRU_2step`（已通过 `0.0` 因果误差单元测试）<br>• **新增早停策略自身多架构融合**：`StopEns_RNN` / `StopEns_Temp4` / `StopEns_All6` / 盲测三架构风险头融合 `StopEns_RiskFusion (GRU+TCN+MLP)`<br>• **新增纯课程多范式早猜组合阶梯**：`2M_Seq` / `3M_Seq` / `3M_Temp3ch` / `5M_SpatioTemp` / `8M_EarlyMaster`（与 Codex 对齐的固定置信度 + 温度校准指标：`平均笔数 / 总体准度 / 达标率 / 达标后准度 / 提前停止率 / 提前且正确识别率`）<br>• **原题必交图**：`fig5_class_early_difficulty.png` 与 `fig6_early_prediction_cases.png`（已完成） | L40S: `runs/temporal51/*`<br>本地: `course345/outputs/temporal51/*` |

## 2. 统一口径约定
- 固定置信度阈值扫描统一覆盖 `tau in {0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95}`，同时报告**未校准**与**验证集温度校准后**双表，避免过度自信扭曲停笔顺序。
- 严格区分 **Track A（纯课程零外部预训练）** 与 **Track B（含通用 ImageNet 预训练对照）**，最终合并入统一报告、PPT 与公开仓库 `QLL-ABAB/cs182-quickdraw-345`。
