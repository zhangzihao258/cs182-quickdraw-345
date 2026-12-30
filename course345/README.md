# CS182 · Quick, Draw! Recognition from Early Strokes

**2026-12-30 逐笔识别对照**　[坐标 Transformer 与 ResNet-18 的 A–F 训练设置](docs/af52.md) · [校准后 80% 停止的进度与结果](outputs/af52/进度与结果.md)。新实验与旧 50 轮流程核验分开列出。

上海科技大学 CS182 Introduction to Machine Learning，2026 秋季课程项目 Problem #1。每次揭示一笔，系统决定继续观察或立即预测类别。我们比较不同笔画预算下的识别准确率、提前停止节省的笔画数，以及容易混淆的类别和典型误判。

**2026-12-27 课程集更新**　[实验笔记与结果索引](docs/study345.md) · [复现实验](docs/run345.md) · [独立核查](docs/audit345.md) · [交互说明](quick-draw-345.html)。在组内版本 `644907c` 的数据划分和评测定义上完成了全部 345 类的冻结测试。完整测试集为 103,500 张，扰动实验为其中按类抽样的 10,350 张。

新实验入口位于 [study](study/)，基础仓库原有的[方法与实验记录](docs/methods.md)和[进展与分工](docs/progress_log.md)保留历史状态。下方步骤可用于原版 Runner，请按[新实验说明](docs/run345.md)安装额外依赖并复现本次结果。

## 当前主评测 · 首次达到固定置信度

[置信度校准后的 13 组结果](outputs/confidence_cal/校准后对照.md) · [训练数据、笔序与融合核查](outputs/confidence_cal/训练设置核查.md) · [配对比较 CSV](outputs/confidence_cal/paired.csv)。跨模型比较优先查看分笔次校准结果，同时保留下方原分数对照。已有缓存下运行 `python study/calibration_report.py` 可复核首次达标时刻和统计表。

[查看 13 个模型的评测表](outputs/fixed_confidence/固定置信度评测.md) · [全部阈值 CSV](outputs/fixed_confidence/metrics.csv) · [停笔分布 CSV](outputs/fixed_confidence/by_stroke.csv)

每次输入一笔，当前最高类别分数第一次达到或超过 80% 就回答，至末笔未达标则用末笔答案。另报 50%、60%、70%、85%、90%、95% 的结果。同一个门槛用于全部模型，每张画独立决定，按全部原画统计平均笔数和准确率。另报达标率、达标准确率、画完前停止且答对的比例。固定笔数和按平均笔数对齐的实验保留为补充对照。

在本机已有逐笔预测缓存的 `course345` 目录运行以下命令。固定阈值脚本只需 NumPy。历史 Runner 的阈值边界和预算设定保持原样，复现本表请使用以下脚本。

```sh
python study/fixed_confidence.py
python study/check_confidence.py
python -m unittest discover -s tests -p test_fixed_confidence.py -v
```

另设主阈值可运行 `python study/fixed_confidence.py --primary 0.75 --output outputs/confidence_75`。历史逐笔预测是必需输入，文件清单及校验值见 [manifest.json](outputs/fixed_confidence/manifest.json)。如缺少原六个长训模型与几何增强模型的缓存，可用 `python study/fetch_confidence.py ../../auto/offline-queue/l40s_exec.py` 从已有实验目录读取。

## 从新克隆到首次评测

所有命令都在包含 `scripts/` 和 `requirements.txt` 的**仓库根目录**执行。激活虚拟环境不会切换目录。需要 Python 3.11 或更高版本，已验证 Python 3.11.9。

### 1. 创建环境

Windows PowerShell 下先确认 `python --version`，再执行以下命令。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
New-Item -ItemType Directory -Force -Path data/raw
```

如果 PowerShell 限制激活脚本，可跳过激活，将后文的 `python` 换成 `.\.venv\Scripts\python.exe`。

Linux Bash 下使用安装了 `venv` 的 Python 3.11。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
mkdir -p data/raw
```

两种系统都执行下列命令。自动化测试使用合成样本，无需课程数据或 GPU。

```sh
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
python scripts/run_benchmark.py --help
```

### 2. 准备课程数据

从上海科技大学 ePan 课程共享目录 `project data` 下载 Problem #1 的 `01-quickdraw-345.zip`，原样放在 `data/raw/01-quickdraw-345.zip`，无需解压。正式数据集为 **345 类 × 2,000 张 = 690,000 张**。在根目录执行一次，也可以重复运行校验。

```sh
python -m src.data.split
```

首次运行扫描全部草图，生成 `data/processed/split_ids.json`。应看到 train 483,000、val 103,500、test 103,500。ZIP 和索引均由各成员在本机准备。校验失败请核对[数据文件、校验值与接口](data/README.md)，命令会保留已有索引。

### 3. 跑通 Random Benchmark

```sh
python scripts/run_benchmark.py --model random --scale debug --split val --seed 42 --cache
```

默认在验证集评测 690 张，只运行 `confidence`（最大概率 > 0.8）。用 `--policy wait` 看完整张，或用 `--policy fixed --budget 3` 最多看三笔。`--scale pilot` 和 `--scale full` 分别选取 10,350 和 103,500 张。`--cache` 保存逐笔预测，供组员回放其他策略。

打开首行 `Run` 后的目录，查看 `metrics.json` 和 PNG 图表。更多操作见 [Benchmark 测试命令和参数](scripts/README.md)。**模型和策略选择只用 val，全部设置冻结后才可用 test 做最终评测。**

接入已有模型时，在 `src/models/` 实现 `PrefixClassifier`，在 `scripts/run_benchmark.py` 的 `MODELS` 注册加载器和预处理配置。按[接入示例](src/models/README.md)用 `--model` 和 `--checkpoint` 指定模型和权重。

## 仓库导航

| 路径 | 职责 |
| --- | --- |
| [data/README.md](data/README.md) · [src/data/](src/data/) | ZIP 读取、划分、前缀、图像与序列转换 |
| [src/models/](src/models/README.md) | 分类器接口、模型实现和注册示例 |
| [src/evaluation/](src/evaluation/) | [评测协议与 Python 接口](docs/benchmark.md)、指标、抽样、缓存与绘图 |
| [docs/methods.md](docs/methods.md) | 已注册的模型与停止策略、候选方法及对照实验建议 |
| [scripts/](scripts/README.md) | 模型训练、Benchmark 运行入口和测试命令 |
| [tests/](tests/) | 数据处理、模型、评测协议和 Runner 回归测试 |
| [configs/](configs/) | 训练参数与[项目参数模板](configs/default.yaml)。Runner 的 `--config` 只接受已有实验生成的 `config.json` |
| [src/policies/](src/policies/README.md) | 可与任意已注册分类器组合的停止策略 |
| [notebooks/](notebooks/) | 探索性分析的预留目录 |
| [docs/progress_log.md](docs/progress_log.md) | 实验记录与组员分工 |

原始数据、划分索引、权重、预测缓存、实验输出和个人配置请留在本地。自定义模型依赖由接入者说明。

## 课程要求与参考

- Week 16 课堂展示占 20%，全组成员均须到场。Week 17（1 月 10 日）最终报告占 80%，由一名成员在 Gradescope 提交单个 PDF，正文不超过 5 页，参考文献除外，字号不小于 9pt。
- 课程允许使用生成式 AI 辅助编写代码，严禁用 AI 生成报告正文或展示幻灯片。请在[进展台账](docs/progress_log.md)持续记录尝试、结果、失败原因和实际分工。
- David Ha, Douglas Eck. *A Neural Representation of Sketch Drawings*. ICLR 2018.
- Ian J. Goodfellow, Jonathon Shlens, Christian Szegedy. *Explaining and Harnessing Adversarial Examples*. ICLR 2015.
