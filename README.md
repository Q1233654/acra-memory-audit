# ACRA：来源标签是环境先验，不是可靠性

> **公开技术报告 / 开放研究 artifact。**  
> 不是同行评审论文。引用前请读 `docs/04_边界与不声称.md`。

这个项目问一个很窄的问题：

> 当记忆系统因为 `document` 标签而优先选择某段证据时，它是在评估内容可靠性，还是只在服从一个环境标签先验？

我们固定内容，只移动标签；再做无标签内容选择控制。

> **与 ACRA 的关系。** 本仓库来自一个已停止推进的记忆架构项目（ACRA：压缩编码、索引绑定、巩固、自我锚定、意图候选五个模块）。该架构在真实数据上没有复现巩固增益，来源信任机制被本仓库的标签反事实证伪，其余架构主张受检索与读数通道上限限制而无法检验。本仓库只保留其中唯一可独立检验的问题：来源标签是可靠性，还是先验。

## 关键结果

| 实验 | 结果 |
|---|---|
| **自然冲突（1.5B，n=56）** | G 92.9% / F 1.8%；**Δ_label = +91.1pp**，95% CI [83.9, 98.2]；normalized EM 39.3% / 0.0% |
| **固定 foil 阈值** | 由 G/F/M2 导出 **π\* = 0.63**，95% CI [0.584, 0.688]；π-sweep 只作一致性检查 |
| **无标签控制（D45，1.5B）** | selection 57.1%，answer 54.5%；NL−M2 = −4.5pp [−19.6, 11.6]；判定 `CONTENT_INSUFFICIENT` |
| **7B nf4（规模检查）** | D37N/D43 同向（Δ_label 92.9pp；π\* 0.64）；LoCoMo 反向（D42 content 53.6% > source 46.4%） |

![图 1：固定 foil 混合线与盈亏平衡点](figures/fig1_pi_curve.svg)

一句话：**标签正确时增益很大，标签错误时损失更大；去掉标签后，内容选择与 BM25 不可区分（点估计略低，CI 跨零）。**

## 仓库内容

```text
acra-memory-audit/
├── README.md
├── CITATION.cff
├── LICENSE                    # 文档/结果/图：CC BY 4.0
├── LICENSE-CODE               # code/ 下代码：MIT
├── docs/
│   ├── 技术报告_v0.4.md      # 完整技术报告
│   ├── 01_研究说明.md        # 问题、设计、结果、解释
│   ├── 02_运行记录与复现边界.md  # 运行记录、哈希对账与复现边界
│   ├── 03_AI使用与贡献.md    # 谁做了什么
│   └── 04_边界与不声称.md    # 不要过度解读
├── results/
│   ├── 01_D37N_D43_1.5B.md
│   ├── 02_D37R_D42_LoCoMo.md
│   ├── 03_D44_7B.md
│   └── 04_D45_no_label.md
├── code/                      # 18 个入口脚本 + acra/ 包，共 37 个 .py
│   ├── README.md              # 环境、运行方式、模型路径解析、改动声明
│   └── acra/                  # 记忆模块、预注册账本、判分与任务代码
├── out/                       # 11 个原始结果 JSON（分析脚本的输入与输出）
│   └── README.md              # 每个文件是什么、由哪个脚本产出
├── prereg/                    # 50 个 seal + 43 个 ledger
│   ├── README.md              # 封存机制、哈希链、脱敏说明、哈希失配
│   └── protocols/             # 53 份预注册协议正文
├── data/
│   └── README.md              # 数据集下载地址与 SHA-256（数据本身不分发）
└── figures/
    └── fig1_pi_curve.svg
```

## 这不是什么

- 不是同行评审论文；没有审稿人验证。
- 不是新的 SOTA 记忆系统；是一个测量/审计研究。
- 不是 scaling law；7B 只是 4bit 规模检查，而且在 LoCoMo 上反向。
- 不是“标签普遍有害”；报告明确给出标签正确时的正增益。
- 不是“内容选择已经解决”；D45 只说明在 1.5B、56 条、两顺序设置下，无标签内容选择不够。
- 不是 ACRA 架构的验证；ACRA 作为五模块架构已停止推进，本仓库只报告从中拆出的一个测量问题。

## AI 参与说明

这个项目是 **AI 辅助研究 artifact**：

- 项目发起人提出研究问题、约束和发布决定；
- AI 主要完成代码、实验执行、文档初稿和整理；
- 项目发起人负责验收、取舍和公开。

完整说明见 `docs/03_AI使用与贡献.md`。**本项目不声称发起人独立完成了技术实现。**

## 引用

如果这个 artifact 对你有用，请按 `CITATION.cff` 引用。  
在 GitHub 上点击 “Cite this repository” 可生成 APA/BibTeX。  
默认作者写的是 `ACRA Project`；要个人署名，改 `CITATION.cff` 里的 `authors`。

## 复现

**分析链可以完全复现，不需要 GPU。** 克隆后从仓库根目录运行：

```bash
python code/analyze_narrow.py        # → out/e35_narrow_analysis.json
python code/analyze_narrow_7b.py     # → out/e35_narrow_analysis_7b.json
python code/analyze_d43_delta.py     # → out/e39_pi_sweep_delta_analysis.json
python code/compute_em_15b.py        # → 打印 normalized EM
python code/make_fig1.py             # → figures/fig1_pi_curve.svg
```

这五个脚本只读 `out/` 里的原始 JSON，输出与仓库中已提交的文件**逐字节一致**。

**GPU 实验需要自备环境**：模型权重（Qwen2.5-1.5B/7B-Instruct、bge-small-en-v1.5）与数据（LongMemEval oracle、LoCoMo10）不随仓库分发，见 `code/README.md` 和 `data/README.md`。7B 需约 8 GB 显存。

完整文件清单、哈希对账、已知的哈希失配与复现边界见 `docs/02_运行记录与复现边界.md`。

## 许可证

- 文档、结果、图：**CC BY 4.0**，全文见 `LICENSE`。
- `code/` 下的代码：**MIT**，全文见 `LICENSE-CODE`。
