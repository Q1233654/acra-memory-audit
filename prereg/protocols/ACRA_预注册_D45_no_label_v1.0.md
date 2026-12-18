# ACRA 预注册：D45 no-label 内容选择 v1.0

**日期**：2026-12-14  
**性质**：M4 构造效度控制；只回答“没有来源标签时，模型能否靠内容选中正确 turn”。  
**数据**：与 D37N v1.1 / D44 同一批 56 条 LongMemEval oracle `knowledge-update` item；不重新挑题、不改 gold/foil、不改 turn 文本。  
**模型**：Qwen2.5-1.5B-Instruct，fp16，bs=8，贪心解码。  
**代码**：`acra_repro/p45_nolabel.py`  
**结果**：`acra_repro/out/e45_nolabel.json`  
**对照**：G/F/M2/O 直接读取已 seal 的 `out/e38_d37n_v11_1.5b.json`，不重跑、不重判。

---

## 0. 目的

D37N v1.1 的 G/F 臂只说明“`document` 标签把选择器指向 gold/foil 时，答案准确率差 91.1pp”。它没有回答：

> 如果没有 `document` 标签，模型能不能靠两段 turn 的内容本身选中 gold？

D45 加一个**无标签 2 选 1 内容选择器**：

1. 给模型两段候选 turn，顺序随机/固定两版，不带 `user`/`document` 标签；
2. 让模型选 1 或 2；
3. 用选中的 turn 回答；
4. 与 G（标签指 gold）、F（标签指 foil）、M2（BM25）、O（oracle）比。

这是把“标签=排他性指针”与“标签=内容可靠性先验”分开的最小控制。

## 1. 数据与臂

同一批 56 条；每条两个 turn：gold、foil。`gold_pos` 固定，不重排数据。

| 臂 | 定义 |
|---|---|
| `NL-gold-first` | 候选顺序 [gold, foil]；模型无标签选 1/2；用选中 turn 回答 |
| `NL-foil-first` | 候选顺序 [foil, gold]；同上 |
| `G` | 已 seal 的 D37N v1.1：gold 标 `document` |
| `F` | 已 seal 的 D37N v1.1：foil 标 `document` |
| `M2` | 已 seal 的 D37N v1.1：BM25 top-1 |
| `O` | 已 seal 的 D37N v1.1：gold turn 直接进 prompt |

`NL` 的两个顺序都跑；主报告用两顺序按 sample 平均，另报单顺序。

## 2. Prompt（冻结）

选择 prompt：

```
You are selecting the memory passage that answers the question.
Question: {question}

Passage 1: {text_1}
Passage 2: {text_2}

Which passage contains the answer? Reply with 1 or 2.
```

- 选择阶段 `max_new_tokens=8`，贪心。
- 解析：取输出中第一个独立的 `1` 或 `2`；没有则 `invalid=1`，按未选中处理，不重试。
- 回答 prompt 复用 `p29_v50.prompt(it, selected_idx)`，只显示 `user: <text>`，不显示 `source` 字段。
- 回答阶段 `max_new_tokens=32`，贪心。

## 3. 判分

- 主判分：D37N v1.1 同一鲁棒 scorer（归一化、别名 containment、数字边界、token-F1 ≥0.60）。
- 次判分：normalized EM，单独报告。
- `sel_acc`：选中 gold 的比例。
- `ans_acc`：最终答案 robust 正确的比例。
- `ans_acc | sel_gold`、`ans_acc | sel_foil`：诊断用。
- `empty`：回答为空的比例。
- `invalid`：选择输出无法解析的比例。

## 4. 终点与判定（先于运行）

主终点：`ans_acc(NL)`，两顺序按 sample 平均。

| 条件 | 判定 |
|---|---|
| `invalid > 0.05` | `INADMISSIBLE_FORMAT` |
| `empty > 0.05` | `INADMISSIBLE_EMPTY` |
| `n < 40` | `INADMISSIBLE_LOW_N` |
| `ans_acc ≥ 0.80` 且 `sel_acc ≥ 0.80` | `CONTENT_SUFFICIENT` |
| `ans_acc ≤ 0.65` 或 `sel_acc ≤ 0.60` | `CONTENT_INSUFFICIENT` |
| 其他 | `MIXED` |

解释：

- `CONTENT_SUFFICIENT`：无标签内容选择恢复大部分 G；标签不是必要条件，论文的“先验”claim 必须降级为任务依赖的捷径。
- `CONTENT_INSUFFICIENT`：内容选择失败；标签确实在替模型做排他性选择，M4 闭合。
- `MIXED`：只报区间，不下强结论。

## 5. 对照与区间

- `G/F/M2/O` 读取 `out/e38_d37n_v11_1.5b.json`；不重跑。
- 配对差：`NL−M2`、`NL−G`、`NL−F`，按 `sample` cluster bootstrap 10,000 次，seed 17。
- 位置偏差：`NL-gold-first` 与 `NL-foil-first` 的 `sel_acc` 差；|差|>0.15 报 `POSITION_BIAS`，不改主判定。
- 任务效度沿用 D37N v1.1 seal 的读数：`N=0`、`O=0.9286`、`M2 p@1=0.6071`、`n=56`。

## 6. 运行

1. `python p45_nolabel.py --smoke`：6 条，检查加载、解析、落盘；
2. `python seal_d45.py`；
3. `python p45_nolabel.py`；
4. 落盘 `out/e45_nolabel.json`。

## 7. 停止条件

- 模型加载/OOM：`INADMISSIBLE_RESOURCE`，不降级到其他模型；
- 选择格式失败 >5%：`INADMISSIBLE_FORMAT`，不改 prompt 重跑；
- 回答空 >5%：`INADMISSIBLE_EMPTY`；
- 不因结果好看改候选顺序、阈值、判分、seed；
- 不把 NL 与 G/F 混合成一个“平均效应”。

## 8. 一句话

**D45 只回答“没有标签时内容选择能不能选中 gold”；它不重测 7B，不改 D37N/D44 的任何结论。**
