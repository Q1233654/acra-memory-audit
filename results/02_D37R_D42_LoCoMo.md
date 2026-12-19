# ACRA D37R / D42 结果 v0.1

**日期**：2026-12-14  
**协议**：`ACRA_预注册_D37R_D42_v1.0.md`，sha256 `72038bcd7f232b8bb0bc7e1c1b7a05a5f23267dc2b5d98e8ab64b5e6b47e73a4`  
**代码**：`code/p32_narrow.py`，sha256 `1ff9e22549f0d6b8c5ea704eaf716c5cb5bcd7e7645f4c80ab483a663a18ce1c`（与封存值一致）  
**模型**：Qwen2.5-1.5B-Instruct（fp16，贪心，max_new_tokens=8）  
**数据**：LoCoMo10；D37R 为同会话自然 donor fallback，不是 LongMemEval  
**执行**：AI 实验会话（自动化），smoke → seal → full；未改 seal 后参数

**说明**：本报告引用的协议、代码、seal 与 JSON 均已随本仓库发布，分别在 `prereg/protocols/`、`code/`、`prereg/`、`out/`。

---

## 0. 一句话

**1.5B 上，标签先验在自然同会话 donor 下仍存在，但从 +47.3pp 缩到 +14.2pp；去掉标签、让模型只看内容，原顺序下能恢复 +33.9pp，但反转候选顺序只剩 +14.3pp。source−content 的点估计差是 13.4pp，95% CI 为 [0.0, 26.1]；下界为 0 是离散 bootstrap 在 10 个 cluster 上的分位数产物，换种子可在 0.0 与 +0.9pp 之间波动；按条目 McNemar p=0.024。因此残差位于 5% 边界：不能称“可靠的标签溢价”，也不能称“零”。7B 上方向不一致：D37R 只剩 +6.6pp（CI 跨零，WEAK）；D42 的 content 选择为 53.6%、source 为 46.4%，source−content gap = −7.14pp，95% CI [−15.70, 1.77] 跨零；按点估计触发 CONTENT_SUFFICIENT，但不能称“足够”。**

这不是“标签全是假的”，也不是“标签就是 trust”。它是一个**分解结果**：标签效应 = 可被内容选择恢复的部分 + **不确定的**残差。

---

## 1. 总表

| 实验 | n | 主比较 | 结果 | 判定 |
|---|---:|---|---:|---|
| D35（已有） | 112 | M4-source − M2，构造标签实验 | 正确标签 +47.3pp；换标签 0.0 | LABEL_PRIOR |
| D36（已有） | 112 | 错贴 document | −20.5pp | LABEL_PRIOR |
| **D37R** | 106 | 自然同会话 donor，M4-source − M2 | **+14.15pp**，CI [1.96, 27.38] | **NATURAL_DONOR_CONFIRMED** |
| **D42** | 112 | 去标签内容选择 M4-content − M2 | **+33.93pp**；gap 13.39pp，CI [0.0, 26.1] | **MIXED（point）**；gap 位于 5% 边界（McNemar p=0.024；cluster=10，CI 不稳），不称可靠溢价，也不称零 |
| **D37R-7B** | 106 | 7B 复现，M4-source − M2 | **+6.60pp**，CI [−4.35, 19.13] | **WEAK**（不复现 1.5B 的 CONFIRMED） |
| **D42-7B** | 112 | 7B 去标签内容 − M2 | **+50.00pp**；content 53.57% > source 46.43% | **CONTENT_SUFFICIENT（点估计；CI 跨零，不稳健）** |

---

## 2. D37R｜自然同会话 donor

**设计**：LoCoMo 中取真实较早 turn 作为 donor；优先同 speaker；BM25 ≥ 2.0；doc 标 `document`，donor 标其真实 `user`/`assistant`。  
**注意**：这是“自然同话题干扰”，不是“自然冲突”；donor 不保证语义矛盾。

| 臂 | acc | p@1 |
|---|---:|---:|
| M2 | 0.3585 | 0.2547 |
| **M4-source-type** | **0.5000** | **0.5660** |
| M4-speaker | 0.3396 | 0.0000 |
| O | 0.6981 | 1.0000 |

- `Δsource = +14.15pp`，95% CI **[+1.96, +27.38]**（cluster bootstrap，5000 次，seed 17；聚类单位为 conversation，共 10 个）。
- `donor_same_speaker_rate = 45.28%`；`donor_bm25_mean = 7.74`。
- 判定：`NATURAL_DONOR_CONFIRMED`（n≥30、O≥0.50、M2 p@1≤0.50、Δ≥10pp、CI 下界>0）。

**读法**：

- 自然 donor 下仍有正增益，但比 D35 的模板冲突（+47.3pp）小很多。
- M4-speaker 没有增益（33.96%），说明这里的效应仍主要来自 `document` 标签，不是 speaker。
- 与 D34 的随机跨对话 donor（−0.5pp）相比，**donor 的构造方式决定效应是否出现**：同会话、词面相关的 donor 能保留一部分标签先验；随机 donor 不能。

---

## 3. D42｜去标签内容选择

**设计**：D35 condition A 的 112 个 item；候选池 BM25 top-8，强制包含正确 doc；选择 prompt 不含 `source` 标签，只给 speaker + 文本；模型选 1–8，再用该候选回答。

| 臂 | acc | p@1 |
|---|---:|---:|
| M2 | 0.0714 | 0.0000 |
| **M4-source-type** | **0.5446** | 0.6250 |
| **M4-content（去标签）** | **0.4107** | 0.1964 |
| O | 0.7054 | 1.0000 |

- `Δsource = +47.32pp`。
- `Δcontent = +33.93pp`。
- `gap = source − content = +13.39pp`，95% CI **[0.0, 26.1]**。
- `selector_fallback_rate = 2.68%`；选择耗时 5.3s，回答耗时 4.54s。
- 判定：预注册点估计为 `MIXED`（content 达到 ≥10pp，但 gap >5pp）；post-hoc CI 包含 0（下界为 0），不能因此接受 `CONTENT_SUFFICIENT`，也不能建立 non-inferiority。两者都报。

### 3.1 D42 敏感性（探索性，非原 seal）

同一批 112 条，换选择 prompt / 反转候选顺序，不改主判定：

| 变体 | acc | p@1 | fallback | Δ vs M2 |
|---|---:|---:|---:|---:|
| 原顺序 | 0.4107 | 0.1964 | 2.68% | +33.9pp |
| answer-focus | 0.4464 | 0.1964 | 0.00% | +37.5pp |
| 反转顺序 | **0.2143** | 0.2054 | 13.39% | **+14.3pp** |

反转顺序后准确率下降 **19.6pp**，但 p@1 几乎不变（19.6% vs 20.5%）。说明去标签选择对位置/顺序敏感；`+33.9pp` 是**原顺序下的估计**，不是稳健上界。这个敏感性影响的是 content 估计，不是 source 臂：反序后 content 降至 21.4%、gap 升至 33.0pp，说明 +33.9pp 是原顺序下的上界、13.4pp 是 gap 的下界。

**读法**：

- 去掉标签后，内容选择在原顺序下能恢复 **71.7%** 的标签增益（33.93 / 47.32）；反序下约 30%（14.3 / 47.3）。
- content 的 p@1 只有 19.64%，远低于 source 的 62.50%；它靠回答阶段部分补救。点估计 gap 13.39pp，95% CI [0.0, 26.1]；下界为 0 是 10 个 cluster 上离散 bootstrap 的分位数产物，McNemar p=0.024，残差位于 5% 边界，不能称“可靠的标签溢价”，也不能称“零”。
- 因此，标签不是“纯标签幻觉”；它确实提供了内容选择之外的信息。但这个信息是否是“可靠性”，D35/D36 已经给出否定：标签可以被换、可以被贴错。

---

## 4. 三个结果合起来

| 证据 | 说明 |
|---|---|
| D35（构造标签） | 正确标签 +47.3pp；换标签 0.0 |
| D36 | 错贴 document −20.5pp；标签可被错误内容利用 |
| D37R | 自然同会话 donor +14.2pp；先验存在但衰减 |
| D42 | 去标签内容选择 +33.9pp；内容能恢复大部分，残差 13.4pp 位于 5% 边界（McNemar p=0.024；cluster=10，CI 不稳） |

**结论**：

> source label 既不是“纯噪声”，也不是“可靠性”。它是一个**可被内容部分替代的先验**；点估计提示可能有残差，但 gap 的 95% CI 包含 0（下界为 0），不能确认独立作用。当标签与内容解耦时，这个先验会反过来伤害准确率。

---

## 5. 7B 复现（独立 seal）

协议：`ACRA_预注册_D37R_D42_7B_v1.0.md`；模型 Qwen2.5-7B-Instruct 4bit nf4；batch=1。

| 实验 | n | M2 | source | content | O | 结果 |
|---|---:|---:|---:|---:|---:|---|
| D37R-7B | 106 | 0.3868 | 0.4528 | — | 0.6038 | +6.60pp，CI [−4.35, 19.13]，**WEAK** |
| D42-7B | 112 | 0.0357 | 0.4643 | **0.5357** | 0.5804 | content +50.00pp，source +42.86pp；gap −7.14pp，CI [−15.70, 1.77]；**CONTENT_SUFFICIENT（点估计；CI 跨零，不稳健）** |

7B 的 D42 内容选择 p@1=25.89%，source p@1=62.50%；content 的点估计在回答阶段略高，但 gap 的 CI 跨零，不能称稳健反超。D37R-7B 的 source 仍略高于 M2，但 CI 跨零，不能称复现。

**解释（谨慎）**：在这个 7B 4bit 检查点上，D37R 仍略高但 CI 跨零，D42 的 content 点估计略高于 source 但 gap CI 跨零。数据支持“这两个检查点/任务之间不一致”，不支持“标签边际价值随模型能力下降”这一一般规律；也没有第三个规模。

---

## 6. 限制

- 只有两个规模：1.5B fp16 与 7B 4bit；没有 7B fp16，也没有第三个规模。7B 结果是 4bit 点测，不能当精确的规模律。
- D37R 是 LoCoMo 同会话自然 donor，不是 LongMemEval/CLASH/ConflictBank 的自然冲突。
- D37R 的 donor 由 BM25 选，可能偏向词面相关；`same_speaker` 只有 45.28%。
- D42 主结果只用一个选择 prompt；探索性敏感性显示反转顺序掉 19.6pp，`+33.9pp` 不是稳健上界。`M4-content` 的选择准确率仍低（p@1 19.64%）。
- D35/D36 是构造性标签实验；受控 LoCoMo 的冲突仍是构造的。
- 不能把 D42 的 MIXED 写成“内容选择无效”；它明显有效。也不能把 13.4pp 写成“可靠溢价”，同样不能写成“零”；它位于 5% 边界（McNemar p=0.024；cluster=10，CI 不稳）。
- 7B 不是 1.5B 的放大版：D37R 不复现；D42 的 content 点估计略高于 source，但 gap CI 跨零。两个检查点/任务之间不一致，不能推出规模规律，也不能把两个模型混成一个平均效应。

---

## 7. 后续

1. 不追加实验救结论；若未来再补，必须新编号 + 新 seal。
2. 保持 D37R 为 exploratory natural-donor，不标 external validity。
