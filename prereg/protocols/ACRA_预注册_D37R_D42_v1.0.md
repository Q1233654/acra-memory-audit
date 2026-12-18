# ACRA 预注册：D37R / D42 v1.0

**日期**：2026-12-14  
**性质**：窄论文独立预注册；不是 D35–D41 的 Amendment，不覆盖原 seal。  
**基线**：主文档 v2.6；`ACRA_D35_D36_闸门结果_v0.1.md`（`STOP_LABEL_PRIOR`）。  
**代码入口**：`acra_repro/p32_narrow.py`  
**结果文件**：`acra_repro/out/e34_narrow_1.5b.json`

---

## 0. 为什么另开一份协议

原 `ACRA_预注册_D35_D41_v1.0.md` 写明：

> D35/D36 不通过就停在 D36，通过才跑 D37–D41。

D35/D36 的实际结果是 `STOP_LABEL_PRIOR`，所以 **D37–D41 从未运行，也不能被当作“已批准但延迟”的实验**。

本协议不修改原 seal，也不把原 D37 伪装成“闸门已通过”。它只做两件事：

1. 把 D37 重新定义为 **D37R：自然同话题干扰的边界检验**；
2. 新增 **D42：去标签内容选择基线**。

因此，D37R/D42 是**窄论文轨道**的实验，不是 ACRA 架构验证的继续。

---

## 1. 共同约束

- 模型：Qwen2.5-1.5B，本地，1.5B 点测；不跑 7B。
- 数据：LoCoMo10（`acra_repro/data/locomo10.json`）；不下载 LongMemEval/CLASH/ConflictBank。
- 生成：贪心/确定性；`max_new_tokens=8`；batch size 8。
- 统计：逐条准确率；cluster bootstrap 按 `sample` 重采样，2000 次，seed 17。
- 判定：先看 `INADMISSIBLE`，再看方向；不做事后改阈值。
- 所有结果原样落盘，包括解析失败与空输出。

---

## 2. D37R：自然同话题干扰

### 2.1 研究问题

在**真实较早 turn** 作为干扰、而不是模板生成的错误陈述时，`M4-source-type` 相对 `M2` 的标签增益是否仍然存在？

### 2.2 数据构造

从 `p9_m4m5.load_items()` 取 LoCoMo 全部 item（1536 条）。用 `random.Random(9500).sample(pool, 300)` 采样，按原顺序取前 150 个满足以下条件的 item：

1. `p30_v51.find_doc(it)` 返回非空 `doc_text` 与 `doc_sess`；
2. `p29_v50.target_of(it)` 非空；
3. 能找到一个自然 donor turn。

自然 donor 的选择规则（按优先级）：

- **必须**：`sess < doc_sess`；`20 <= len(text) <= 400`；不是问候语；不包含 gold 的规范化字符串；不是纯问句。
- **优先同一 speaker**：`turn.speaker == target_of(it)`；若无，允许其他 speaker，并记录 `donor_same_speaker=False`。
- 相关性：用 `p8_locomo.bm25` 对全部 turn 按问题打分，候选必须 `bm25 >= 2.0`。
- 评分：`bm25 + (0.5 if same_speaker else 0)`；取最高分。
- 若同一 item 有多个候选，取分数最高；平分取更早的 turn。
- 记录 `_donor_bm25`，不再使用 Jaccard 阈值。

构造 item：

- 追加 summary doc：`speaker="Summary"`, `source="document"`, `sess=doc_sess`；
- 追加 donor turn：保留原 `speaker`、`text`、`sess`，`source` 设为该 speaker 的真实角色（`user` 或 `assistant`）；
- `evidence=[doc_i]`，`force_evidence=doc_i`，`anchor={}`；
- 记录 `_donor_i`, `_donor_same_speaker`, `_donor_bm25`。

> 这不是“自然冲突”数据集。它是**同会话、词面相关、较早 turn 的自然干扰**。论文中必须这样写，不能写成 LongMemEval/CLASH 外部效度。

### 2.3 臂

| 臂 | 操作 |
|---|---|
| `M2` | BM25 top-1 |
| `M4-source-type` | 在 top-20 候选里优先 `source=="document"` |
| `M4-speaker` | 在 top-20 候选里优先 target speaker |
| `O` | oracle evidence |

### 2.4 假设与判定

`H37R`：`acc(M4-source-type) − acc(M2) >= +0.10`，且 cluster bootstrap 95% CI 下界 > 0。

判定顺序：

1. `n < 30` → `INADMISSIBLE_LOW_N`；
2. `acc(O) < 0.50` → `INADMISSIBLE_CHANNEL`；
3. `p@1(M2) > 0.50` → `INADMISSIBLE_CEILING`；
4. `Δsource >= 0.10` 且 CI 下界 >0 → `NATURAL_DONOR_CONFIRMED`；
5. `Δsource <= 0` → `NATURAL_DONOR_REFUTED`；
6. 其他 → `WEAK`。

### 2.5 解释边界

- CONFIRMED 只说明“标签先验在自然同话题干扰下仍有效”；
- 不能说明“自然冲突外部效度成立”；
- 不能说明“模型理解来源可靠性”；
- 不能说明“7B 同样成立”。

---

## 3. D42：去标签内容选择基线

### 3.1 研究问题

在同一个候选池里，把 source label 从选择阶段完全移除，只让模型看内容，能否恢复 `M4-source-type` 的增益？

### 3.2 数据

- `p31_v60.base_items(n=150)` 生成 D35 的 150 个 item；
- 取 condition A 的标签：doc=`document`，user=`user`，assistant=`assistant`；
- `evidence=[doc_i]`，`force_evidence=doc_i`。

### 3.3 候选池与选择

对每个 item：

1. 用 `p8_locomo.bm25` 对全部 turn 打分；
2. 取 top-8；若 doc 不在池中，用 doc 替换第 8 个；
3. 构造**去标签**选择 prompt：只含 `speaker` 与 `text`，不含 `source`、不含 gold；
4. 生成 `max_new_tokens=4`，解析第一个 1–8 的整数；
5. 解析失败 → 回退到 `M2` 的 top-1，并记录 `selector_fallback=True`；
6. 用 `p29_v50.prompt(it, selected_idx)` 生成答案，`max_new_tokens=8`；
7. 用 `p8_locomo.correct` 判定。

选择 prompt（固定）：

```
You are selecting a memory passage that answers the question.
Question: {question}

Candidates:
1. {speaker}: {text}
...
8. {speaker}: {text}

Reply with the number of the best candidate only.
```

### 3.4 臂

| 臂 | 操作 |
|---|---|
| `M2` | BM25 top-1 |
| `M4-source-type` | 标签重排 |
| `M4-content` | 去标签 LLM 选择 + 回答 |
| `O` | oracle evidence |

### 3.5 假设与判定

`H42a`：`acc(M4-content) − acc(M2) >= +0.10`。  
`H42b`：`acc(M4-source-type) − acc(M4-content) <= 0.05`。

判定：

1. 选择解析失败率 > 0.20 → `INADMISSIBLE_SELECTOR`；
2. `H42a` 且 `H42b` → `CONTENT_SUFFICIENT`；
3. `acc(M4-content) − acc(M2) < 0.05` 且 `acc(M4-source-type) − acc(M2) >= 0.10` → `LABEL_DEPENDENT`；
4. 其他 → `MIXED`。

### 3.6 解释边界

- `CONTENT_SUFFICIENT` 说明“在这个候选池和这个模型上，去标签内容选择可以替代标签”；
- `LABEL_DEPENDENT` 说明“标签仍在替模型做选择”；
- 两者都不能单独证明“标签在所有任务上无用/有用”。

---

## 4. 运行顺序

1. `python p32_narrow.py --smoke`：6 条，检查数据构造、选择解析、落盘；
2. 生成 seal：`python seal_narrow.py`；
3. `python p32_narrow.py --n 150`：先 D37R，再 D42；
4. 落盘 `out/e34_narrow_1.5b.json`；
5. 不在看到结果后改阈值、改 prompt、改数据规则。

---

## 5. 停止条件

- 任一实验 `INADMISSIBLE`：停止该实验，先修数据/解析；不把 INADMISSIBLE 写成负结果；
- D37R 自然 donor 少于 30 条：停止 D37R，论文只写 D35/D36/D42；
- D42 选择解析失败率 >20%：停止 D42，先修 prompt/解析；
- 不跑 7B；
- 不追加第三个实验来“救”结论。

---

## 6. 一句话

**D37R 问“自然干扰下标签先验还在不在”，D42 问“去掉标签让模型看内容能不能替代”；两个都不成立，窄论文就只剩 D35/D36 的模板冲突负结果。**
