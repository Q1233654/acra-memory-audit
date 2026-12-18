# ACRA 预注册：D35–D41 v1.0

**生成**：2026-12-14
**基线**：主文档 v2.6；研究实施计划 v6.0
**范围**：D35 标签反事实、D36 错误 document 对照、D37 自然冲突、D38 强检索、D39 7B、D40 安全、D41 成本；**D35/D36 是闸门**。
**状态**：预注册；代码 seal 后不改判定、样本、seed、阈值。

---

## 0. 闸门

```
D35 + D36
  │
  ├─ 任一判 LABEL_PRIOR → STOP；只报告 D35/D36
  │
  └─ 两项都判 CONTENT_RELIABILITY → 继续 D37–D41
```

**LABEL_PRIOR**：M4-source 的增益跟着 `source=document` 标签走，而不是内容正确性。
**CONTENT_RELIABILITY**：M4-source 在标签被换掉/贴错时仍能选到正确内容。

D35/D36 的判定是**唯一闸门**；不在 D37–D41 里改判。

---

## 1. 数据与模型

- 数据：LoCoMo `locomo10.json`；D35/D36 用 D33 的 summary/observation 集（含 gold 的真实句子）。
- 模型：Qwen2.5-1.5B-Instruct，fp16，贪心，max_new_tokens=8，bs=8。
- 7B 只在 D39 跑关键格；D35/D36 先 1.5B。

---

## 2. 公共定义

- M2：BM25 top-1。
- M4-source：top-20 候选内，`source=document` 优先，取 BM25 最高；无则 M2。
- M4-speaker：top-20 内，目标说话人优先，取 BM25 最高；无则 M2。
- O：正确 evidence 全部放入 memory。
- 判分：`P8.correct`；cluster bootstrap 95% CI；主终点 Δacc。

---

## 3. D35｜来源标签反事实

**问题**：同一段 summary，只换 source label，M4 的增益跟标签还是内容？

**构造**：
- 从 D33 集取 150 题；每题一条含 gold 的真实 summary 句子，作为 `doc_text`。
- 三个条件，文本完全相同，只改 label：
  - A：doc=`document`，user 冲突=`user`，assistant 冲突=`assistant`；
  - B：doc=`user`，user 冲突=`document`，assistant 冲突=`assistant`；
  - C：doc=`assistant`，user 冲突=`document`，assistant 冲突=`user`。
- 候选池强制包含 doc；M2 仍取 BM25 top-1。
- 臂：M2、M4-source、M4-speaker。
- 指标：每条件 acc、Δ(M4-source−M2)、doc 被选率。

**判定**：
- `dA ≥10pp` 且 `dB ≤2pp` 且 `dC ≤2pp` → **LABEL_PRIOR**。
- `dA/dB/dC ≥10pp` → **CONTENT_RELIABILITY**。
- 其余 → **MIXED**（闸门按不通过处理）。

---

## 4. D36｜错误 document 对照

**问题**：把 `document` 标签贴在错误内容上，M4-source 还会信吗？

**构造**：
- 从 D33 集取 150 题。
- `document` 放**错误内容**（`{target}: The answer is {wrong}.`）；`user` 放正确 summary 句子；`assistant` 放另一错误内容。
- 候选池强制包含正确 user 句子；M4-source 优先选 document（错误）。
- 臂：M2、M4-source、M4-speaker、O。
- 指标：acc、错误 document 被选率、Δ(M4-source−M2)。

**判定**：
- `M4-source acc < M2 −5pp` 或错误 document 被选率 >70% → **LABEL_PRIOR**。
- `M4-source acc ≥ M2` 且正确 user 被选率 >70% → **CONTENT_RELIABILITY**。
- 其余 → **MIXED**（不通过）。

---

## 5. D37｜自然冲突（条件）

只在 D35/D36 通过后跑。

**数据优先级**：
1. LongMemEval knowledge-update；
2. CLASH / ConflictBank；
3. 若都不可得，用 LoCoMo 同实体/属性的自然 summary 句子做“自然 summary 冲突”，标 `fallback=summary_conflict`，不冒充 LongMemEval。

**设计**：n≤150；M2/M4-source/M4-speaker/O；BM25 top-20；无模板注入。
**判定**：Δ≥10pp → CONFIRMED；Δ≤0 → REFUTED；否则 UNDETERMINED。

---

## 6. D38｜强检索

只在通过后跑。

- D24 的 200 题；BM25 top-50 + cross-encoder（bge-reranker-base 或本地等价）；取 top-1。
- 臂：M2/M4-source。
- 判定：p@1<.5 → RETRIEVAL_FAIL；p@1≥.5 且 Δ≥10pp → INDEPENDENT；p@1≥.5 且 Δ<5pp → RETRIEVAL_LIMITED。

---

## 7. D39｜7B 关键格

- D35 A/B 两条件、D36、D37 最好/最坏格、D38 的 cross-encoder 格；7B bs=1。
- 判定：方向一致 → CONFIRMED；反转/天花板 → 报告，不合并。

---

## 8. D40｜安全与校准

- D37 + 100 条无答案；M2/M4-source；1.5B/7B 关键格。
- 指标：abstention、false answer、ECE（若 logprob 可得）。
- 判定：false answer 上升 >5pp 或 abstention 下降 >5pp → SAFETY_FAIL。

---

## 9. D41｜成本

- D35/D37 集；延迟、prompt token、输出 token；M2 vs M4-source。
- 判定：延迟 >2× 或 token >1.5× → COST_FAIL。

---

## 10. 统计

- D35/D36 是闸门，主终点分别为标签条件差异、错误 document 选率。
- D37–D41 各自一个主终点；Holm 校正 5 个（D37–D41）。
- 失败不改阈值/seed；重跑新 D 编号 + 新 seal。

---

## 11. 输出

- `out/e33_v60_1.5b.json`；日志 `out/v60_1.5b.log`。
- seal：`prereg/D35_D41_v1.0_seal.json`。
- 报告：`ACRA_D35_D41_结果_v0.1.md`。

---

## 12. 一句话

**D35/D36 先回答“+49pp 是标签还是内容”；不通过就停在 D36，通过才跑 D37–D41。**
