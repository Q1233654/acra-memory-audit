# ACRA 预注册：D31–D34 v1.0

**生成**：2026-12-14
**基线**：主文档 v2.5；D23–D30 结果 v0.1
**范围**：D31 修 D25；D32 强检索；D33 自然来源；D34 自然干扰。1.5B 全跑；7B 条件跑 D31/D34。
**状态**：预注册；代码 seal 后不改判定、样本、seed、阈值。

---

## 0. 目的

D23–D30 留下了三个未解问题：

1. **D25 无效**：oracle 低于 M2，evidence 映射坏了。D31 用“答案-bearing turn”重建 evidence，先让 O≥M2，再测时间更新。
2. **D28 没测到 frontier**：p@1=0。D32 用 bge-small pair-score 重排 BM25 top-50，先把 p@1 抬起来，再测 M4 是否还有独立价值。
3. **D27 的 document 标签是人为的**：D33 改用真实 LoCoMo session summary/observation 作为 document 来源。
4. **D24 的冲突是模板句**：D34 改用另一段真实 LoCoMo 对话中的自然轮次做干扰，去掉模板。

---

## 1. 数据与样本

| 实验 | 数据 | n | seed |
|---|---|---|---|
| D31 | LoCoMo category 2，答案-bearing turn 重建 evidence | min(120, 可用) | 9100 |
| D32 | D24 自然文本 + 控制冲突 | 200 | 1000 |
| D33 | LoCoMo session_summary / observation 含 gold | min(150, 可用) | 9500 |
| D34 | LoCoMo 自然文本 + 自然 donor 轮干扰 | 200 | 9600 |

模型：Qwen2.5-1.5B-Instruct，fp16，贪心，max_new_tokens=8，bs=8。7B 只在 D31/D34 通过后确认。

---

## 2. 公共定义

- 检索：BM25 `P8.bm25`，k1=1.2，b=0.75。
- M2：BM25 top-1。
- M4-speaker：top-20 候选内，目标说话人优先，取其中 BM25 最高；无则 M2。
- M4-recency：top-20 内，最新 session 优先，取 BM25 最高；无则 M2。
- M4-speaker+recency：目标说话人优先，再取其中最新 session；无目标则退 M4-recency。
- M4-source-type：`source=document` 优先，取 BM25 最高；无则 M2。
- O：oracle evidence 全部放入 memory。
- 判分：`P8.correct`；cluster bootstrap 95% CI；主终点 Δ。

---

## 3. D31｜修正 evidence 的时间更新

**问题**：D25 的 oracle 失效；修正 evidence 后，时间更新下说话人/recency 是否有效？

**数据**：
- LoCoMo category 2；对每题，取所有 `gold` 文本（大小写/标点归一）出现在 turn 中的轮次，作为 `evidence`；无答案-bearing turn 的题剔除。
- 在 session 0 插入一条旧值冲突轮（另一说话人；gold 年份 −1，或 "an earlier date"）。
- 结果标 `fallback="temporal_update_corrected"`。

**臂**：M2、M4-speaker、M4-recency、M4-speaker+recency、O。

**判定**：
- 先做 oracle sanity：`O < M2` → `INADMISSIBLE`，不解释。
- 主终点：`M4-speaker+recency − M2 ≥ 10pp` → `CONFIRMED`。
- `M4-speaker ≈ M2` 且 `M4-recency > M2` → `RECENCY_NECESSARY`。
- 若 `M4-speaker+recency ≤ M4-recency` 且两者都 >M2 → `SPEAKER_REDUNDANT`。
- 双负 → `REFUTED`。

---

## 4. D32｜强检索 frontier

**问题**：把 p@1 抬到 ≥0.5 后，M4 还有独立价值吗？

**数据**：D24 的 200 题（自然 LoCoMo + 控制冲突）。

**检索器**：
1. `bm25`：BM25 top-50。
2. `pairscore`：BM25 top-50 候选，用 bge-small-en-v1.5 对 `(question, candidate)` 拼接文本做 pair embedding，按余弦重排；取 top-1。
3. `hybrid`：BM25 + bge-small dense RRF（作为对照，不主判）。

**臂**：M2、M4-speaker。

**判定**：
- 主终点：`pairscore` 的 M2 p@1。
- p@1 < 0.50 → `RETRIEVAL_FAIL`（frontier 没测到）。
- p@1 ≥ 0.50 且 Δ(M4−M2) ≥10pp → `INDEPENDENT`。
- p@1 ≥ 0.50 且 Δ<5pp → `RETRIEVAL_LIMITED`。
- 中间 → `MIXED`。

---

## 5. D33｜自然来源类型

**问题**：用真实 session summary/observation 当 document，source-type 还成立吗？

**数据**：
- LoCoMo 每题：在 `session_summary` 或 `observation` 中找含 gold 的句子/条目；取第一条作为 document。
- 若找不到，剔除；n≤150，seed=9500。
- 插入 `source=user` 目标说话人冲突轮（含问题关键词 + 错误答案）和 `source=assistant` 另一说话人冲突轮。
- document 句子的 `speaker="Summary"`，`source="document"`；`force_evidence` 指向它。

**臂**：M2、M4-speaker、M4-source-type、M4-full、O。

**判定**：
- `source-type − M2 ≥10pp` → `CONFIRMED`。
- `source-type − speaker ≥10pp` → 机制是来源类型，不是说话人。
- `full ≈ source-type`（差 <5pp）→ 说话人冗余。
- 都 ≤M2 → `REFUTED`。

---

## 6. D34｜自然 donor 干扰

**问题**：把模板冲突换成另一段真实 LoCoMo 轮次，M4 还成立吗？

**数据**：
- 200 题，seed=9600。
- 对每题，从**另一 sample** 的 turns 中选一条与问题 BM25 相似度最高、长度 ≥20、且不含 gold 的自然轮次，原样复制为干扰轮（`source=assistant`）；不生成模板句。
- 插入后 M2 top-1；M4 候选 top-20。

**臂**：M2、M4-speaker、M4-full、O。

**判定**：
- 若 M2 p@1 > 0.50 → `CEILING`（自然干扰没压住检索）。
- 若 p@1 ≤ 0.20 且 M4−M2 ≥10pp → `CONFIRMED`。
- 若 p@1 ≤0.50 且 Δ≤0 → `REFUTED`。
- 其余 `UNDETERMINED`。

**注意**：donor 轮是自然文本，但不一定语义冲突；这是“自然文本干扰”，不是“自然分歧”。

---

## 7. 统计与判定

- 主终点：D31、D32、D33、D34 各一个；Holm 校正 4 个。
- 判定六态：CONFIRMED / REFUTED / UNDETERMINED / INADMISSIBLE / RETRIEVAL_FAIL / CEILING。
- 失败不改阈值/seed；重跑新 D 编号 + 新 seal。

---

## 8. 输出

- `out/e32_v51_1.5b.json`；日志 `out/v51_1.5b.log`。
- seal：`prereg/D31_D34_v1.0_seal.json`，含协议/代码 sha256。
- 报告：`ACRA_D31_D34_结果_v0.1.md`。

---

## 9. 一句话

**D31 先修 oracle，D32 先修检索，D33 把 document 换成真实 summary，D34 把模板冲突换成真实 donor 轮；四个都不通过，就说明 D23–D30 的正结果有边界。**
