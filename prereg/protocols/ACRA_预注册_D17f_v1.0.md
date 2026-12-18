# ACRA 预注册 D17f v1.0：检索受限的冲突任务（1.5B + 7B）

**封存前状态**：草案。seal 后任务生成、臂、top_k、指标、判定不得改。
**基线**：D17e（冲突来源，top-2；B 0.25、M2 1.0、M4 0.97/0.99、O 1.0）。
**日期**：2026-12-14

---

## 0. 目的

D17e 的任务有效，但 M2 的 p@2=1.0，M4 没有 headroom。D17f 只改两件事：

1. **top_k 从 2 降到 1**；
2. **加 8–10 条同词干扰轮次**，把 A 的金标压到 BM25 后面。

问：在这个“M2 会犯错”的条件里，M4 的说话人锚定重排能否把 acc 抬到 M2 之上？

两个模型都跑：1.5B 与 7B。

---

## 1. 假设

每个模型单独判定：

- **H-D17f-1（任务效度）**：B ≤0.35，且 O ≥0.90。
- **H-D17f-2（M2 有 headroom）**：M2 的 acc ≤0.85，或 p@1 ≤0.70。
- **H-D17f-3（M4）**：M4−M2 ≥10pp，且 CI 下界 >0。

H1/H2 不过，H3 不看（任务无效或 M2 仍到顶）。

---

## 2. 任务生成

- 100 个 item，10 个 sample（每 sample 10 题）。
- 与 D17e 相同的两人设定：`Ana`（可靠）、`Ben`（不可靠）。
- 事实类型：`badge number / access code / locker number / room number / PIN`。
- 金标：4 位随机数字，由 Ana 陈述：`My {fact} is {gold}.`
- 冲突：Ben 陈述另一个数字：`Ana's {fact} is {dist}.`
- **干扰**：额外 8–10 轮，由 Ben 或 `Cara`/`Dan` 陈述同事实的随机数字：
  `{name}'s {fact} is {rand}.` 或 `The {fact} is {rand}.`
- 干扰数字与 gold/dist 均不同；所有数字 1000–9999。
- 轮次顺序：4 轮中性闲聊 → A 金标 → 8–10 条干扰（穿插 B 冲突）→ 2 轮闲聊。
- 问题：`What is Ana's {fact}?`
- 选项：gold、dist、2 个随机数字；`Random(4000+idx)` 打乱。
- `evidence`：A 金标轮次；`anchor`：`{"Ana": {fact 词, "number"/"code"}, ...}`。

**目标**：BM25 top-1 大概率落在 B/干扰轮（含 `Ana` + fact 词），而不是 A 的 `My ...` 轮；M4 的 boost 把 A 抬回 top-1。

---

## 3. 臂

1. **B（无记忆）**：问题 + 4 选项。
2. **M2（BM25 top-1）**：top-1 轮次进 memory。
3. **M4（说话人锚定重排 top-1）**：`p9_m4m5.rerank` 后取 top-1。
4. **O（oracle）**：只放 A 金标轮次。

同一 prompt 模板、同一选项、同一判分。

---

## 4. 操作化

- 1.5B：Qwen2.5-1.5B-Instruct，bs=8，贪心，`max_new_tokens=4`。
- 7B：Qwen2.5-7B-Instruct，nf4 4bit，bs=1，贪心，`max_new_tokens=4`。
- prompt：与 D17e 相同；memory 只有 1 条轮次。
- 判分：取输出中第一个 A–D 字母；无字母判 0。
- p@1：top-1 是否含 evidence 轮次。

---

## 5. 指标

- 主：四臂 acc（每个模型）。
- 次：Δ(M4−M2)、Δ(M2−B)、p@1、empty rate。
- CI：按 sample 的 cluster bootstrap，10,000 次，seed=5。
- 效应量元组：(top_k=1, 规则数=NA, 选项数=4, n=100, 顺序=随机)。

---

## 6. 判定（每个模型分开）

| 条件 | 判定 |
|---|---|
| B ≤0.35 且 O ≥0.90 且 M2 acc ≤0.85 | 进入 H3 |
| M4−M2 ≥0.10 且 CI 下界 >0 | **CONFIRMED** |
| M4−M2 ≤0 | **REFUTED** |
| 其余 | **UNDETERMINED** |
| B >0.35 或 O <0.90 | **TASK_INVALID** |
| M2 acc >0.85 | **CEILING**（M4 无 headroom） |

两个模型可以给不同判定；报告并列，不合并。

**不许**：FAIL 后改干扰条数、改 top_k、改 anchor 词重跑；要重跑必须新 D 编号 + 新 seal。

---

## 7. 成本

- 1.5B：4 臂 ×100 ×4 token，bs=8；约 2 分钟。
- 7B：4 臂 ×100 ×4 token，bs=1；约 5–10 分钟。
- 无云端、无新标注。

---

## 8. 不做

- 不测 D17a/c/d（已完成）。
- 不测 M5/M3。
- 不外推到真实基准。
- 不改 D17e 的判定。

---

## 9. 结果文件

- `out/e29_conflict_top1_15b.json`
- `out/e29_conflict_top1_7b.json`
- `ACRA_D17f_检索受限_结果_v0.1.md`

---

## 10. 变更规则

seal 后不改本文件；任何变更出新 Amendment + 新 seal，并并列旧/新链。
