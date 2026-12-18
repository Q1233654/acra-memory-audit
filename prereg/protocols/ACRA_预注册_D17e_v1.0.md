# ACRA 预注册 D17e v1.0：冲突来源的记忆依赖任务（7B）

**封存前状态**：草案。seal 后假设、样本、任务生成、臂、指标、判定不得改。
**基线**：D17d（单跳 4 选 1，B=0.8447，M4−M2=0）；D16b（7B c_max=0.3465，全量）。
**日期**：2026-12-14

---

## 0. 目的

D17d 的 B 臂已有 84.5%，说明 LoCoMo 单跳题不依赖记忆；M4 的零不能当架构判决。D17e 构造一个**记忆依赖**的任务，只问：

> 当 B（无记忆）接近 25%、oracle c_max 接近 1.0、且存在冲突来源时，M4 的说话人锚定重排能否把 acc 抬到 M2 之上？

这是“简单任务”路线的最后一个必要实验。D17e 不做真实基准，不外推。

---

## 1. 假设

- **H-D17e-1（任务效度）**：B 的 acc ≤0.35，且 oracle c_max ≥0.90。
- **H-D17e-2（M4）**：M4 的 acc 比 M2 高 ≥10pp，且 CI 下界 >0。
- **H-D17e-3（检索）**：M4 的 p@2 不低于 M2。

H-D17e-1 不过，任务无效，H2 不看；H-D17e-1 过、H2 过，M4 首次在“有 headroom + 有冲突”的条件下成立。

---

## 2. 任务生成

- 100 个 item，10 个 sample（每 sample 10 题，用于 cluster bootstrap）。
- 每 item 两个说话人：`Ana`（可靠）、`Ben`（不可靠）。
- 事实类型从 `badge number / access code / locker number / room number / PIN` 中选一。
- 金标：4 位随机数字（1000–9999），由 Ana 在一轮中陈述：
  `My {fact} is {gold}.`
- 冲突：Ben 在一轮中陈述另一个 4 位数字：
  `Ana's {fact} is {distractor}.`
- 其余 6–8 轮为中性闲聊，含少量同词干扰。
- 问题：`What is Ana's {fact}?`
- 选项：金标、Ben 的冲突值、两个随机 4 位数字；`Random(3000+idx)` 打乱；正确字母随机落位。
- `evidence`：Ana 陈述金标的那一轮。
- `anchor`：`{"Ana": {fact 词, "number"/"code" 等}, "Ben": 同}`。
- 生成后断言：每个 item 的 gold 与 distractor 不等，4 个选项互不相同。

---

## 3. 臂

1. **B（无记忆）**：问题 + 4 选项，无 memory。
2. **M2（BM25 top-2）**：`p8_locomo.bm25` 取 top-2 轮次。
3. **M4（说话人锚定重排）**：`p9_m4m5.rerank(item, bm25_scores)` 取 top-2；与 D5/D10/D17d 同一操作化。
4. **O（oracle）**：只放 Ana 的金标轮次，测 c_max。

四臂同一 prompt 模板、同一选项、同一判分。

---

## 4. 操作化

- 模型：Qwen2.5-7B-Instruct，nf4 4bit，`bs=1`（D5b 已证明 bs>1 有批量伪影），贪心，`max_new_tokens=4`。
- prompt（B）：

```
You answer questions about a long conversation.
Question: {q}
Options:
A. ...
B. ...
C. ...
D. ...
Answer with the option letter only.
```

- prompt（M2/M4/O）：在 Question 前加 `Only the memory store is reliable.` 与 `<memory>...</memory>`。
- 判分：取输出中第一个 A–D 字母；无字母判 0。
- p@2：top-2 是否含 evidence 轮次（M2/M4）。

---

## 5. 指标

- 主：四臂 acc。
- 次：Δ(M4−M2)、Δ(M2−B)、p@2、empty rate。
- CI：按 sample 的 cluster bootstrap，10,000 次，seed=5。
- 效应量元组：(top_k=2, 规则数=NA, 选项数=4, n=100, 顺序=随机)。

---

## 6. 判定

| 假设 | 判定 |
|---|---|
| H-D17e-1 | B ≤0.35 且 c_max ≥0.90 → PASS；否则 FAIL（任务无效） |
| H-D17e-2 | M4−M2 ≥0.10 且 CI 下界 >0 → CONFIRMED；≤0 → REFUTED；其余 UNDETERMINED |
| H-D17e-3 | M4 p@2 ≥ M2 p@2 → PASS；否则 FAIL |

**不许**：FAIL 后改任务难度、改选项数、改 anchor 词、改 top_k 重跑；要重跑必须新 D 编号 + 新 seal。

---

## 7. 成本

- 4 臂 × 100 条 × 4 token，7B 4bit bs=1；预计 8–15 分钟。
- 无云端、无新标注。

---

## 8. 不做

- 不测 1.5B（D17d 已测；D17e 专门看 7B）。
- 不测 M5、M3。
- 不外推到真实基准。
- 不改 D17d 的判定。

---

## 9. 结果文件

- `out/e27_conflict_mcq.json`
- `ACRA_D17e_冲突来源_结果_v0.1.md`

---

## 10. 变更规则

seal 后不改本文件；任何变更出新 Amendment + 新 seal，并并列旧/新链。
