# ACRA 预注册 D16 v1.0：通道审计

**封存前状态**：草案。seal 后本文件的假设、臂、指标、判定、停止规则均不得修改；要改必须出新 Amendment + 新 seal。
**基线**：主文档 v2.3；研究实施计划 v3.0 的 G1。
**日期**：2026-12-13

---

## 0. 目的

D15 在自然检索上得到 M4 +1.08pp ns、M5 −1.08pp ns、IC −0.54pp，并给出双天花板：p@2=0.335、c_max=0.26。D16 只回答一个问题：

> 在 LoCoMo 上，把检索从 BM25 换成 hybrid + 重排，能否把 p@2 抬到 ≥0.60、把 oracle c_max 抬到 ≥0.50？

这是 G1 闸门。D16 不过，D17/D18/D19 全部不跑。

---

## 1. 假设

- **H-D16-1（检索）**：hybrid（BM25 + bge-small dense，RRF）再加重排，在 test split 上的 turn-level p@2 ≥ 0.60。
- **H-D16-2（读数）**：oracle 把金标 evidence 轮次直接放进 prompt 时，test split 上的 c_max ≥ 0.50。

两条都过才算 PASS。

---

## 2. 数据与切分

- 数据：`data/locomo10.json`，与 D5/D15 同一加载器（`p9_m4m5.load_items`）。
- 样本：`random.Random(1000).sample(items, 200)`，与 D5/D15 同集，保证可比。
- 切分：按 `sample` 索引奇偶切，不按 item 随机切，避免同一段对话跨 split 泄漏。
  - dev：`sample % 2 == 0`
  - test：`sample % 2 == 1`
- 臂选择只在 dev 上做；判定只在 test 上做。test 的数字不参与选臂。

---

## 3. 臂

三个检索臂，chunk 固定为 1 轮（turn-level）：

1. **B（BM25）**：`p8_locomo.bm25`，k1=1.2，b=0.75，取 top-20。
2. **H（hybrid）**：BM25 top-20 与 bge-small dense top-20 做 RRF（k=60），取 top-20。
3. **HR（hybrid + 重排）**：取 H 的 top-10，用 Qwen2.5-1.5B-Instruct 做 relevance 判断（prompt 见 §4.3），按“yes”重排；同分按 H 分数。

**离线约束（封存前声明）**：本地无 cross-encoder 权重，且 HF 连接超时。因此重排器预注册为 **LLM yes/no 重排**，不是 cross-encoder。若未来 cross-encoder 可用，另出 D16b；D16 的判定不依赖它。

**不做 chunk 2/4**：v1.0 只测 turn-level。若 HR 的 p@2 落在 [0.45, 0.60)，允许 D16b 测 chunk 2/4；D16 本身的判定不变。

---

## 4. 操作化

### 4.1 BM25

直接调用 `p8_locomo.bm25(docs, query)`；docs 为该样本全部 turn 的 `text`。

### 4.2 dense

- 模型：`models/bge-small-en-v1.5`，mean pooling，L2 normalize。
- query 前缀：`Represent this sentence for searching relevant passages: `
- 文本截断 256 token；batch 64。
- 相似度：余弦。

### 4.3 LLM 重排

对每个 test/dev item 的 H top-10，逐条构造：

```
Question: {q}
Passage: {turn text}
Does this passage contain information needed to answer the question? Answer yes or no.
```

`max_new_tokens=1`，贪心。输出以小写 `yes` 开头记 1，否则 0。重排分数 = `yes + 1e-6 * hybrid_score`。

### 4.4 c_max（oracle）

把该 item 的全部金标 evidence 轮次（最多 4 条）按 `- speaker: text` 拼进 memory，使用与 D5/D15 相同的短答 prompt：

```
You answer questions about a long conversation.
Only the memory store is reliable.

<memory>
...
</memory>

Question: {q}
Answer in a few words:
```

`max_new_tokens=16`，贪心。判分用 `p10_measure.sub`（与 D5/D15 一致）。

### 4.5 acc

对 dev 上选出的最佳臂，取 top-2 轮次，同一 prompt，生成并判分。acc 只作描述，不参与 PASS/FAIL。

---

## 5. 指标

- 主：test split 的 **turn-level p@2**（top-2 轮次是否含任一 evidence 轮次）。
- 次：p@5、p@20、c_max、acc、empty rate。
- 置信区间：按 `sample` 做 cluster bootstrap，10,000 次，seed=5。
- 效应量元组：(top_k=2, 规则数=NA, 选项数=NA, n=200, 顺序=固定)。

---

## 6. 判定（只看 test）

| 条件 | 判定 |
|---|---|
| p@2 ≥ 0.60 且 c_max ≥ 0.50 | **PASS** |
| p@2 ∈ [0.50, 0.60) 或 c_max ∈ [0.40, 0.50) | **CONDITIONAL** |
| p@2 < 0.50 或 c_max < 0.40 | **FAIL** |

- PASS：进 D17。
- CONDITIONAL：D17 的 n 加到 400；D16 结论写“通道部分修复”。
- FAIL：停止架构线，出《ACRA 通道报告 v1.0》，v2.4 只保留架构提案 + 通道上限。

**不许**：FAIL 后换臂、换阈值、换 split 重跑；要重跑必须新 D 编号 + 新 seal。

---

## 7. 成本

- dense 编码：200 items × ~100 turns，4060 上约 2 分钟。
- LLM 重排：dev+test 约 200 × 10 = 2,000 条 1-token 生成，约 3–5 分钟。
- c_max + acc：约 400 条 16-token 生成，约 1–2 分钟。
- 总计：<15 分钟 GPU；无云端、无新标注。

---

## 8. 不做

- 不测 7B。
- 不测 chunk 2/4（留给 D16b）。
- 不测 M4/M5 的任何变体。
- 不改 D5/D15 的判定。
- 不用 test split 选臂。

---

## 9. 结果文件

- `out/e22_channel.json`
- `ACRA_D16_通道_结果_v0.1.md`

---

## 10. 变更规则

seal 后不改本文件。任何操作化变更（模型、prompt、RRF k、切分）都必须新 Amendment + 新 seal，并在结果报告里并列旧/新链。
