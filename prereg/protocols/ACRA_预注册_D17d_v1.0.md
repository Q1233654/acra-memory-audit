# ACRA 预注册 D17d v1.0：单跳 4 选 1 的三臂

**封存前状态**：草案。seal 后假设、样本、臂、指标、判定不得改。
**基线**：D17c（单跳 4 选 1，oracle c_max=0.9806）。
**日期**：2026-12-14

---

## 0. 目的

D17c 证明：单跳题 + 4 选 1，金标 evidence 进 prompt 时 c_max=0.9806。现在把 evidence 换成检索，问：

> 在这个高读数通道里，M2（BM25 top-2）和 M4（来源可信度重排）还能不能产生可测增量？

这是“简单任务上测架构”的第一刀。D17d 不测 M5，不测 M3。

---

## 1. 假设

- **H-D17d-1（记忆）**：M2 的 acc 高于 B（无记忆）。
- **H-D17d-2（M4）**：M4 的 acc 比 M2 高 ≥3pp。
- **H-D17d-3（检索）**：M4 的 p@2 不低于 M2。

H-D17d-2 是主假设；H-D17d-1 是通道检查；H-D17d-3 是机制检查。

---

## 2. 数据与选项

- 与 D17c 完全同一批：`cat == 4`，n=103。
- 选项构造与 D17c 完全相同：金标 + 3 条其余 cat4 金标，`Random(2000+idx)` 抽样与打乱。
- 不重新采样、不换选项、不加样本。

---

## 3. 臂

1. **B（无记忆）**：只给问题 + 4 选项，不给 memory。
2. **M2（BM25 top-2）**：`p8_locomo.bm25` 取 top-2 轮次，放进 memory。
3. **M4（来源可信度重排）**：`p9_m4m5.rerank(item, bm25_scores)` 取 top-2 轮次，放进 memory；与 D5/D15 的 M4 操作化相同。

三臂同一 prompt 模板、同一选项、同一判分。

---

## 4. 操作化

- 模型：Qwen2.5-1.5B-Instruct，bs=8，贪心，`max_new_tokens=4`。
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

- prompt（M2/M4）：在上面的 Question 前加

```
Only the memory store is reliable.

<memory>
- speaker: turn
...
</memory>
```

- 判分：取输出中第一个 A–D 字母；无字母判 0。
- p@2：top-2 是否含任一 evidence 轮次（只对 M2/M4）。

---

## 5. 指标

- 主：acc（三臂）。
- 次：Δ(M2−B)、Δ(M4−M2)、p@2（M2/M4）、empty rate。
- CI：按 sample 的 cluster bootstrap，10,000 次，seed=5。
- 效应量元组：(top_k=2, 规则数=NA, 选项数=4, n=103, 顺序=随机)。

---

## 6. 判定

| 假设 | 判定 |
|---|---|
| H-D17d-1 | M2−B >0 且 CI 下界 >0 → CONFIRMED；否则 UNDETERMINED |
| H-D17d-2 | M4−M2 ≥0.03 且 CI 下界 >0 → CONFIRMED；≤0 → REFUTED；其余 UNDETERMINED |
| H-D17d-3 | M4 p@2 ≥ M2 p@2 → PASS；否则 FAIL |

D17d 的结论只看 H-D17d-2；H-D17d-1/3 是解释项。

**不许**：FAIL 后换 top_k、换 rerank 权重、换选项重跑；要重跑必须新 D 编号 + 新 seal。

---

## 7. 成本

- 3 臂 × 103 条 × 4 token，1.5B bs=8；约 2 分钟。
- 无云端、无新标注。

---

## 8. 不做

- 不测 M5（已关闭）。
- 不测 M3（另立 D17e）。
- 不测 7B。
- 不改 D17c 的判定。

---

## 9. 结果文件

- `out/e26_cat4_arms.json`
- `ACRA_D17d_单跳三臂_结果_v0.1.md`

---

## 10. 变更规则

seal 后不改本文件；任何变更出新 Amendment + 新 seal，并并列旧/新链。
