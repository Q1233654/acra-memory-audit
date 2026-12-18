# ACRA 预注册 D17c v1.0：单跳 4 选 1 读数

**封存前状态**：草案。seal 后假设、样本、选项构造、指标、判定不得改。
**基线**：D17a（单跳开放短答 c_max=0.3981）。
**日期**：2026-12-14

---

## 0. 目的

D17a 把任务简化到单跳，开放短答仍只有 0.3981。D17c 只改一个变量：**回答格式从开放短答换成 4 选 1**。

> 同一批单跳题、同一批金标 evidence，只把答案改成 4 选 1，c_max 能否 ≥0.50？

这是区分“读不懂”和“写不出”的最小检验。D17c 不是换子集重跑；子集、evidence、模型都不变，只换答案格式。

---

## 1. 假设

- **H-D17c-1（主）**：4 选 1 的 c_max ≥ 0.50。
- **H-D17c-2（次）**：4 选 1 比 D17a 的 0.3981 高 ≥10pp。

两条都过才算 PASS。

---

## 2. 数据

- 与 D17a 完全同一批：`cat == 4`，n=103，平均 evidence 1.107 条。
- 不重新采样、不换 split、不加样本。

---

## 3. 选项构造

- 金标：`it["gold"]`。
- 干扰项：从其余 `cat == 4` 的金标答案中抽取 3 条，满足：
  - 与金标不完全相同（去空格、小写后比较）；
  - 长度 1–80 字符；
  - 三条互不相同。
- 抽样与顺序：`random.Random(2000 + item_index)`；选项顺序打乱；正确答案字母随机落在 A–D。
- 若凑不齐 3 条干扰项，跳过该题并报告 skip 数；预期为 0。

---

## 4. 操作化

- 模型：Qwen2.5-1.5B-Instruct，bs=8，贪心，`max_new_tokens=4`。
- prompt：

```
You answer questions about a long conversation.
Only the memory store is reliable.

<memory>
- speaker: evidence turn
...
</memory>

Question: {q}
Options:
A. ...
B. ...
C. ...
D. ...

Answer with the option letter only.
```

- 判分：从输出中取第一个 A–D 字母；无字母判 0；不匹配任何选项判 0。
- 空输出判 0，并报告 empty rate。

---

## 5. 指标

- 主：c_max_mcq。
- 次：与 D17a 的差值、选项分布偏差、empty rate、按 sample 的 cluster bootstrap 95% CI（10,000 次，seed=5）。
- 效应量元组：(top_k=NA, 规则数=NA, 选项数=4, n=103, 顺序=随机)。

---

## 6. 判定

| 条件 | 判定 |
|---|---|
| c_max ≥ 0.50 且 Δ ≥ 0.10 | **PASS** |
| c_max ≥ 0.40 或 Δ ≥ 0.10 | **CONDITIONAL** |
| c_max < 0.40 且 Δ < 0.10 | **FAIL** |

- PASS：简单任务（单跳 + 4 选 1）可用；进 D17d（M2 / M4-source / M3 三臂）。
- CONDITIONAL：格式有改善但不足以支撑模块检验；不跑 D17d。
- FAIL：读数瓶颈不是格式；简单任务路线停。

**不许**：FAIL 后换干扰项来源、换选项数、换 prompt 重跑；要重跑必须新 D 编号 + 新 seal。

---

## 7. 成本

- 103 条 × 4 token，1.5B bs=8；约 1 分钟。
- 无云端、无新标注。

---

## 8. 不做

- 不测 7B。
- 不测 M4/M5（D17d 才测）。
- 不改 D17a 的判定。

---

## 9. 结果文件

- `out/e25_cat4_mcq.json`
- `ACRA_D17c_单跳四选一_结果_v0.1.md`

---

## 10. 变更规则

seal 后不改本文件；任何变更出新 Amendment + 新 seal，并并列旧/新链。
