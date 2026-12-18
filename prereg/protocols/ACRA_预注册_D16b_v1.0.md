# ACRA 预注册 D16b v1.0：7B 读数上限

**封存前状态**：草案。seal 后假设、样本、指标、判定均不得改。
**基线**：D16 v1.0（1.5B c_max=0.2772）；通道报告 v1.0 的选项 B。
**日期**：2026-12-14

---

## 0. 目的

D16 的 c_max=0.2772 说明：金标 evidence 直接进 prompt，1.5B 也只有 27.7% 答对。D16b 只问一个问题：

> 把读者从 1.5B 换成 7B（4bit），c_max 能不能过 0.50？

这是“读数上限是不是 1.5B 特有”的最小检验。D16b 不测检索、不测 M4/M5、不重开 D17。

---

## 1. 假设

- **H-D16b-1（主）**：7B 4bit 在 D16 的 test split 上，oracle c_max ≥ 0.50。
- **H-D16b-2（次）**：7B 4bit 的 c_max 比 1.5B 的 0.2772 高 ≥10pp。

两条都过才算 PASS；只过一条为 CONDITIONAL。

---

## 2. 数据与切分

- 与 D16 完全同一批：`p9_m4m5.load_items()` → `random.Random(1000).sample(items, 200)` → 剔除无 evidence → 取 `sample % 2 == 1` 的 test split。
- 预期 n=101（若与 D16 一致）。
- 不重新采样、不换 split、不加样本。

---

## 3. 操作化

- 模型：`models/Qwen2.5-7B-Instruct`，nf4 4bit，double quant，bf16 compute，`device_map=cuda:0`。
- prompt：`p9_m4m5.build_prompt(it, it["evidence"][:4])`，与 D16 的 c_max 完全相同。
- 生成：`bs=1`（D5b 已证明 bs>1 有批量伪影），贪心，`max_new_tokens=16`，`max_length=2048`。
- 判分：`p10_measure.sub`，与 D16/D5 相同。
- 空输出照常判 0，并单独报告 empty rate。

---

## 4. 指标

- 主：c_max（test）。
- 次：与 1.5B 的差值、empty rate、按 sample 的 cluster bootstrap 95% CI（10,000 次，seed=5）。
- 效应量元组：(top_k=NA, 规则数=NA, 选项数=NA, n=101, 顺序=固定)。

---

## 5. 判定

| 条件 | 判定 |
|---|---|
| c_max ≥ 0.50 且 Δ(7B−1.5B) ≥ 0.10 | **PASS** |
| c_max ≥ 0.40 或 Δ ≥ 0.10 | **CONDITIONAL** |
| c_max < 0.40 且 Δ < 0.10 | **FAIL** |

- PASS：7B 读者可用；是否重开 D17 另立计划，不在本实验内。
- CONDITIONAL：读数有改善但不足以支撑 M4-full 的 +3pp 检验；不重开。
- FAIL：读数上限不是 1.5B 特有，而是任务/模型族；架构线维持停止。

**不许**：FAIL 后换 prompt、换 bs、换 evidence 条数重跑；要重跑必须新 D 编号 + 新 seal。

---

## 6. 成本

- 100 条 × 16 token，7B 4bit bs=1；预计 3–8 分钟。
- 无云端、无新标注。

---

## 7. 不做

- 不测 7B 的检索臂（D16 已证明检索不是瓶颈）。
- 不测 7B 的 M4/M5。
- 不测 bs>1。
- 不改 D16 的判定。

---

## 8. 结果文件

- `out/e23_cmax_7b.json`
- `ACRA_D16b_7B读数_结果_v0.1.md`

---

## 9. 变更规则

seal 后不改本文件；任何变更出新 Amendment + 新 seal，并并列旧/新链。
