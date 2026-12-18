# ACRA 预注册 D17a v1.0：单跳子集的读数审计

**封存前状态**：草案。seal 后假设、样本、指标、判定不得改。
**基线**：D16（全量 c_max=0.2772）、D16b（7B c_max=0.3465）。
**日期**：2026-12-14

---

## 0. 目的

D16/D16b 说明：在全量 LoCoMo 上，即使金标 evidence 进 prompt，1.5B/7B 也只有 0.28/0.35 的 c_max。全量题的瓶颈不只是检索，还有多跳、时间、计数。

D17a 换一个更简单的任务：**LoCoMo `cat == 4` 的单跳子集**（平均 evidence 1.11 条）。只问一个问题：

> 在单跳子集上，1.5B 的 oracle c_max 能否 ≥0.50？

这是“更简单任务”的第一步。D17a 不过，说明连单跳子集都读不懂，简单任务路线也停。

---

## 1. 假设

- **H-D17a-1（主）**：`cat == 4` 子集（n≈103）的 oracle c_max ≥ 0.50。
- **H-D17a-2（次）**：该子集的 c_max 比全量 0.2772 高 ≥15pp。

两条都过才算 PASS。

---

## 2. 数据与切分

- 与 D16 同一批 198 条（`load_items` → `Random(1000).sample(200)` → 剔除无 evidence）。
- 过滤 `str(it["cat"]) == "4"`；预期 n=103。
- 不重新采样、不换 split；D17a 是描述性审计，不做 dev/test 切分。
- 报告该子集的 sample 分布与 evidence 条数。

---

## 3. 操作化

- 模型：Qwen2.5-1.5B-Instruct，与 D16 相同。
- prompt：`p9_m4m5.build_prompt(it, it["evidence"][:4])`，与 D16 c_max 完全相同。
- 生成：bs=8，贪心，`max_new_tokens=16`。
- 判分：`p10_measure.sub`。
- 空输出判 0，并单独报告 empty rate。

---

## 4. 指标

- 主：c_max。
- 次：与全量 0.2772 的差值、empty rate、按 sample 的 cluster bootstrap 95% CI（10,000 次，seed=5）。
- 效应量元组：(top_k=NA, 规则数=NA, 选项数=NA, n=103, 顺序=固定)。

---

## 5. 判定

| 条件 | 判定 |
|---|---|
| c_max ≥ 0.50 且 Δ ≥ 0.15 | **PASS** |
| c_max ≥ 0.40 或 Δ ≥ 0.15 | **CONDITIONAL** |
| c_max < 0.40 且 Δ < 0.15 | **FAIL** |

- PASS：单跳子集可用，进 D17b（M2 / M4-source / M3 三臂）。
- CONDITIONAL：单跳仍偏难；D17b 只做 M2 vs B，不测 M4/M3。
- FAIL：简单任务路线停；不再换子集重跑。

**不许**：FAIL 后换 cat、换 evidence 条数、换 prompt 重跑；要重跑必须新 D 编号 + 新 seal。

---

## 6. 成本

- 103 条 × 16 token，1.5B bs=8；约 1 分钟。
- 无云端、无新标注。

---

## 7. 不做

- 不测 7B（D16b 已测全量；7B 单跳留到 D17b 之后再说）。
- 不测 M4/M5（D17b 才测）。
- 不改 D16/D16b 的判定。

---

## 8. 结果文件

- `out/e24_cat4_cmax.json`
- `ACRA_D17a_单跳读数_结果_v0.1.md`

---

## 9. 变更规则

seal 后不改本文件；任何变更出新 Amendment + 新 seal，并并列旧/新链。
