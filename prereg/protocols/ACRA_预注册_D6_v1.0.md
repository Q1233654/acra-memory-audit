# ACRA 预注册 D6 v1.0｜批次 A：测量效度（E1–E4）

- 状态：待 seal（seal 后本文件与代码均不得修改）
- 日期：2026-12-13
- 依据：`ACRA_研究实施计划_v3.0.md` 批次 A
- 目的：在检验任何机制之前，先确认测量链本身可信：批量生成、判分口径、证据标注、区间估计。

## 1. 实验清单与执行顺序（严格串行）

```
E4（聚类重分析，零成本）
  → E3（证据标注审计，零模型）
  → E1（批量生成伪影，1.5B + 7B）
  → E2（判分审计，复用 E1 输出）
```

不允许并行；后一项依赖前一项的产物。

## 2. E1 批量生成伪影

| 项 | 规格 |
|---|---|
| 数据 | LoCoMo，`random.Random(1000).sample(items, 200)[:50]` |
| 模型 | Qwen2.5-1.5B-Instruct（fp16）；Qwen2.5-7B-Instruct（NF4 4bit，`use_kernels=False`） |
| 臂 | B：BM25 top-2 + 原问题（与 D5 同口径） |
| 条件 | `bs=1` 与 `bs=8`，贪心，`max_new_tokens=16`，答案 prompt 与 `p8_locomo.py` 逐字一致 |
| 指标 | acc；空输出率 |
| 判定 | `\|Δacc\| ≤ 5.0pp` 且空输出率差 `≤ 2.0pp` → **PASS**；否则 **FAIL**，此前所有批量基线作废 |

## 3. E2 判分审计

| 项 | 规格 |
|---|---|
| 数据 | E1 的 `bs=1` 输出（50 条），不重新生成 |
| 口径 | substring（现用）、EM（规范化完全匹配）、token-F1 ≥ 0.5 |
| 指标 | substring 与 EM 的标签一致率；三口径各自 acc |
| 判定 | 一致率 ≥ 80% → **PASS**；< 80% → 主口径改 EM，并重报 D5 的 acc |
| 附 | 导出至多 30 条不一致样例，供人工复核 |

## 4. E3 证据标注审计

| 项 | 规格 |
|---|---|
| 数据 | D5 1.5B 的 200 条 rows + 原始 turns（同种子重放） |
| 检查 A | evidence 索引是否非空、是否越界 |
| 检查 B | `p=0` 的条目中，gold answer 是否实际出现在 top-2 文本里 |
| 指标 | 漏标率（B 成立的比例） |
| 判定 | ≤ 10% → `p` 有效；> 10% → 重定义 p 并重算 D5 |

## 5. E4 聚类重分析

| 项 | 规格 |
|---|---|
| 数据 | D5 1.5B 与 7B 的 `rows` |
| 方法 | 按 `sample`（10 段对话）做 cluster bootstrap，10,000 次；同时报条目级 |
| 指标 | acc、Δacc、IC 的两种 95% CI |
| 判定 | 若 cluster CI 跨零而条目 CI 不跨 → 该结论降级为 **UNDETERMINED** |

## 6. 统计规范

- 所有区间：cluster bootstrap（10 簇），百分位法；
- 簇数偏少，结果同时标注“簇数=10，区间偏粗”；
- 不做事后改阈值；不因中间结果加样或停跑。

## 7. 判定态

`PASS` / `FAIL` / `UNDETERMINED`。E1、E2 为 PASS/FAIL；E3 为 PASS/FAIL；E4 只产出区间与降级判定。

## 8. 执行与盲法

- 子智能体执行（`fork_turns=none`），只回报原始 JSON；
- 主 Agent 在 `out/e*.json` 落盘前不读结果；
- 代码、协议 seal 后不得修改；任何改动出新 Amendment + 新 seal。

## 9. 产物

`out/e4_cluster.json`、`out/e3_evidence.json`、`out/e1_artifact.json`、`out/e2_grading.json`、`ACRA_E批次A_结果_v0.1.md`。
